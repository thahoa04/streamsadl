"""Benchmark 3: Small-Batch Scaling (B << D) & Online Continual JEPA under Visual + Physics Shift.

Part 3A (Small-Batch Scaling Curve, D=128):
  Evaluates batch sizes B in {4, 8, 16, 32, 64, 128} comparing:
    - no_reg
    - vanilla_sadl (single-batch covariance -> mathematically rank-starved when B < D!)
    - streamsadl_sqrt (streaming EMA covariance, sqrt gradient scaling)
    - streamsadl_exact (streaming EMA covariance, exact 1/alpha gradient scaling)

Part 3B (Online Continual JEPA — "Phá băng W" at tiny streaming batch B=4 << D=64):
  Pretrains a compact visual JEPA World Model + Direct Intent Actor on Env A (base physics
  & base visual palette). Then deploys online into Env B with SIMULTANEOUS:
    - Visual Domain Shift (inverted warm lighting, channel swap, grid contrast shift -> breaks frozen encoder!)
    - Physics Dynamics Shift (strong cross-wind drift + 35-deg actuator rotation + 0.75x gain -> breaks frozen predictor!)
  Adapts online at B=4 with ZERO reward labels (pure self-supervised forward dynamics + local
  inverse intent consistency) across 5 seeds, comparing:
    1. frozen_jepa             (no adaptation)
    2. jepa_ttt_pred_only      (frozen encoder, online predictor+actor -> mirrors JEPA-TTT)
    3. naive_online_ft         (unfrozen full FT at B=4, no reg -> catastrophic forgetting + collapse!)
    4. online_vanilla_sadl     (unfrozen full FT + single-batch VanillaSADL at B=4 << D)
    5. streamsadl_lora_anchor  (LoRA on encoder+predictor+actor + StreamSADL + Anchor Replay!)

Saves complete metrics + real 2D episode rollout trajectories to results/bench3_smallbatch_online.json.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from streamsadl import (
    StreamSADL,
    VanillaSADL,
    VISRegularizer,
    GaugeLockedProjector,
    AnchorReplayBuffer,
    inject_lora,
    adapter_parameters,
    adapter_trust_penalty,
    compute_rankme,
    compute_dead_dims_pct,
    relative_excitation_capacity,
)


# ---------------------------------------------------------------------------
# Part 3A: Small-Batch Scaling Benchmark (D = 128, B = 4..128)
# ---------------------------------------------------------------------------

class LatentDynToyEnv:
    """16-dim nonlinear smooth dynamical manifold observed via 96-dim noisy projections."""

    def __init__(self, obs_dim: int = 96, state_dim: int = 16, act_dim: int = 4, seed: int = 7) -> None:
        rng = np.random.RandomState(seed)
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.W_obs = torch.tensor(rng.randn(state_dim, obs_dim).astype(np.float32) * 0.45)
        self.W_obs2 = torch.tensor(rng.randn(state_dim, obs_dim).astype(np.float32) * 0.25)
        # Stable linear + nonlinear rotation dynamics
        A = rng.randn(state_dim, state_dim).astype(np.float32)
        Q, _ = np.linalg.qr(A)
        self.A_dyn = torch.tensor(0.92 * Q.astype(np.float32))
        self.B_dyn = torch.tensor(rng.randn(act_dim, state_dim).astype(np.float32) * 0.35)

    def generate(self, n: int, seed: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        s0 = torch.randn(n, self.state_dim, generator=g)
        a0 = torch.empty(n, self.act_dim).uniform_(-1.0, 1.0, generator=g)
        s1 = torch.tanh(s0 @ self.A_dyn + a0 @ self.B_dyn) * 1.4
        o0 = s0 @ self.W_obs + torch.sin(s0) @ self.W_obs2 + torch.randn(n, self.W_obs.size(1), generator=g) * 0.05
        o1 = s1 @ self.W_obs + torch.sin(s1) @ self.W_obs2 + torch.randn(n, self.W_obs.size(1), generator=g) * 0.05
        return {"s0": s0, "s1": s1, "a0": a0, "o0": o0, "o1": o1}


class SmallBatchJEPA(nn.Module):
    def __init__(self, obs_dim: int = 96, dim_h: int = 128, dim_z: int = 128, act_dim: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 192),
            nn.GELU(),
            nn.Linear(192, dim_h),
        )
        self.projector = GaugeLockedProjector(dim_h, 256, dim_z)
        self.predictor = nn.Sequential(
            nn.Linear(dim_z + act_dim, 192),
            nn.GELU(),
            nn.Linear(192, dim_z),
        )

    def encode(self, o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(o)
        z = self.projector(h)
        return h, z


@torch.no_grad()
def ridge_probe_r2(feat_tr: torch.Tensor, y_tr: torch.Tensor, feat_te: torch.Tensor, y_te: torch.Tensor) -> float:
    """Closed-form Ridge Regression R^2 evaluating how faithfully latent preserves ground-truth state."""
    x_tr = feat_tr.detach().cpu().double()
    x_te = feat_te.detach().cpu().double()
    mu = x_tr.mean(0, keepdim=True)
    sd = x_tr.std(0, keepdim=True).clamp_min(1e-6)
    x_tr = (x_tr - mu) / sd
    x_te = (x_te - mu) / sd
    yt = y_tr.double().cpu()
    ye = y_te.double().cpu()
    d = x_tr.size(1)
    # Solve (X^T X + lam I) W = X^T Y
    lhs = x_tr.T @ x_tr + 1.0 * torch.eye(d, dtype=torch.float64)
    rhs = x_tr.T @ yt
    w = torch.linalg.solve(lhs, rhs)
    pred = x_te @ w
    ss_res = (ye - pred).square().sum().item()
    ss_tot = (ye - ye.mean(0, keepdim=True)).square().sum().item()
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def run_part_3a(device: torch.device) -> dict:
    print("\n=== Part 3A: Small-Batch Scaling Curve (D=128, B in {4, 8, 16, 32, 64, 128}) ===")
    env = LatentDynToyEnv(obs_dim=96, state_dim=16, act_dim=4, seed=7)
    tr = env.generate(3072, seed=101)
    te = env.generate(1024, seed=202)

    batch_sizes = [4, 8, 16, 32, 64, 128]
    methods = ["no_reg", "vanilla_sadl", "streamsadl_sqrt", "streamsadl_exact"]
    seeds = [0, 1, 2, 3, 4]
    dim_h, dim_z = 128, 128
    # Keep total optimization updates well-matched (360 steps per run -> fast & fair)
    total_steps = 360

    results_table = {}
    for bs in batch_sizes:
        results_table[str(bs)] = {}
        for method in methods:
            r2_h_list, rankme_h_list, dead_h_list, cap_bias_list = [], [], [], []
            for seed in seeds:
                torch.manual_seed(seed)
                model = SmallBatchJEPA(96, dim_h, dim_z, 4).to(device)
                if method == "no_reg":
                    reg = None
                elif method == "vanilla_sadl":
                    reg = VanillaSADL(
                        VISRegularizer(num_proj=128, eps=1e-12), demand_weight=0.2, supply_weight=0.1
                    ).to(device)
                elif method == "streamsadl_sqrt":
                    reg = StreamSADL(
                        dim_h, dim_z, demand_weight=0.2, supply_weight=0.1,
                        mean_lock_weight=0.05, target_window=256, grad_scale_mode="sqrt",
                    ).to(device)
                elif method == "streamsadl_exact":
                    reg = StreamSADL(
                        dim_h, dim_z, demand_weight=0.2, supply_weight=0.1,
                        mean_lock_weight=0.05, target_window=256, grad_scale_mode="exact",
                    ).to(device)
                else:
                    raise ValueError(method)

                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
                n_tr = tr["o0"].size(0)
                last_meas_k = 0.0
                for step in range(total_steps):
                    idx = torch.randint(0, n_tr, (bs,))
                    o0 = tr["o0"][idx].to(device)
                    o1 = tr["o1"][idx].to(device)
                    a0 = tr["a0"][idx].to(device)

                    model.train()
                    h0, z0 = model.encode(o0)
                    with torch.no_grad():
                        _, z1 = model.encode(o1)
                    z1_pred = z0 + model.predictor(torch.cat([z0, a0], dim=-1))
                    loss_pred = F.mse_loss(z1_pred, z1)

                    if reg is not None:
                        reg_out = reg(h0, z0)
                        loss_reg = reg_out["loss"]
                        last_meas_k = float(reg_out["h_exc_cap"].item())
                    else:
                        loss_reg = torch.tensor(0.0, device=device)

                    loss = loss_pred + loss_reg
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()

                model.eval()
                with torch.no_grad():
                    h_tr, _ = model.encode(tr["o0"][:1024].to(device))
                    h_te, _ = model.encode(te["o0"].to(device))
                    r2_h = ridge_probe_r2(h_tr, tr["s0"][:1024], h_te, te["s0"])
                    rm_h = compute_rankme(h_te)
                    dd_h = compute_dead_dims_pct(h_te)
                    # True population excitation capacity on 1024 test samples
                    hc = h_te - h_te.mean(0, keepdim=True)
                    true_k = float(
                        relative_excitation_capacity((hc.T @ hc) / float(h_te.size(0)), h_te.square().mean())[0].item()
                    )
                    bias = abs(last_meas_k - true_k) if reg is not None else 0.0
                r2_h_list.append(r2_h)
                rankme_h_list.append(rm_h)
                dead_h_list.append(dd_h)
                cap_bias_list.append(bias)

            rec = {
                "probe_r2_mean": round(float(np.mean(r2_h_list)), 4),
                "probe_r2_std": round(float(np.std(r2_h_list)), 4),
                "rankme_h_mean": round(float(np.mean(rankme_h_list)), 2),
                "rankme_h_std": round(float(np.std(rankme_h_list)), 2),
                "dead_h_mean": round(float(np.mean(dead_h_list)), 2),
                "cap_est_error_mean": round(float(np.mean(cap_bias_list)), 4),
            }
            results_table[str(bs)][method] = rec
            print(
                f"  B={bs:3d} | {method:17s} | R2={rec['probe_r2_mean']:.4f}±{rec['probe_r2_std']:.4f} | "
                f"RankMe_H={rec['rankme_h_mean']:5.1f} | dead={rec['dead_h_mean']:4.1f}% | cap_err={rec['cap_est_error_mean']:.3f}"
            )
    return {"batch_sizes": batch_sizes, "methods": methods, "dim": dim_h, "table": results_table}


# ---------------------------------------------------------------------------
# Part 3B: Online Continual Visual+Physics Shift World Model (B = 4 << D = 64)
# ---------------------------------------------------------------------------

class ShiftableArenaEnv:
    """2D Visual Navigation World supporting simultaneous Visual + Physics shifts."""

    MAX_STEP = 0.17
    GOAL_TOL = 0.17

    def __init__(self, regime: str = "env_a", img_size: int = 24) -> None:
        self.regime = regime
        self.img_size = img_size
        grid = torch.linspace(-1.0, 1.0, img_size)
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        self.xx = xx
        self.yy = yy

        # Central obstacle block (box at x in [-0.18, 0.18], y in [-0.18, 0.18])
        obs_mask = (xx.abs() < 0.18) & (yy.abs() < 0.18)
        bg = torch.zeros(3, img_size, img_size)
        if regime == "env_a":
            # Cool night theme: dark navy floor, crisp white obstacle, subtle left-right gradient
            bg[0] = 0.06
            bg[1] = 0.08 + 0.05 * (yy + 1.0) * 0.5
            bg[2] = 0.16 + 0.08 * (xx + 1.0) * 0.5
            bg[:, obs_mask] = torch.tensor([[0.85], [0.85], [0.90]])
            self.drift = torch.tensor([0.0, 0.0])
            self.rot_rad = 0.0
            self.gain = 1.0
        elif regime == "env_b":
            # Visual Domain Shift: warm desert/amber inverted lighting + striped background + dark obsidian obstacle!
            stripes = 0.08 * torch.sin(xx * 10.0) * torch.cos(yy * 10.0)
            bg[0] = (0.78 + 0.10 * (xx + 1.0) * 0.5 + stripes).clamp(0.0, 1.0)
            bg[1] = (0.52 + 0.08 * (yy + 1.0) * 0.5 + stripes).clamp(0.0, 1.0)
            bg[2] = (0.28 + stripes).clamp(0.0, 1.0)
            bg[:, obs_mask] = torch.tensor([[0.12], [0.08], [0.15]])
            # Physics Shift: cross-wind drift + 35-deg steering rotation + 0.85x actuator gain!
            self.drift = torch.tensor([-0.040, 0.035])
            self.rot_rad = math.radians(35.0)
            self.gain = 0.85
        else:
            raise ValueError(regime)
        self.bg = bg
        c, s = math.cos(self.rot_rad), math.sin(self.rot_rad)
        self.rot_mat = torch.tensor([[c, -s], [s, c]], dtype=torch.float32)

    @staticmethod
    def _in_obs(pos: torch.Tensor) -> torch.Tensor:
        return (pos[:, 0].abs() < 0.20) & (pos[:, 1].abs() < 0.20)

    def sample_valid(self, n: int, gen: torch.Generator) -> torch.Tensor:
        out = []
        while len(out) < n:
            cand = torch.empty(n * 2, 2).uniform_(-0.88, 0.88, generator=gen)
            out.append(cand[~self._in_obs(cand)])
        return torch.cat(out, dim=0)[:n]

    def step_batch(self, pos: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        act = action.clamp(-1.0, 1.0)
        # Apply actuator rotation + gain + wind drift
        eff = (act @ self.rot_mat.T) * (self.MAX_STEP * self.gain) + self.drift.unsqueeze(0)
        nxt = (pos + eff).clamp(-0.90, 0.90)
        hit = self._in_obs(nxt)
        return torch.where(hit.unsqueeze(-1), pos, nxt)

    def render_batch(self, pos: torch.Tensor) -> torch.Tensor:
        n = pos.size(0)
        dx = self.xx.unsqueeze(0) - pos[:, 0].view(n, 1, 1)
        dy = self.yy.unsqueeze(0) - pos[:, 1].view(n, 1, 1)
        dist2 = dx * dx + dy * dy
        blob = torch.exp(-dist2 / (2.0 * 0.11 * 0.11))
        imgs = self.bg.unsqueeze(0).expand(n, -1, -1, -1).clone()
        if self.regime == "env_a":
            # Bright cyan agent on dark floor
            imgs[:, 0] = (imgs[:, 0] + 0.10 * blob).clamp(0.0, 1.0)
            imgs[:, 1] = (imgs[:, 1] + 0.92 * blob).clamp(0.0, 1.0)
            imgs[:, 2] = (imgs[:, 2] + 0.88 * blob).clamp(0.0, 1.0)
        else:
            # Deep violet/magenta dark agent on bright amber floor (strong contrast inversion!)
            imgs[:, 0] = (imgs[:, 0] * (1.0 - 0.65 * blob) + 0.35 * blob).clamp(0.0, 1.0)
            imgs[:, 1] = (imgs[:, 1] * (1.0 - 0.88 * blob) + 0.05 * blob).clamp(0.0, 1.0)
            imgs[:, 2] = (imgs[:, 2] * (1.0 - 0.15 * blob) + 0.72 * blob).clamp(0.0, 1.0)
        return imgs

    def generate_transitions(self, n: int, seed: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        s0 = self.sample_valid(n, gen)
        a0 = torch.empty(n, 2).uniform_(-1.0, 1.0, generator=gen)
        s1 = self.step_batch(s0, a0)
        # Multi-step rollout for direct goal-conditioned planning (3 steps in same commanded direction)
        g = s0.clone()
        g_act = torch.empty(n, 2).uniform_(-1.0, 1.0, generator=gen)
        for _ in range(3):
            g = self.step_batch(g, g_act)
        return {
            "obs0": self.render_batch(s0),
            "obs1": self.render_batch(s1),
            "obs_goal": self.render_batch(g),
            "act0": a0,
            "act_goal": g_act,
            "pos0": s0,
            "pos1": s1,
        }


class ContinualVisualJEPA(nn.Module):
    """Compact visual JEPA world model with Linear layers eligible for LoRA online adaptation."""

    def __init__(self, enc_dim: int = 96, lat_dim: int = 64) -> None:
        super().__init__()
        # Patchify 24x24x3 -> 16 patches of 6x6x3 (108-dim) -> MLP-Mixer / ViT-lite Linear encoder!
        # Using linear patch stem makes the visual encoder directly LoRA-adaptable!
        self.patch_proj = nn.Linear(6 * 6 * 3, 64)
        self.enc_mlp = nn.Sequential(
            nn.Linear(16 * 64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Linear(160, enc_dim),
        )
        self.projector = GaugeLockedProjector(enc_dim, 256, lat_dim)
        self.predictor = nn.Sequential(
            nn.Linear(lat_dim + 2, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Linear(160, 160),
            nn.GELU(),
            nn.Linear(160, lat_dim),
        )
        self.intent_actor = nn.Sequential(
            nn.Linear(lat_dim * 2, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Linear(160, 128),
            nn.GELU(),
            nn.Linear(128, 2),
            nn.Tanh(),
        )

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # obs: [B, 3, 24, 24] -> 16 patches of [3, 6, 6]
        b = obs.size(0)
        patches = obs.unfold(2, 6, 6).unfold(3, 6, 6)  # [B, 3, 4, 4, 6, 6]
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(b, 16, 108)
        tok = F.gelu(self.patch_proj(patches)).reshape(b, 16 * 64)
        h = self.enc_mlp(tok)
        z = self.projector(h)
        return h, z

    def predict_next(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, act], dim=-1))

    def act_direct(self, z_cur: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        return self.intent_actor(torch.cat([z_cur, z_goal], dim=-1))


@torch.no_grad()
def eval_arena(
    model: ContinualVisualJEPA,
    env: ShiftableArenaEnv,
    val_data: dict[str, torch.Tensor],
    device: torch.device,
    *,
    n_episodes: int = 100,
    max_steps: int = 24,
    eval_seed: int = 777,
    return_trajs: int = 0,
) -> dict:
    model.eval()
    # 1. Latent forward prediction error (normalized by latent variance so collapse can't cheat!)
    vo0 = val_data["obs0"].to(device)
    vo1 = val_data["obs1"].to(device)
    va0 = val_data["act0"].to(device)
    vh0, vz0 = model.encode(vo0)
    _, vz1 = model.encode(vo1)
    vz1_p = model.predict_next(vz0, va0)
    z_var = vz1.var(dim=0, unbiased=False).mean().clamp_min(1e-6)
    norm_pred_mse = float((F.mse_loss(vz1_p, vz1) / z_var).item())
    rankme_h = compute_rankme(vh0)
    dead_h = compute_dead_dims_pct(vh0)

    # 2. Closed-loop Direct Intent Planning rollouts
    gen = torch.Generator().manual_seed(eval_seed)
    start = env.sample_valid(n_episodes, gen)
    goal = env.sample_valid(n_episodes, gen)
    # Ensure nontrivial separation (at least 0.45 units apart)
    for _ in range(5):
        too_close = (goal - start).norm(dim=-1) < 0.45
        if not too_close.any():
            break
        goal[too_close] = env.sample_valid(int(too_close.sum().item()), gen)

    _, z_goal = model.encode(env.render_batch(goal).to(device))
    cur = start.clone()
    reached = torch.zeros(n_episodes, dtype=torch.bool)
    trajs = [[cur[i].tolist()] for i in range(min(return_trajs, n_episodes))]

    for _ in range(max_steps):
        _, z_cur = model.encode(env.render_batch(cur).to(device))
        act = model.act_direct(z_cur, z_goal).cpu()
        cur = env.step_batch(cur, act)
        dist = (cur - goal).norm(dim=-1)
        reached = reached | (dist <= env.GOAL_TOL)
        for i in range(len(trajs)):
            trajs[i].append(cur[i].tolist())

    res = {
        "success_rate": float(reached.float().mean().item() * 100.0),
        "final_dist": float((cur - goal).norm(dim=-1).mean().item()),
        "norm_pred_mse": round(norm_pred_mse, 4),
        "rankme_h": round(rankme_h, 2),
        "dead_h_pct": round(dead_h, 2),
    }
    if return_trajs > 0:
        res["sample_rollouts"] = [
            {
                "start": [round(v, 3) for v in start[i].tolist()],
                "goal": [round(v, 3) for v in goal[i].tolist()],
                "reached": bool(reached[i].item()),
                "path": [[round(v, 3) for v in pt] for pt in trajs[i]],
            }
            for i in range(len(trajs))
        ]
    return res


def pretrain_base_model(
    env_a: ShiftableArenaEnv, train_a: dict[str, torch.Tensor], seed: int, device: torch.device
) -> tuple[ContinualVisualJEPA, AnchorReplayBuffer]:
    torch.manual_seed(seed)
    model = ContinualVisualJEPA(enc_dim=96, lat_dim=64).to(device)
    reg = StreamSADL(
        dim_h=96, dim_z=64, demand_weight=0.2, supply_weight=0.1, mean_lock_weight=0.05,
        target_window=256, grad_scale_mode="sqrt",
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    n = train_a["obs0"].size(0)
    bs = 128
    for ep in range(6):
        perm = torch.randperm(n)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i : i + bs]
            o0 = train_a["obs0"][idx].to(device)
            o1 = train_a["obs1"][idx].to(device)
            og = train_a["obs_goal"][idx].to(device)
            a0 = train_a["act0"][idx].to(device)
            ag = train_a["act_goal"][idx].to(device)

            model.train()
            h_all, z_all = model.encode(torch.cat([o0, o1, og], dim=0))
            h0, h1, _ = h_all.chunk(3, dim=0)
            z0, z1, zg = z_all.chunk(3, dim=0)

            loss_pred = F.mse_loss(model.predict_next(z0, a0), z1.detach())
            loss_act = F.mse_loss(model.act_direct(z0, z1), a0) + F.mse_loss(
                model.act_direct(z0, zg), ag
            )
            loss_reg = reg(torch.cat([h0, h1], dim=0), torch.cat([z0, z1], dim=0))["loss"]
            loss = loss_pred + 1.5 * loss_act + loss_reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

    # Build compact 96-sample anchor buffer from Env A (tiny footprint!)
    model.eval()
    with torch.no_grad():
        anc_n = 96
        ao0 = train_a["obs0"][:anc_n]
        aa0 = train_a["act0"][:anc_n]
        ao1 = train_a["obs1"][:anc_n]
        _, az0 = model.encode(ao0.to(device))
        _, az1 = model.encode(ao1.to(device))
    anchor_buf = AnchorReplayBuffer(ao0, aa0, ao1, az0.cpu(), az1.cpu())
    return model, anchor_buf


def run_online_adaptation(
    base_model: ContinualVisualJEPA,
    anchor_buf: AnchorReplayBuffer,
    stream_b: dict[str, torch.Tensor],
    method: str,
    seed: int,
    device: torch.device,
) -> ContinualVisualJEPA:
    """Adapt online on unlabeled Env B transition stream at tiny batch B=4 (ZERO reward labels!)."""
    torch.manual_seed(1000 + seed)
    model = copy.deepcopy(base_model).to(device)

    if method == "frozen_jepa":
        return model

    online_bs = 4  # TINY ONLINE STREAMING BATCH (B = 4 << D = 64!)
    online_steps = 1100

    if method == "jepa_ttt_pred_only":
        # Freeze encoder + projector (mirrors JEPA-TTT); adapt only predictor + intent_actor
        for p in model.patch_proj.parameters():
            p.requires_grad_(False)
        for p in model.enc_mlp.parameters():
            p.requires_grad_(False)
        for p in model.projector.parameters():
            p.requires_grad_(False)
        params = list(model.predictor.parameters()) + list(model.intent_actor.parameters())
        opt = torch.optim.AdamW(params, lr=2.0e-3, weight_decay=1e-4)
        reg = None
    elif method == "naive_online_ft":
        params = list(model.parameters())
        opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
        reg = None
    elif method == "online_vanilla_sadl":
        params = list(model.parameters())
        opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
        reg = VanillaSADL(
            VISRegularizer(num_proj=128, eps=1e-12), demand_weight=0.2, supply_weight=0.1
        ).to(device)
    elif method == "online_vanilla_sadl_anchor":
        # Fair ablation: give VanillaSADL the exact same Anchor Replay buffer as StreamSADL!
        params = list(model.parameters())
        opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
        reg = VanillaSADL(
            VISRegularizer(num_proj=128, eps=1e-12), demand_weight=0.2, supply_weight=0.1
        ).to(device)
    elif method == "streamsadl_ft_anchor":
        # Pure 1-variable ablation vs online_vanilla_sadl_anchor (exact same Full FT + Anchor!)
        params = list(model.parameters())
        opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
        reg = StreamSADL(
            dim_h=96, dim_z=64, demand_weight=0.2, supply_weight=0.15, mean_lock_weight=0.05,
            mean_lock_mode="energy_ratio", delta=1e-3, delta_max=0.25, adaptive_delta=True,
            target_window=128, grad_scale_mode="sqrt",
        ).to(device)
    elif method == "streamsadl_lora_anchor":
        # Freeze base weights W_0, inject LoRA+bias adapters + lightweight LN affine calibration
        for p in model.parameters():
            p.requires_grad_(False)
        for mod in [model.patch_proj, model.enc_mlp, model.projector, model.predictor, model.intent_actor]:
            inject_lora(mod, rank=16, alpha=32.0)
        for sub in model.modules():
            if isinstance(sub, nn.LayerNorm):
                for p in sub.parameters():
                    p.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=2.5e-3, weight_decay=1e-4)
        reg = StreamSADL(
            dim_h=96, dim_z=64, demand_weight=0.2, supply_weight=0.15, mean_lock_weight=0.05,
            mean_lock_mode="energy_ratio", delta=1e-3, delta_max=0.25, adaptive_delta=True,
            target_window=128, grad_scale_mode="sqrt",
        ).to(device)
    else:
        raise ValueError(method)

    use_anchor = method in {"online_vanilla_sadl_anchor", "streamsadl_ft_anchor", "streamsadl_lora_anchor"}
    n_b = stream_b["obs0"].size(0)
    for step in range(online_steps):
        idx = torch.randint(0, n_b, (online_bs,))
        o0 = stream_b["obs0"][idx].to(device)
        o1 = stream_b["obs1"][idx].to(device)
        og = stream_b["obs_goal"][idx].to(device)
        a0 = stream_b["act0"][idx].to(device)
        ag = stream_b["act_goal"][idx].to(device)

        model.train()
        h0, z0 = model.encode(o0)
        h1, z1 = model.encode(o1)
        _, zg = model.encode(og)

        # Pure self-supervised online JEPA objectives (zero reward labels!)
        loss_pred = F.mse_loss(model.predict_next(z0, a0), z1.detach())
        loss_act = F.mse_loss(model.act_direct(z0, z1), a0) + F.mse_loss(
            model.act_direct(z0, zg), ag
        )
        loss = loss_pred + 2.0 * loss_act

        if use_anchor:
            anc = anchor_buf.sample(online_bs, device)
            ah0, az0 = model.encode(anc["obs_t"])
            _, az1 = model.encode(anc["obs_next"])
            loss_anchor_geo = F.mse_loss(az0, anc["z_t_ref"]) + F.mse_loss(az1, anc["z_next_ref"])
            loss_anchor_dyn = F.mse_loss(model.predict_next(az0, anc["action"]), anc["z_next_ref"])
            loss_anchor_act = F.mse_loss(model.act_direct(az0, az1), anc["action"])
            loss = loss + 0.5 * loss_anchor_geo + 0.5 * loss_anchor_dyn + 1.5 * loss_anchor_act
            if method == "streamsadl_lora_anchor":
                loss = loss + 0.005 * adapter_trust_penalty(model)

        if reg is not None:
            # Apply SADL/StreamSADL strictly to the incoming Env B stream (NEVER mix healthy Env A
            # anchors into the regularizer batch, which causes Anchor-Masking Collapse!).
            reg_out = reg(torch.cat([h0, h1], dim=0), torch.cat([z0, z1], dim=0))
            loss = loss + reg_out["loss"]

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()

    return model


def run_part_3b(device: torch.device) -> dict:
    print("\n=== Part 3B: Online Continual JEPA (Visual + Physics Shift, B=4 << D=64) ===")
    env_a = ShiftableArenaEnv("env_a", img_size=24)
    env_b = ShiftableArenaEnv("env_b", img_size=24)

    train_a = env_a.generate_transitions(4096, seed=300)
    val_a = env_a.generate_transitions(512, seed=301)
    stream_b = env_b.generate_transitions(2048, seed=400)
    val_b = env_b.generate_transitions(512, seed=401)

    seeds = [0, 1, 2, 3, 4]
    methods = [
        "frozen_jepa",
        "jepa_ttt_pred_only",
        "naive_online_ft",
        "online_vanilla_sadl",
        "online_vanilla_sadl_anchor",
        "streamsadl_ft_anchor",
        "streamsadl_lora_anchor",
    ]
    all_runs = []
    saved_rollouts = {}

    for seed in seeds:
        base_model, anchor_buf = pretrain_base_model(env_a, train_a, seed, device)
        for method in methods:
            adapted = run_online_adaptation(base_model, anchor_buf, stream_b, method, seed, device)
            n_tr = 5 if seed == 0 else 0
            ev_a = eval_arena(adapted, env_a, val_a, device, n_episodes=100, eval_seed=500 + seed, return_trajs=n_tr)
            ev_b = eval_arena(adapted, env_b, val_b, device, n_episodes=100, eval_seed=600 + seed, return_trajs=n_tr)
            if seed == 0:
                saved_rollouts[method] = {
                    "env_a": ev_a.pop("sample_rollouts", []),
                    "env_b": ev_b.pop("sample_rollouts", []),
                }
            # Harmonic mean of Env A retention and Env B adaptation!
            sr_a, sr_b = ev_a["success_rate"], ev_b["success_rate"]
            hmean = (2.0 * sr_a * sr_b / max(sr_a + sr_b, 1e-6))
            rec = {
                "seed": seed,
                "method": method,
                "env_a_sr": round(sr_a, 2),
                "env_b_sr": round(sr_b, 2),
                "harmonic_sr": round(hmean, 2),
                "env_a_pred_mse": ev_a["norm_pred_mse"],
                "env_b_pred_mse": ev_b["norm_pred_mse"],
                "env_b_rankme_h": ev_b["rankme_h"],
                "env_b_dead_h": ev_b["dead_h_pct"],
            }
            all_runs.append(rec)

    summary = {}
    for method in methods:
        sub = [r for r in all_runs if r["method"] == method]
        base_a = float(np.mean([r["env_a_sr"] for r in all_runs if r["method"] == "frozen_jepa"]))
        mean_a = float(np.mean([r["env_a_sr"] for r in sub]))
        mean_b = float(np.mean([r["env_b_sr"] for r in sub]))
        summary[method] = {
            "env_a_sr_mean": round(mean_a, 2),
            "env_a_sr_std": round(float(np.std([r["env_a_sr"] for r in sub])), 2),
            "env_b_sr_mean": round(mean_b, 2),
            "env_b_sr_std": round(float(np.std([r["env_b_sr"] for r in sub])), 2),
            "forgetting_pp": round(base_a - mean_a, 2),
            "harmonic_sr_mean": round(float(np.mean([r["harmonic_sr"] for r in sub])), 2),
            "env_b_pred_mse_mean": round(float(np.mean([r["env_b_pred_mse"] for r in sub])), 4),
            "env_b_rankme_h_mean": round(float(np.mean([r["env_b_rankme_h"] for r in sub])), 2),
            "env_b_dead_h_mean": round(float(np.mean([r["env_b_dead_h"] for r in sub])), 2),
        }
        s = summary[method]
        print(
            f"  {method:23s} | EnvA={s['env_a_sr_mean']:5.1f}±{s['env_a_sr_std']:4.1f}% "
            f"(forget={s['forgetting_pp']:+5.1f}pp) | EnvB={s['env_b_sr_mean']:5.1f}±{s['env_b_sr_std']:4.1f}% | "
            f"HMean={s['harmonic_sr_mean']:5.1f}% | RankMe_B={s['env_b_rankme_h_mean']:4.1f}"
        )

    return {"seeds": seeds, "methods": methods, "summary": summary, "runs": all_runs, "rollouts": saved_rollouts}


def main() -> None:
    t0 = time.time()
    # Bench 4 proved CPU (Apple M4 AMX) is 3-4x faster than MPS for compact (<1M) small-batch models
    device = torch.device("cpu")
    print(f"[Bench 3: Small-Batch Scaling & Online Continual JEPA] Device: {device}")

    p3a = run_part_3a(device)
    p3b = run_part_3b(device)

    out_path = ROOT / "results" / "bench3_smallbatch_online.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "benchmark": "Bench 3: Small-Batch Scaling & Online Continual JEPA",
                "device": str(device),
                "elapsed_sec": round(time.time() - t0, 2),
                "part_3a_small_batch": p3a,
                "part_3b_online_continual": p3b,
            },
            f,
            indent=2,
        )
    print(f"\nSaved -> {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
