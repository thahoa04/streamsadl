"""Benchmark 1: Reproducing & Curing INTACT#19 (Projector BatchNorm Mean-Drift & Eval Crash).

Mirrors INTACT-JEPA's TwoRoom goal-conditioned world model (2D continuous arena with a
dividing wall and central doorway, RGB image observations, forward latent dynamics +
search-free Direct Intent Actor). Compares:
  1. INTACT-BN (no SADL)
  2. INTACT-BN + VanillaSADL (saved checkpoint as-is -> exposes running_mean lag!)
  3. INTACT-BN + VanillaSADL (post-hoc BN recalibration oracle)
  4. INTACT-GaugeLocked + StreamSADL (BatchNorm-free -> 0.00 SD drift, zero recalibration!)

Runs across 5 independent seeds and writes full telemetry to results/bench1_bn_meandrift.json.
"""

from __future__ import annotations

import json
import math
import os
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
    StandardBNProjector,
    compute_rankme,
    compute_dead_dims_pct,
    compute_bn_mean_drift_sd,
)


# ---------------------------------------------------------------------------
# TwoRoom Continuous 2D Visual Environment (24x24 RGB images)
# ---------------------------------------------------------------------------

class TwoRoomEnv:
    """Two-room arena [-1, 1]^2 split by wall at x=0 with doorway y in [-0.28, 0.28]."""

    WALL_HALF_W = 0.06
    DOOR_HALF_H = 0.28
    MAX_STEP = 0.18
    GOAL_TOL = 0.18
    IMG_SIZE = 24

    def __init__(self, img_size: int = 24) -> None:
        self.img_size = img_size
        grid = torch.linspace(-1.0, 1.0, img_size)
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        self.xx = xx  # [H, W]
        self.yy = yy  # [H, W]
        # Static background: dark floor + bright wall with doorway cutout
        wall_mask = (xx.abs() < self.WALL_HALF_W) & (yy.abs() > self.DOOR_HALF_H)
        bg = torch.zeros(3, img_size, img_size)
        # Subtle spatial gradient so camera sees room landmarks cleanly
        bg[2] = 0.12 + 0.08 * (xx + 1.0) * 0.5
        bg[0][wall_mask] = 0.85
        bg[1][wall_mask] = 0.85
        bg[2][wall_mask] = 0.85
        self.bg = bg  # [3, H, W]

    @staticmethod
    def _is_in_wall(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x.abs() < TwoRoomEnv.WALL_HALF_W + 0.03) & (y.abs() > TwoRoomEnv.DOOR_HALF_H - 0.02)

    def sample_valid_positions(self, n: int, gen: torch.Generator) -> torch.Tensor:
        pts = []
        while len(pts) < n:
            cand = torch.empty(n * 2, 2).uniform_(-0.88, 0.88, generator=gen)
            valid = ~self._is_in_wall(cand[:, 0], cand[:, 1])
            pts.append(cand[valid])
        return torch.cat(pts, dim=0)[:n]

    def step_batch(self, pos: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Apply clipped 2D displacement with wall & boundary collision."""
        act = action.clamp(-1.0, 1.0) * self.MAX_STEP
        nxt = (pos + act).clamp(-0.90, 0.90)
        # Check midpoint & endpoint against wall (prevent tunneling through x=0 wall)
        mid = 0.5 * (pos + nxt)
        cross_wall = ((pos[:, 0] * nxt[:, 0]) <= 0.0) & (mid[:, 1].abs() > self.DOOR_HALF_H - 0.02)
        hit = self._is_in_wall(nxt[:, 0], nxt[:, 1]) | cross_wall
        # Slide along y if hitting x-wall
        slide = pos.clone()
        slide[:, 1] = nxt[:, 1]
        slide_bad = self._is_in_wall(slide[:, 0], slide[:, 1])
        resolved = torch.where(slide_bad.unsqueeze(-1), pos, slide)
        return torch.where(hit.unsqueeze(-1), resolved, nxt)

    def render_batch(self, pos: torch.Tensor) -> torch.Tensor:
        """Render [N, 2] positions -> [N, 3, H, W] RGB frames."""
        n = pos.size(0)
        px = pos[:, 0].view(n, 1, 1)
        py = pos[:, 1].view(n, 1, 1)
        dx = self.xx.unsqueeze(0) - px
        dy = self.yy.unsqueeze(0) - py
        dist2 = dx * dx + dy * dy
        agent_blob = torch.exp(-dist2 / (2.0 * 0.11 * 0.11))
        ring_blob = torch.exp(-((dist2.sqrt() - 0.16) ** 2) / (2.0 * 0.04 * 0.04))

        imgs = self.bg.unsqueeze(0).expand(n, -1, -1, -1).clone()
        # Cyan-emerald agent marker
        imgs[:, 0] = (imgs[:, 0] + 0.15 * agent_blob).clamp(0.0, 1.0)
        imgs[:, 1] = (imgs[:, 1] + 0.95 * agent_blob + 0.35 * ring_blob).clamp(0.0, 1.0)
        imgs[:, 2] = (imgs[:, 2] + 0.85 * agent_blob).clamp(0.0, 1.0)
        return imgs

    def generate_transitions(self, n_transitions: int, seed: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        s0 = self.sample_valid_positions(n_transitions, gen)
        # Mix random moves and doorway-traversing trajectories
        a0 = torch.empty(n_transitions, 2).uniform_(-1.0, 1.0, generator=gen)
        s1 = self.step_batch(s0, a0)
        # Short horizon goal pairs (1 to 4 steps away, realistic local/goal intent grammar)
        cur = s0.clone()
        first_act = torch.empty(n_transitions, 2).uniform_(-1.0, 1.0, generator=gen)
        cur = self.step_batch(cur, first_act)
        # Record effective displacement action for clean inverse law supervision
        eff_a0 = ((s1 - s0) / self.MAX_STEP).clamp(-1.0, 1.0)
        # Multi-step goal from directed noisy walk
        g = s0.clone()
        goal_dir = torch.empty(n_transitions, 2).uniform_(-1.0, 1.0, generator=gen)
        goal_dir = goal_dir / goal_dir.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        first_step_g = self.step_batch(g, goal_dir)
        eff_ag = ((first_step_g - g) / self.MAX_STEP).clamp(-1.0, 1.0)
        g = first_step_g
        for _ in range(2):
            noise = torch.randn(n_transitions, 2, generator=gen) * 0.25
            g = self.step_batch(g, (goal_dir + noise).clamp(-1.0, 1.0))

        return {
            "obs0": self.render_batch(s0),
            "obs1": self.render_batch(s1),
            "obs_goal": self.render_batch(g),
            "act0": eff_a0,
            "act_goal": eff_ag,
            "pos0": s0,
            "pos1": s1,
            "pos_goal": g,
        }


# ---------------------------------------------------------------------------
# Compact INTACT-style JEPA World Model + Direct Intent Actor
# ---------------------------------------------------------------------------

class ViTLiteEncoder(nn.Module):
    """Compact Vision Transformer with CLS readout (mirrors INTACT-JEPA's ViT + CLS encoder).

    Just like INTACT's ViT, the CLS readout starts dominated by a shared mean component
    across images, which feeds directly into ``projector.fc1 -> BatchNorm1d``.
    """

    def __init__(self, enc_dim: int = 128, patch_size: int = 6, depth: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.patch_size = patch_size
        n_patches = (24 // patch_size) ** 2  # 16 patches
        patch_dim = 3 * patch_size * patch_size
        self.patch_embed = nn.Linear(patch_dim, enc_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, enc_dim) * 0.25)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, enc_dim) * 0.05)
        layer = nn.TransformerEncoderLayer(
            d_model=enc_dim,
            nhead=heads,
            dim_feedforward=enc_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        ps = self.patch_size
        patches = x.unfold(2, ps, ps).unfold(3, ps, ps)  # [B, 3, 4, 4, ps, ps]
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(b, -1, 3 * ps * ps)
        tok = self.patch_embed(patches)
        cls = self.cls_token.expand(b, -1, -1)
        seq = torch.cat([cls, tok], dim=1) + self.pos_embed
        out = self.blocks(seq)
        return out[:, 0]  # CLS token readout H


class CompactINTACTWorldModel(nn.Module):
    def __init__(
        self,
        enc_dim: int = 128,
        proj_hidden: int = 512,
        lat_dim: int = 64,
        use_gauge_locked: bool = False,
        bn_momentum: float = 0.05,
    ) -> None:
        super().__init__()
        self.use_gauge_locked = use_gauge_locked
        self.encoder = ViTLiteEncoder(enc_dim=enc_dim)
        if use_gauge_locked:
            self.projector: nn.Module = GaugeLockedProjector(enc_dim, proj_hidden, lat_dim)
        else:
            self.projector = StandardBNProjector(enc_dim, proj_hidden, lat_dim, momentum=bn_momentum)

        # Forward latent dynamics predictor: (z_t, a_t) -> z_{t+1}
        self.predictor = nn.Sequential(
            nn.Linear(lat_dim + 2, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 192),
            nn.GELU(),
            nn.Linear(192, lat_dim),
        )
        # Direct Intent-to-Action Actor: (z_t, z_goal) -> action
        self.intent_actor = nn.Sequential(
            nn.Linear(lat_dim * 2, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 128),
            nn.GELU(),
            nn.Linear(128, 2),
            nn.Tanh(),
        )

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(obs)
        z = self.projector(h)
        return h, z

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, action], dim=-1))

    def act_direct(self, z_cur: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        return self.intent_actor(torch.cat([z_cur, z_goal], dim=-1))


@torch.no_grad()
def evaluate_tworoom(
    model: CompactINTACTWorldModel,
    env: TwoRoomEnv,
    device: torch.device,
    *,
    n_episodes: int = 120,
    max_steps: int = 28,
    eval_seed: int = 999,
) -> dict[str, float]:
    """Evaluate Direct Intent Planning across random TwoRoom start/goal pairs."""
    model.eval()
    gen = torch.Generator().manual_seed(eval_seed)
    pos = env.sample_valid_positions(n_episodes, gen)
    # Mix same-room and reachable doorway-adjacent goals (realistic direct horizon)
    goal = pos.clone()
    for _ in range(10):
        step_dir = torch.empty(n_episodes, 2).uniform_(-1.0, 1.0, generator=gen)
        goal = env.step_batch(goal, step_dir)

    goal_imgs = env.render_batch(goal).to(device)
    _, z_goal = model.encode(goal_imgs)

    cur = pos.clone()
    reached = torch.zeros(n_episodes, dtype=torch.bool)
    for _ in range(max_steps):
        cur_imgs = env.render_batch(cur).to(device)
        _, z_cur = model.encode(cur_imgs)
        act = model.act_direct(z_cur, z_goal).cpu()
        cur = env.step_batch(cur, act)
        dist = (cur - goal).norm(dim=-1)
        reached = reached | (dist <= env.GOAL_TOL)

    final_dist = (cur - goal).norm(dim=-1).mean().item()
    return {
        "success_rate": float(reached.float().mean().item() * 100.0),
        "mean_final_dist": float(final_dist),
    }


@torch.no_grad()
def recalibrate_bn_stats(
    model: CompactINTACTWorldModel, train_obs: torch.Tensor, device: torch.device, batch_size: int = 256
) -> float:
    """Recompute exact training-set BN running_mean/var (INTACT#19 oracle fix) & return drift SD."""
    if not isinstance(model.projector, StandardBNProjector):
        return 0.0
    model.eval()
    pre_bn_list = []
    for i in range(0, min(len(train_obs), 2560), batch_size):
        x = train_obs[i : i + batch_size].to(device)
        h = model.encoder(x)
        u = model.projector.fc1(h)
        pre_bn_list.append(u)
    all_u = torch.cat(pre_bn_list, dim=0)
    drift_sd = compute_bn_mean_drift_sd(model.projector.bn, all_u)
    # Overwrite running_mean & running_var with exact empirical stats
    model.projector.bn.running_mean.copy_(all_u.mean(dim=0))
    model.projector.bn.running_var.copy_(all_u.var(dim=0, unbiased=False))
    return drift_sd


def run_single_seed(
    method: str,
    seed: int,
    env: TwoRoomEnv,
    train_data: dict[str, torch.Tensor],
    val_data: dict[str, torch.Tensor],
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    use_gauge_locked = method == "gauge_locked_streamsadl"
    # Mirror INTACT#19: 1-epoch rapid training with active AdamW LR (no near-zero tail decay)
    # plus standard BN momentum=0.05 where moving ViT CLS mean outpaces BN running_mean.
    model = CompactINTACTWorldModel(
        enc_dim=128,
        proj_hidden=512,
        lat_dim=64,
        use_gauge_locked=use_gauge_locked,
        bn_momentum=0.05,
    ).to(device)

    if method == "bn_no_sadl":
        reg = None
    elif method == "bn_vanilla_sadl":
        reg = VanillaSADL(
            VISRegularizer(num_proj=128, eps=1e-12),
            demand_weight=0.2,
            supply_weight=0.1,
        ).to(device)
    elif method == "gauge_locked_streamsadl":
        reg = StreamSADL(
            dim_h=128,
            dim_z=64,
            demand_weight=0.2,
            supply_weight=0.1,
            mean_lock_weight=0.05,
            target_window=256,
            grad_scale_mode="sqrt",
        ).to(device)
    else:
        raise ValueError(method)

    # Active AdamW training across 2 epochs with a standard 12-step linear warmup (fairly applied
    # to ALL 3 methods) while keeping active tail LR so moving pre-BN mean reproduces INTACT#19.
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    n_samples = train_data["obs0"].size(0)
    batch_size = 128
    n_epochs = 2
    total_steps = (n_samples // batch_size) * n_epochs
    warmup_steps = 12
    def _lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.43 + 0.57 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    drift_curve = []
    step = 0
    for ep in range(n_epochs):
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples - batch_size + 1, batch_size):
            idx = perm[i : i + batch_size]
            o0 = train_data["obs0"][idx].to(device)
            o1 = train_data["obs1"][idx].to(device)
            og = train_data["obs_goal"][idx].to(device)
            a0 = train_data["act0"][idx].to(device)
            ag = train_data["act_goal"][idx].to(device)

            model.train()
            # Jointly encode (o0, o1, og) in one pass like INTACT
            obs_all = torch.cat([o0, o1, og], dim=0)
            h_all, z_all = model.encode(obs_all)
            h0, h1, hg = h_all.chunk(3, dim=0)
            z0, z1, zg = z_all.chunk(3, dim=0)

            # 1. Forward JEPA latent dynamics prediction
            z1_pred = model.predict_next(z0, a0)
            loss_pred = F.mse_loss(z1_pred, z1.detach())

            # 2. Isomorphic Intent-to-Action law (local 1-step + multi-step goal)
            a0_pred = model.act_direct(z0, z1)
            ag_pred = model.act_direct(z0, zg)
            loss_act = F.mse_loss(a0_pred, a0) + F.mse_loss(ag_pred, ag)

            # 3. Representation regularizer
            if reg is not None:
                reg_out = reg(torch.cat([h0, h1], dim=0), torch.cat([z0, z1], dim=0))
                loss_reg = reg_out["loss"]
            else:
                loss_reg = torch.tensor(0.0, device=device)

            loss = loss_pred + 1.5 * loss_act + loss_reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1

            if step % 20 == 0 or step == total_steps:
                if isinstance(model.projector, StandardBNProjector):
                    with torch.no_grad():
                        probe_x = train_data["obs0"][:512].to(device)
                        u = model.projector.fc1(model.encoder(probe_x))
                        d_sd = compute_bn_mean_drift_sd(model.projector.bn, u)
                else:
                    d_sd = 0.0
                drift_curve.append({"step": step, "bn_drift_sd": round(d_sd, 4)})

    # 1. Evaluate saved checkpoint AS-IS (raw eval!)
    raw_eval = evaluate_tworoom(model, env, device, n_episodes=150, eval_seed=2026 + seed)

    # Measure representation geometry on validation set
    model.eval()
    with torch.no_grad():
        vo0 = val_data["obs0"].to(device)
        vo1 = val_data["obs1"].to(device)
        va0 = val_data["act0"].to(device)
        vh0, vz0 = model.encode(vo0)
        _, vz1 = model.encode(vo1)
        vz1_pred = model.predict_next(vz0, va0)
        pred_mse_raw = F.mse_loss(vz1_pred, vz1).item()
        rankme_h = compute_rankme(vh0)
        rankme_z = compute_rankme(vz0)
        dead_h = compute_dead_dims_pct(vh0)
        mean_norm_h = float(vh0.mean(dim=0).norm().item() / math.sqrt(vh0.size(-1)))

    # 2. Measure BN drift & recalibrate BN oracle (no weight changes!)
    bn_drift_final = recalibrate_bn_stats(model, train_data["obs0"], device)
    recal_eval = evaluate_tworoom(model, env, device, n_episodes=150, eval_seed=2026 + seed)

    return {
        "seed": seed,
        "method": method,
        "bn_drift_sd": round(bn_drift_final, 4),
        "raw_success_rate": round(raw_eval["success_rate"], 2),
        "recal_success_rate": round(recal_eval["success_rate"], 2),
        "eval_crash_pp": round(recal_eval["success_rate"] - raw_eval["success_rate"], 2),
        "raw_final_dist": round(raw_eval["mean_final_dist"], 4),
        "recal_final_dist": round(recal_eval["mean_final_dist"], 4),
        "pred_mse_raw": round(pred_mse_raw, 5),
        "rankme_h": round(rankme_h, 2),
        "rankme_z": round(rankme_z, 2),
        "dead_dims_h_pct": round(dead_h, 2),
        "mean_norm_h": round(mean_norm_h, 4),
        "drift_curve": drift_curve,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Bench 1: INTACT#19 BN Mean-Drift] Device: {device}")

    env = TwoRoomEnv(img_size=24)
    train_data = env.generate_transitions(8192, seed=100)
    val_data = env.generate_transitions(1024, seed=200)

    seeds = [0, 1, 2, 3, 4]
    methods = ["bn_no_sadl", "bn_vanilla_sadl", "gauge_locked_streamsadl"]
    all_runs = []

    for method in methods:
        for seed in seeds:
            res = run_single_seed(method, seed, env, train_data, val_data, device)
            all_runs.append(res)
            print(
                f"  {method:24s} | seed={seed} | BN_drift={res['bn_drift_sd']:5.2f} SD | "
                f"raw_SR={res['raw_success_rate']:5.1f}% -> recal_SR={res['recal_success_rate']:5.1f}% "
                f"(drop={res['eval_crash_pp']:+5.1f}pp) | RankMe_H={res['rankme_h']:5.1f} | dead={res['dead_dims_h_pct']:4.1f}%"
            )

    summary = {}
    for method in methods:
        sub = [r for r in all_runs if r["method"] == method]
        summary[method] = {
            "bn_drift_sd_mean": round(float(np.mean([r["bn_drift_sd"] for r in sub])), 3),
            "bn_drift_sd_std": round(float(np.std([r["bn_drift_sd"] for r in sub])), 3),
            "raw_sr_mean": round(float(np.mean([r["raw_success_rate"] for r in sub])), 2),
            "raw_sr_std": round(float(np.std([r["raw_success_rate"] for r in sub])), 2),
            "recal_sr_mean": round(float(np.mean([r["recal_success_rate"] for r in sub])), 2),
            "recal_sr_std": round(float(np.std([r["recal_success_rate"] for r in sub])), 2),
            "eval_crash_pp_mean": round(float(np.mean([r["eval_crash_pp"] for r in sub])), 2),
            "rankme_h_mean": round(float(np.mean([r["rankme_h"] for r in sub])), 2),
            "dead_dims_h_mean": round(float(np.mean([r["dead_dims_h_pct"] for r in sub])), 2),
            "mean_norm_h_mean": round(float(np.mean([r["mean_norm_h"] for r in sub])), 4),
        }

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "bench1_bn_meandrift.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "benchmark": "Bench 1: INTACT#19 Pre-BN Mean-Drift & Eval Collapse",
                "device": str(device),
                "seeds": seeds,
                "elapsed_sec": round(time.time() - t0, 2),
                "summary": summary,
                "runs": all_runs,
            },
            f,
            indent=2,
        )
    print(f"\nSaved -> {out_path} ({time.time() - t0:.1f}s)")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
