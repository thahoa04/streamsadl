"""Benchmark 6 (v2): Official zju3dv/SADL TwoRoom Dataset (12.78 GB HDF5) + Pre-LN ViT-Tiny (192-2048-192) on NVIDIA CUDA.

Fixes all methodological & architectural defects caught in our Bench 6 v1 self-audit:
  1. Uses Pre-LN ViT-tiny (norm_first=True) + ImageNet pixel normalization (matching official
     HuggingFace ViTModel in zju3dv/SADL) instead of unstable scratch Post-LN ViT.
  2. Uses T=4 contiguous frameskip=5 trajectory windows (matching official multi-frame JEPA
     dynamics + INTACT intent-to-action operator) rather than isolated 2-frame pairs.
  3. Uses fixed delta=1e-3 (avoiding adaptive_delta=0.25's 333x weakening of zero-repulsion)
     and balanced demand/supply weights (0.4 / 0.2) + linear warmup + cosine LR.
  4. Uses strictly episode-disjoint train/val splits with SHUFFLED multi-episode Ridge probe
     sampling for true 2D `pos_agent` recovery R^2 (fixing the v1 unshuffled prefix bug).
  5. Enforces amplitude-gated RankMe (`compute_effective_rank_gated`) on every arm so
     scale-invariant noise-floor collapse can NEVER masquerade as healthy rank.

Supports `--local-smoke` for zero-CU local verification on Mac M4 before launching on Colab CUDA.
Saves complete JSON report to results/bench6_official_tworoom_cuda.json.
"""

from __future__ import annotations

import argparse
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
    StandardBNProjector,
    compute_effective_rank_gated,
    compute_bn_mean_drift_sd,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def download_tworoom_h5(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "datasets" / "tworoom.h5"
    if target.exists() and target.stat().st_size > 1_000_000_000:
        print(f"Found cached official tworoom.h5 ({target.stat().st_size / 1e9:.2f} GB)", flush=True)
        return target
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    print("Downloading official DavidSunok/SADL datasets/tworoom.h5 (12.78 GB)...", flush=True)
    path = hf_hub_download(
        repo_id="DavidSunok/SADL",
        filename="datasets/tworoom.h5",
        local_dir=str(cache_dir),
    )
    print(f"Downloaded {path} in {time.time() - t0:.1f}s", flush=True)
    return Path(path)


def load_tworoom_windows_in_ram(
    h5_path: Path,
    *,
    max_train_clips: int = 2400,
    max_val_clips: int = 450,
    seq_len: int = 4,
    frameskip: int = 5,
    resize_to: int = 112,
):
    """Load real episode-disjoint T-frame windows from official tworoom.h5, resized in RAM."""
    import h5py
    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass

    t0 = time.time()
    span = (seq_len - 1) * frameskip
    with h5py.File(h5_path, "r") as f:
        keys = list(f.keys())
        print("Official tworoom.h5 keys:", {k: (f[k].shape, str(f[k].dtype)) for k in keys}, flush=True)
        pix_ds = f["pixels"]
        act_ds = f["action"]
        pos_ds = f["pos_agent"] if "pos_agent" in f else None
        ep_len_key = "ep_len" if "ep_len" in f else ("episode_len" if "episode_len" in f else None)
        ep_lens = f[ep_len_key][:] if ep_len_key is not None else np.array([len(pix_ds)])
        offsets = f["ep_offset"][:] if "ep_offset" in f else np.concatenate([[0], np.cumsum(ep_lens[:-1])])
        n_eps = len(ep_lens)

        # Strict episode-level split (zero trajectory leakage)
        rng = np.random.RandomState(42)
        all_eps = rng.permutation(n_eps)
        n_val_eps = max(50, int(n_eps * 0.15))
        val_eps = all_eps[:n_val_eps]
        train_eps = all_eps[n_val_eps:]

        def extract_clips(ep_pool, limit, seed):
            r = np.random.RandomState(seed)
            # Sample many distinct episodes (<= 6 clips per episode) for rich spatial coverage!
            n_choose = min(len(ep_pool), max(limit // 4, 80))
            chosen = np.sort(r.choice(ep_pool, size=n_choose, replace=False))
            clips_pix, clips_act, clips_pos = [], [], []
            for ep in chosen:
                L = int(ep_lens[ep])
                if L <= span + 1:
                    continue
                off = int(offsets[ep])
                ep_pix = pix_ds[off : off + L]  # [L, H, W, 3] uint8
                ep_act = act_ds[off : off + L]  # [L, A]
                ep_pos = pos_ds[off : off + L] if pos_ds is not None else np.zeros((L, 2), dtype=np.float32)

                # Downsample spatial resolution immediately if needed (224->112 via stride-2 / avg) to save RAM
                if ep_pix.shape[1] == 224 and resize_to == 112:
                    ep_pix = ep_pix[:, ::2, ::2, :]

                valid_starts = list(range(0, L - span, frameskip))
                r.shuffle(valid_starts)
                for s in valid_starts[:6]:
                    idx_t = [s + k * frameskip for k in range(seq_len)]
                    clips_pix.append(ep_pix[idx_t])  # [T, H, W, 3]
                    a_seq = [
                        np.asarray(ep_act[s + k * frameskip : s + (k + 1) * frameskip], dtype=np.float32).mean(axis=0)
                        for k in range(seq_len - 1)
                    ]
                    clips_act.append(np.stack(a_seq, axis=0))  # [T-1, A]
                    clips_pos.append(np.asarray(ep_pos[idx_t], dtype=np.float32))  # [T, 2]
                    if len(clips_pix) >= limit:
                        break
                if len(clips_pix) >= limit:
                    break

            pix = np.stack(clips_pix, axis=0)  # [N, T, H, W, 3] uint8
            pix = np.transpose(pix, (0, 1, 4, 2, 3))  # [N, T, 3, H, W]
            act = np.stack(clips_act, axis=0).astype(np.float32)  # [N, T-1, A]
            pos = np.stack(clips_pos, axis=0).astype(np.float32)  # [N, T, 2]
            # Shuffle clip order thoroughly so slices never bias to early episodes!
            perm = r.permutation(len(pix))
            return pix[perm], act[perm], pos[perm]

        tr_pix, tr_act, tr_pos = extract_clips(train_eps, max_train_clips, seed=101)
        va_pix, va_act, va_pos = extract_clips(val_eps, max_val_clips, seed=202)

        a_mean = tr_act.reshape(-1, tr_act.shape[-1]).mean(axis=0, keepdims=True)
        a_std = np.maximum(tr_act.reshape(-1, tr_act.shape[-1]).std(axis=0, keepdims=True), 1e-4)
        tr_act = (tr_act - a_mean) / a_std
        va_act = (va_act - a_mean) / a_std

    print(
        f"Loaded official TwoRoom clips in {time.time() - t0:.1f}s | "
        f"train={tr_pix.shape} act={tr_act.shape} pos={tr_pos.shape} | val={va_pix.shape}",
        flush=True,
    )
    return (tr_pix, tr_act, tr_pos), (va_pix, va_act, va_pos)


def make_synthetic_smoke_windows(n_train: int = 160, n_val: int = 64, seq_len: int = 4, img_size: int = 56):
    """Lightweight synthetic TwoRoom-like trajectories for zero-CU local smoke testing."""
    rng = np.random.RandomState(7)

    def gen(n):
        pix = np.zeros((n, seq_len, 3, img_size, img_size), dtype=np.uint8)
        act = np.zeros((n, seq_len - 1, 2), dtype=np.float32)
        pos = np.zeros((n, seq_len, 2), dtype=np.float32)
        yy, xx = np.meshgrid(np.linspace(-1, 1, img_size), np.linspace(-1, 1, img_size), indexing="ij")
        for i in range(n):
            p = rng.uniform(-0.7, 0.7, size=2)
            for t in range(seq_len):
                pos[i, t] = p
                # Beige room background + central dividing wall + bright colored agent dot
                img = np.full((3, img_size, img_size), 210, dtype=np.float32)
                wall = (np.abs(xx) < 0.08) & (np.abs(yy) > 0.25)
                img[:, wall] = np.array([[70.0], [70.0], [80.0]])
                dist2 = (xx - p[0]) ** 2 + (yy - p[1]) ** 2
                blob = np.exp(-dist2 / (2 * 0.10 ** 2))
                img[0] = img[0] * (1 - blob) + 235 * blob
                img[1] = img[1] * (1 - blob) + 45 * blob
                img[2] = img[2] * (1 - blob) + 45 * blob
                pix[i, t] = np.clip(img, 0, 255).astype(np.uint8)
                if t < seq_len - 1:
                    a = rng.uniform(-0.25, 0.25, size=2)
                    act[i, t] = a
                    p = np.clip(p + a, -0.85, 0.85)
        return pix, act, pos

    tr = gen(n_train)
    va = gen(n_val)
    a_mean = tr[1].reshape(-1, 2).mean(0, keepdims=True)
    a_std = np.maximum(tr[1].reshape(-1, 2).std(0, keepdims=True), 1e-4)
    return (tr[0], (tr[1] - a_mean) / a_std, tr[2]), (va[0], (va[1] - a_mean) / a_std, va[2])


class PreLNViTTiny(nn.Module):
    """Pre-LN ViT-tiny matching HuggingFace ViTModel geometry (192-d, depth=6, heads=3)."""

    def __init__(
        self,
        img_size: int = 112,
        patch_size: int = 14,
        embed_dim: int = 192,
        depth: int = 6,
        heads: int = 3,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN: immune to scratch depth-6 CLS attention collapse!
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.register_buffer("pix_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("pix_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, 3, H, W] in [0, 1]
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.pix_mean) / self.pix_std
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)  # [N, P, 192]
        cls = self.cls_token.expand(x.size(0), -1, -1)
        seq = torch.cat([cls, tok], dim=1) + self.pos_embed
        out = self.norm(self.blocks(seq))
        # Official SADL supports cls or mean_pool; use cls + patch mean blend? No: pure CLS to stay faithful!
        return out[:, 0]


class OfficialTwoRoomJEPA(nn.Module):
    """Exact 192-2048-192 projector + dynamics predictor + INTACT displacement intent actor."""

    def __init__(
        self,
        act_dim: int,
        use_gauge_locked: bool = False,
        img_size: int = 112,
        patch_size: int = 14,
        depth: int = 6,
    ) -> None:
        super().__init__()
        self.encoder = PreLNViTTiny(img_size=img_size, patch_size=patch_size, embed_dim=192, depth=depth, heads=3)
        if use_gauge_locked:
            self.projector: nn.Module = GaugeLockedProjector(192, 2048, 192)
        else:
            self.projector = StandardBNProjector(192, 2048, 192, momentum=0.1)

        self.predictor = nn.Sequential(
            nn.Linear(192 + act_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 192),
        )
        # INTACT local-intent operator: predicts a_t from (z_t, z_{t+1} - z_t)
        self.intent_actor = nn.Sequential(
            nn.Linear(192 * 2, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, act_dim),
        )

    def encode_flat(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        z = self.projector(h)
        return h, z


def run_tworoom_regime(
    train_tuple,
    val_tuple,
    *,
    batch_clips: int,
    steps: int,
    img_size: int,
    patch_size: int,
    depth: int,
    device: torch.device,
    seed: int = 3072,
) -> dict:
    tr_pix, tr_act, tr_pos = train_tuple
    va_pix, va_act, va_pos = val_tuple
    seq_len = tr_pix.shape[1]
    act_dim = tr_act.shape[-1]
    n_frames_per_step = batch_clips * seq_len

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)

    methods = ["bn_no_sadl", "bn_vanilla_sadl", "gauge_locked_streamsadl"]
    regime_out = {}

    for method in methods:
        torch.manual_seed(seed)
        np.random.seed(seed)
        use_gl = method == "gauge_locked_streamsadl"
        model = OfficialTwoRoomJEPA(
            act_dim=act_dim,
            use_gauge_locked=use_gl,
            img_size=img_size,
            patch_size=patch_size,
            depth=depth,
        ).to(device)

        if method == "bn_no_sadl":
            reg = None
        elif method == "bn_vanilla_sadl":
            reg = VanillaSADL(
                VISRegularizer(num_proj=128, eps=1e-12),
                demand_weight=0.5,
                supply_weight=0.2,
            ).to(device)
        else:
            # Fixed delta=1e-3 + Log-Energy Mean Lock (matched demand/supply weights with VanillaSADL!)
            reg = StreamSADL(
                dim_h=192,
                dim_z=192,
                demand_weight=0.5,
                supply_weight=0.2,
                mean_lock_weight=0.5,
                mean_lock_mode="log_energy",
                delta=1e-3,
                adaptive_delta=False,
                target_window=384,
                grad_scale_mode="exact",
            ).to(device)

        base_lr = 5e-4  # Matches official protocol.py COMMON lr=5e-4
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        warmup = max(20, int(steps * 0.08))

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        n_tr = len(tr_pix)

        for st in range(steps):
            if st < warmup:
                lr_mult = float(st + 1) / float(warmup)
            else:
                prog = float(st - warmup) / float(max(1, steps - warmup))
                # Active cosine tail (min 0.25x, matching INTACT#19 live-training evaluation regime)
                lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = base_lr * lr_mult

            idx = np.random.randint(0, n_tr, size=batch_clips)
            pix = torch.from_numpy(tr_pix[idx]).to(device, dtype=torch.float32) / 255.0  # [B, T, 3, H, W]
            act = torch.from_numpy(tr_act[idx]).to(device, dtype=torch.float32)  # [B, T-1, A]
            B, T = pix.shape[:2]

            model.train()
            opt.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                h_flat, z_flat = model.encode_flat(pix.reshape(B * T, 3, pix.shape[-2], pix.shape[-1]))
                z_seq = z_flat.reshape(B, T, 192)
                z_cur = z_seq[:, :-1]  # [B, T-1, 192]
                z_nxt = z_seq[:, 1:]   # [B, T-1, 192]

                # Adjacent forward prediction (un-detached target matches official train.py line 242!)
                z_pred = z_cur + model.predictor(torch.cat([z_cur, act], dim=-1))
                loss_pred = F.mse_loss(z_pred, z_nxt)

                # INTACT local-displacement intent operator: (z_t, z_{t+1} - z_t) -> a_t
                intent = z_nxt - z_cur
                a_pred = model.intent_actor(torch.cat([z_cur, intent], dim=-1))
                loss_act = F.mse_loss(a_pred, act)

                loss_reg = reg(h_flat, z_flat)["loss"] if reg is not None else z_flat.new_zeros(())
                loss = loss_pred + 1.0 * loss_act + loss_reg

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t0
        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0
        )

        # Evaluate saved checkpoint RAW on episode-disjoint validation clips!
        @torch.no_grad()
        def eval_split():
            model.eval()
            hs, zs, ys, act_errs, pred_errs = [], [], [], [], []
            for i in range(0, len(va_pix), 32):
                bpix = torch.from_numpy(va_pix[i : i + 32]).to(device, dtype=torch.float32) / 255.0
                bact = torch.from_numpy(va_act[i : i + 32]).to(device, dtype=torch.float32)
                bpos = va_pos[i : i + 32]
                bb, tt = bpix.shape[:2]
                bh, bz = model.encode_flat(bpix.reshape(bb * tt, 3, bpix.shape[-2], bpix.shape[-1]))
                bz_seq = bz.reshape(bb, tt, 192)
                bz_cur, bz_nxt = bz_seq[:, :-1], bz_seq[:, 1:]
                bz_pred = bz_cur + model.predictor(torch.cat([bz_cur, bact], dim=-1))
                ba_pred = model.intent_actor(torch.cat([bz_cur, bz_nxt - bz_cur], dim=-1))

                hs.append(bh.cpu())
                zs.append(bz.cpu())
                ys.append(bpos.reshape(bb * tt, -1))
                act_errs.append(F.mse_loss(ba_pred, bact, reduction="none").mean(dim=-1).cpu())
                pred_errs.append(F.mse_loss(bz_pred, bz_nxt, reduction="none").mean(dim=-1).cpu())

            H_ev = torch.cat(hs, 0)
            Z_ev = torch.cat(zs, 0)
            Y_ev = np.concatenate(ys, axis=0)

            # Extract shuffled training frames (up to 1024 frames across diverse episodes) for Ridge pos_agent probe
            probe_clips = min(len(tr_pix), 256)  # already shuffled across all train episodes!
            ths, tzs, tys = [], [], []
            for i in range(0, probe_clips, 32):
                bpix = torch.from_numpy(tr_pix[i : i + 32]).to(device, dtype=torch.float32) / 255.0
                bb, tt = bpix.shape[:2]
                th, tz = model.encode_flat(bpix.reshape(bb * tt, 3, bpix.shape[-2], bpix.shape[-1]))
                ths.append(th.cpu())
                tzs.append(tz.cpu())
                tys.append(tr_pos[i : i + 32].reshape(bb * tt, -1))
            H_tr = torch.cat(ths, 0).double()
            Z_tr = torch.cat(tzs, 0).double()
            Y_tr = np.concatenate(tys, axis=0)

            def _ridge_r2(xtr, ytr_np, xte, yte_np):
                mu = xtr.mean(0, keepdim=True)
                sd = xtr.std(0, keepdim=True).clamp_min(1e-6)
                xn_tr = (xtr - mu) / sd
                xn_te = (xte.double() - mu) / sd
                yt = torch.from_numpy(ytr_np).double()
                ye = torch.from_numpy(yte_np).double()
                y_mu = yt.mean(0, keepdim=True)
                reg_eye = 10.0 * torch.eye(xn_tr.size(1), dtype=torch.float64)
                w = torch.linalg.solve(xn_tr.T @ xn_tr + reg_eye, xn_tr.T @ (yt - y_mu))
                p = xn_te @ w + y_mu
                ss_res = (ye - p).square().sum().item()
                ss_tot = max((ye - ye.mean(0, keepdim=True)).square().sum().item(), 1e-12)
                return float(1.0 - ss_res / ss_tot)

            pos_r2_h = _ridge_r2(H_tr, Y_tr, H_ev, Y_ev)
            pos_r2_z = _ridge_r2(Z_tr, Y_tr, Z_ev, Y_ev)

            gh = compute_effective_rank_gated(H_ev)
            gz = compute_effective_rank_gated(Z_ev)
            z_var = Z_ev.var(0, unbiased=False).mean().clamp_min(1e-6).item()
            return {
                "act_mse": float(torch.cat(act_errs).mean().item()),
                "norm_pred_mse": float(torch.cat(pred_errs).mean().item() / z_var),
                "pos_r2_h": pos_r2_h,
                "pos_r2_z": pos_r2_z,
                "raw_rankme_h": gh["raw_rankme"],
                "gated_rankme_h": gh["gated_rankme"],
                "dead_h_pct": gh["dead_pct"],
                "std_h_mean": gh["mean_std"],
                "raw_rankme_z": gz["raw_rankme"],
                "gated_rankme_z": gz["gated_rankme"],
                "dead_z_pct": gz["dead_pct"],
                "std_z_mean": gz["mean_std"],
                "amplitude_valid": bool(gh["amplitude_valid"] and gz["amplitude_valid"]),
            }

        raw_ev = eval_split()

        # Measure true pre-BN drift and recalibrate BN oracle (only if StandardBNProjector)
        bn_drift_sd = 0.0
        pre_bn_std_median = 0.0
        if isinstance(model.projector, StandardBNProjector):
            with torch.no_grad():
                model.eval()
                us = []
                for i in range(0, min(len(tr_pix), 256), 32):
                    bpix = torch.from_numpy(tr_pix[i : i + 32]).to(device, dtype=torch.float32) / 255.0
                    bb, tt = bpix.shape[:2]
                    uh = model.encoder(bpix.reshape(bb * tt, 3, bpix.shape[-2], bpix.shape[-1]))
                    us.append(model.projector.fc1(uh))
                all_u = torch.cat(us, 0)
                pre_bn_std_median = float(all_u.std(dim=0, unbiased=False).median().item())
                bn_drift_sd = compute_bn_mean_drift_sd(model.projector.bn, all_u)
                model.projector.bn.running_mean.copy_(all_u.mean(dim=0))
                model.projector.bn.running_var.copy_(all_u.var(dim=0, unbiased=False))
        recal_ev = eval_split()

        rec = {
            "batch_clips": batch_clips,
            "frames_per_step": n_frames_per_step,
            "steps": steps,
            "elapsed_sec": round(elapsed, 2),
            "ms_per_step": round(elapsed * 1000.0 / steps, 2),
            "peak_vram_gb": peak_vram_gb,
            "bn_drift_sd": round(bn_drift_sd, 4),
            "pre_bn_std_median": round(pre_bn_std_median, 5),
            "raw_act_mse": round(raw_ev["act_mse"], 4),
            "recal_act_mse": round(recal_ev["act_mse"], 4),
            "raw_norm_pred_mse": round(raw_ev["norm_pred_mse"], 4),
            "pos_r2_h": round(raw_ev["pos_r2_h"], 4),
            "pos_r2_z_raw": round(raw_ev["pos_r2_z"], 4),
            "pos_r2_z_recal": round(recal_ev["pos_r2_z"], 4),
            "gated_rankme_h": round(raw_ev["gated_rankme_h"], 2),
            "gated_rankme_z": round(raw_ev["gated_rankme_z"], 2),
            "raw_rankme_h": round(raw_ev["raw_rankme_h"], 2),
            "raw_rankme_z": round(raw_ev["raw_rankme_z"], 2),
            "dead_h_pct": round(raw_ev["dead_h_pct"], 2),
            "dead_z_pct": round(raw_ev["dead_z_pct"], 2),
            "std_h_mean": round(raw_ev["std_h_mean"], 4),
            "std_z_mean": round(raw_ev["std_z_mean"], 4),
            "amplitude_valid": raw_ev["amplitude_valid"],
        }
        regime_out[method] = rec
        print(
            f"  [TwoRoom N={n_frames_per_step:2d} (B={batch_clips}x{seq_len})] {method:24s} | "
            f"valid={str(rec['amplitude_valid']):5s} deadH/Z={rec['dead_h_pct']:4.1f}/{rec['dead_z_pct']:4.1f}% "
            f"stdZ={rec['std_z_mean']:.3f} | BN_drift={rec['bn_drift_sd']:5.2f} SD | "
            f"actMSE={rec['raw_act_mse']:.4f}->{rec['recal_act_mse']:.4f} | "
            f"posR2 H={rec['pos_r2_h']:.3f} Z={rec['pos_r2_z_raw']:.3f}->{rec['pos_r2_z_recal']:.3f} | "
            f"gRankMe H={rec['gated_rankme_h']:5.1f} Z={rec['gated_rankme_z']:5.1f} | {rec['ms_per_step']:.1f}ms",
            flush=True,
        )
    return regime_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-smoke", action="store_true", help="Run fast synthetic smoke test locally (0 CU)")
    parser.add_argument("--steps-small", type=int, default=420)
    parser.add_argument("--steps-mid", type=int, default=380)
    args = parser.parse_args()

    t0 = time.time()
    if args.local_smoke:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"[Bench 6 v2 LOCAL SMOKE TEST] device={device}", flush=True)
        train_tuple, val_tuple = make_synthetic_smoke_windows(n_train=160, n_val=64, seq_len=4, img_size=56)
        res = run_tworoom_regime(
            train_tuple, val_tuple,
            batch_clips=4, steps=60, img_size=56, patch_size=14, depth=3, device=device,
        )
        print("SMOKE_OK:", {k: (v["amplitude_valid"], v["gated_rankme_h"], v["pos_r2_h"], v["raw_act_mse"]) for k, v in res.items()})
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Bench 6 v2: Official DavidSunok/SADL tworoom.h5 + Pre-LN ViT-tiny (192-2048-192)] GPU={gpu_name}", flush=True)

    img_size = 112 if "T4" in gpu_name else 224
    h5_path = download_tworoom_h5(Path("/content/hf_sadl"))
    train_tuple, val_tuple = load_tworoom_windows_in_ram(
        h5_path, max_train_clips=2400, max_val_clips=450, seq_len=4, frameskip=5, resize_to=img_size
    )

    # Small-batch regime: B=4 clips x T=4 frames = 16 frames/step (N=16 << D=192)
    res_n16 = run_tworoom_regime(
        train_tuple, val_tuple,
        batch_clips=4, steps=args.steps_small, img_size=img_size, patch_size=14, depth=6, device=device,
    )
    # Mid-batch regime: B=16 clips x T=4 frames = 64 frames/step (N=64 < D=192)
    res_n64 = run_tworoom_regime(
        train_tuple, val_tuple,
        batch_clips=16, steps=args.steps_mid, img_size=img_size, patch_size=14, depth=6, device=device,
    )

    out_path = ROOT / "results" / "bench6_official_tworoom_cuda.json"
    out_path.parent.mkdir(exist_ok=True)
    payload = {
        "benchmark": "Bench 6 v2: Official DavidSunok/SADL tworoom.h5 + Pre-LN ViT-tiny (192-2048-192) on NVIDIA CUDA",
        "version": "v2_preln_amplitude_gated",
        "gpu_name": gpu_name,
        "img_size": img_size,
        "patch_size": 14,
        "embed_dim": 192,
        "projector_hidden": 2048,
        "seq_len": 4,
        "frameskip": 5,
        "elapsed_sec": round(time.time() - t0, 2),
        "small_batch_N16": res_n16,
        "mid_batch_N64": res_n64,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved -> {out_path} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
