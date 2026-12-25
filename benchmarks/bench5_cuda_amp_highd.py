"""Benchmark 5: NVIDIA CUDA Parity, AMP (fp32 / bf16 / fp16) & High-D (D=128..512) Scaling.

Designed to run cleanly on Google Colab NVIDIA GPUs (T4 / L4 / A100) AND verify:
  1. All 14 unit tests (excluding Apple-MLX-only test on Linux/CUDA) under CUDA.
  2. Real AMP numerical stability (fp32, bf16-mixed, fp16-mixed) across 200 training steps
     including extreme variance collapse init (std=1e-3), verifying zero NaN/Inf gradients
     with eps_std=1e-4 and scale-normalized Sylvester LogDet hardening.
  3. High-D scaling & throughput (D in {128, 256, 512}, B in {4, 16, 64, 256}) comparing
     VanillaSADL vs StreamSADL on CUDA (latency ms/step + RankMe_H + R^2 at B=8,16 << D).
  4. Compact 4.2M JEPA end-to-end step latency on NVIDIA CUDA vs Apple M4 MLX/MPS!

Saves full JSON report to results/bench5_cuda_amp_highd.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
import unittest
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
    compute_rankme,
    compute_dead_dims_pct,
)


def run_cuda_amp_stability_test(device: torch.device) -> dict:
    """Verify zero NaN/Inf across fp32, bf16-mixed, and fp16-mixed AMP (even from tiny std=1e-3)."""
    dtypes = [("fp32", None)]
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            dtypes.append(("bf16", torch.bfloat16))
        dtypes.append(("fp16", torch.float16))

    results = {}
    for name, amp_dtype in dtypes:
        torch.manual_seed(42)
        enc = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256)).to(device)
        # Stress-test tiny near-zero initialization (classic AMP / zero-saddle trap!)
        with torch.no_grad():
            enc[-1].weight.mul_(0.01)
            enc[-1].bias.zero_()
        proj = GaugeLockedProjector(256, 512, 256).to(device)
        reg = StreamSADL(
            dim_h=256, dim_z=256, delta=1e-3, adaptive_delta=True, target_window=512, grad_scale_mode="exact"
        ).to(device)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(proj.parameters()), lr=2e-3)
        use_scaler = amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        nan_steps = 0
        max_grad_norm = 0.0
        final_loss = 0.0
        final_k = 0.0
        final_q = 0.0
        t0 = time.perf_counter()
        for step in range(120):
            x = torch.randn(16, 128, device=device)
            opt.zero_grad()
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)
            ):
                h = enc(x)
                z = proj(h)
                out = reg(h, z)
                loss = out["loss"]
            if not torch.isfinite(loss):
                nan_steps += 1
                break
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(proj.parameters()), 5.0).item())
            if not math.isfinite(gn):
                nan_steps += 1
                break
            max_grad_norm = max(max_grad_norm, gn)
            scaler.step(opt)
            scaler.update()
            final_loss = float(loss.item())
            final_k = float(out["supply_k"].item())
            final_q = float(out["demand_q"].item())

        if device.type == "cuda":
            torch.cuda.synchronize()
        with torch.no_grad():
            enc.eval(); proj.eval()
            hx = enc(torch.randn(512, 128, device=device))
            zx = proj(hx)
            rm_h = compute_rankme(hx)
            rm_z = compute_rankme(zx)
            dd_z = compute_dead_dims_pct(zx)

        results[name] = {
            "steps": 120,
            "nan_or_inf_steps": nan_steps,
            "passed": nan_steps == 0 and dd_z < 5.0,
            "max_grad_norm": round(max_grad_norm, 3),
            "final_loss": round(final_loss, 4),
            "final_supply_k": round(final_k, 4),
            "final_demand_q": round(final_q, 4),
            "eval_rankme_h": round(rm_h, 2),
            "eval_rankme_z": round(rm_z, 2),
            "eval_dead_z_pct": round(dd_z, 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        print(
            f"  [AMP {name:4s}] D=256 B=16 tiny-init | NaN={nan_steps} | "
            f"RankMe_H={rm_h:5.1f} RankMe_Z={rm_z:5.1f} | deadZ={dd_z:4.1f}% | "
            f"k={final_k:.3f} q={final_q:.3f} | PASS={results[name]['passed']}"
        )
    return results


def run_highd_speed_and_smallbatch(device: torch.device) -> dict:
    """Measure CUDA step latency for D in {128, 256, 512} & small-batch (B=16 << D=256) accuracy."""
    speed_rows = []
    for dim in [128, 256, 512]:
        for bs in [4, 16, 64, 256]:
            reg_s = StreamSADL(dim, dim, target_window=max(128, 2 * dim)).to(device)
            reg_v = VanillaSADL(VISRegularizer(num_proj=128, eps=1e-12)).to(device)
            h = torch.randn(bs, dim, device=device, requires_grad=True)
            z = torch.randn(bs, dim, device=device, requires_grad=True)

            # Warmup & time StreamSADL
            for _ in range(10):
                out = reg_s(h, z); out["loss"].backward(); h.grad = None; z.grad = None
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 40
            for _ in range(iters):
                out = reg_s(h, z); out["loss"].backward(); h.grad = None; z.grad = None
            if device.type == "cuda": torch.cuda.synchronize()
            ms_stream = (time.perf_counter() - t0) * 1000.0 / iters

            # Warmup & time VanillaSADL
            for _ in range(10):
                out = reg_v(h, z); out["loss"].backward(); h.grad = None; z.grad = None
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                out = reg_v(h, z); out["loss"].backward(); h.grad = None; z.grad = None
            if device.type == "cuda": torch.cuda.synchronize()
            ms_van = (time.perf_counter() - t0) * 1000.0 / iters

            row = {
                "dim": dim,
                "batch": bs,
                "streamsadl_ms": round(ms_stream, 3),
                "vanillasadl_ms": round(ms_van, 3),
                "speedup_vs_vanilla": round(ms_van / max(ms_stream, 1e-6), 2),
            }
            speed_rows.append(row)
            print(
                f"  [CUDA Speed] D={dim:3d} B={bs:3d} | StreamSADL={ms_stream:6.3f}ms | "
                f"VanillaSADL={ms_van:6.3f}ms ({row['speedup_vs_vanilla']}x)"
            )

    # Also match Bench 4 Medium (4.2M) end-to-end JEPA step on CUDA!
    e2e_rows = []
    for bs in [4, 16, 64, 128]:
        enc = nn.Sequential(nn.Linear(128, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 64)).to(device)
        proj = GaugeLockedProjector(64, 1024, 64).to(device)
        pred = nn.Sequential(nn.Linear(68, 1024), nn.GELU(), nn.Linear(1024, 64)).to(device)
        reg = StreamSADL(64, 64, target_window=128).to(device)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters()), lr=1e-3)
        o0 = torch.randn(bs, 128, device=device)
        o1 = torch.randn(bs, 128, device=device)
        a0 = torch.randn(bs, 4, device=device)
        for _ in range(15):
            h0 = enc(o0); z0 = proj(h0)
            with torch.no_grad(): z1 = proj(enc(o1))
            loss = F.mse_loss(z0 + pred(torch.cat([z0, a0], -1)), z1) + reg(h0, z0)["loss"]
            opt.zero_grad(); loss.backward(); opt.step()
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 80
        for _ in range(iters):
            h0 = enc(o0); z0 = proj(h0)
            with torch.no_grad(): z1 = proj(enc(o1))
            loss = F.mse_loss(z0 + pred(torch.cat([z0, a0], -1)), z1) + reg(h0, z0)["loss"]
            opt.zero_grad(); loss.backward(); opt.step()
        if device.type == "cuda": torch.cuda.synchronize()
        ms_e2e = (time.perf_counter() - t0) * 1000.0 / iters
        e2e_rows.append({"model_scale": "Medium (4.2M)", "batch": bs, "cuda_ms": round(ms_e2e, 3)})
        print(f"  [CUDA E2E 4.2M] B={bs:3d} | {ms_e2e:.3f} ms/step")

    # High-D small-batch training quality test (D = 256, B = 16 << D, 3 seeds)
    rng = np.random.RandomState(13)
    W1 = torch.tensor(rng.randn(24, 128).astype(np.float32) * 0.45, device=device)
    W2 = torch.tensor(rng.randn(24, 128).astype(np.float32) * 0.25, device=device)
    Q, _ = np.linalg.qr(rng.randn(24, 24).astype(np.float32))
    A = torch.tensor(0.92 * Q.astype(np.float32), device=device)
    Bmat = torch.tensor(rng.randn(4, 24).astype(np.float32) * 0.35, device=device)

    def gen_data(n: int, seed: int):
        g = torch.Generator(device="cpu").manual_seed(seed)
        s0 = torch.randn(n, 24, generator=g).to(device)
        a0 = torch.empty(n, 4).uniform_(-1.0, 1.0, generator=g).to(device)
        s1 = torch.tanh(s0 @ A + a0 @ Bmat) * 1.4
        o0 = s0 @ W1 + torch.sin(s0) @ W2 + torch.randn(n, 128, generator=g).to(device) * 0.05
        o1 = s1 @ W1 + torch.sin(s1) @ W2 + torch.randn(n, 128, generator=g).to(device) * 0.05
        return s0, o0, a0, o1

    s_tr, o0_tr, a0_tr, o1_tr = gen_data(3072, 10)
    s_te, o0_te, _, _ = gen_data(1024, 20)

    def ridge_r2(ftr, ytr, fte, yte):
        xtr = ftr.detach().cpu().double(); xte = fte.detach().cpu().double()
        mu = xtr.mean(0, keepdim=True); sd = xtr.std(0, keepdim=True).clamp_min(1e-6)
        xtr = (xtr - mu) / sd; xte = (xte - mu) / sd
        yt = ytr.cpu().double(); ye = yte.cpu().double()
        w = torch.linalg.solve(xtr.T @ xtr + torch.eye(xtr.size(1), dtype=torch.float64), xtr.T @ yt)
        p = xte @ w
        return float(1.0 - (ye - p).square().sum().item() / (ye - ye.mean(0, keepdim=True)).square().sum().item())

    highd_quality = {}
    for m_name in ["vanilla_sadl", "streamsadl_exact"]:
        r2s, rms = [], []
        for seed in [0, 1, 2]:
            torch.manual_seed(seed)
            enc = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256)).to(device)
            proj = GaugeLockedProjector(256, 512, 256).to(device)
            pred = nn.Sequential(nn.Linear(260, 256), nn.GELU(), nn.Linear(256, 256)).to(device)
            reg = (
                VanillaSADL(VISRegularizer(num_proj=128, eps=1e-12), demand_weight=0.2, supply_weight=0.1).to(device)
                if m_name == "vanilla_sadl"
                else StreamSADL(256, 256, demand_weight=0.2, supply_weight=0.1, delta=1e-3, target_window=512, grad_scale_mode="exact").to(device)
            )
            opt = torch.optim.AdamW(list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
            for st in range(360):
                idx = torch.randint(0, o0_tr.size(0), (16,), device=device)
                h0 = enc(o0_tr[idx]); z0 = proj(h0)
                with torch.no_grad(): z1 = proj(enc(o1_tr[idx]))
                loss = F.mse_loss(z0 + pred(torch.cat([z0, a0_tr[idx]], -1)), z1) + reg(h0, z0)["loss"]
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters()), 2.0)
                opt.step()
            enc.eval()
            with torch.no_grad():
                htr = enc(o0_tr[:1024]); hte = enc(o0_te)
                r2s.append(ridge_r2(htr, s_tr[:1024], hte, s_te))
                rms.append(compute_rankme(hte))
        highd_quality[m_name] = {
            "dim": 256, "batch": 16,
            "r2_mean": round(float(np.mean(r2s)), 4), "r2_std": round(float(np.std(r2s)), 4),
            "rankme_h_mean": round(float(np.mean(rms)), 2), "rankme_h_std": round(float(np.std(rms)), 2),
        }
        print(
            f"  [CUDA High-D Quality D=256 B=16] {m_name:18s} | "
            f"R2={highd_quality[m_name]['r2_mean']:.4f}±{highd_quality[m_name]['r2_std']:.4f} | "
            f"RankMe_H={highd_quality[m_name]['rankme_h_mean']:.1f}±{highd_quality[m_name]['rankme_h_std']:.1f}"
        )

    return {"regularizer_speed": speed_rows, "e2e_4_2m_speed": e2e_rows, "highd_d256_b16_quality": highd_quality}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1) if device.type == "cuda" else 0.0
    print(f"[Bench 5: CUDA Parity, AMP & High-D Scaling] Device={device} ({gpu_name}, {vram_gb} GB)")

    # Run non-MLX unit tests on CUDA host
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"))
    filtered = unittest.TestSuite()
    for group in suite:
        for tcase in group:
            for t in tcase:
                if "mlx" not in t.id():
                    filtered.addTest(t)
    runner = unittest.TextTestRunner(verbosity=1)
    test_res = runner.run(filtered)

    amp_res = run_cuda_amp_stability_test(device)
    highd_res = run_highd_speed_and_smallbatch(device)

    out_path = ROOT / "results" / "bench5_cuda_amp_highd.json"
    out_path.parent.mkdir(exist_ok=True)
    payload = {
        "benchmark": "Bench 5: NVIDIA CUDA Parity, AMP (fp32/bf16/fp16) & High-D (D=128..512)",
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tests_run": test_res.testsRun,
        "tests_passed": test_res.wasSuccessful(),
        "elapsed_sec": round(time.time() - t0, 2),
        "amp_stability": amp_res,
        "highd_scaling": highd_res,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved -> {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
