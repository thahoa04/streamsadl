"""Benchmark 7: Foundation-Model Width Scaling (D = 512..4096) with BlockDiagonalStreamSADL + Periodic Rotation.

Measures wall-clock forward+backward latency and covariance buffer VRAM/RAM footprint comparing
Dense StreamSADL (`O(D^3)`) vs BlockDiagonalStreamSADL (`O(D^3 / G^2)`) up to `D = 4096`
(V-JEPA 2 / I-JEPA giant backbone width) AND verifies cross-block decorrelation recovery via
periodic random permutation at `D = 512, B = 16`.

Saves complete JSON report to results/bench7_blockdiag_scaling.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from streamsadl import StreamSADL, BlockDiagonalStreamSADL, compute_effective_rank_gated


def time_fn(fn, warmup: int = 4, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / float(iters)


def main() -> None:
    device = torch.device("cpu")  # Clean reproducible AMX/CPU comparison across D=512..4096
    print(f"[Bench 7: BlockDiagonalStreamSADL Scaling D=512..4096] device={device}", flush=True)

    speed_rows = []
    configs = [
        (512, 4),
        (1024, 8),
        (2048, 16),
        (4096, 32),
    ]
    for dim, groups in configs:
        batch = 16
        # Dense only up to D=1024 (D=2048/4096 O(D^3) would take seconds per step!)
        dense_ms = None
        dense_buf_mb = round((3 * dim * dim * 4) / (1024 ** 2), 3)
        if dim <= 1024:
            reg_dense = StreamSADL(dim, dim, target_window=256).to(device)
            h_in = torch.randn(batch, dim, device=device)
            z_in = torch.randn(batch, dim, device=device)

            def run_dense():
                h = h_in.detach().requires_grad_(True)
                z = z_in.detach().requires_grad_(True)
                reg_dense(h, z)["loss"].backward()

            dense_ms = round(time_fn(run_dense, warmup=2, iters=6 if dim == 1024 else 10), 2)

        reg_blk = BlockDiagonalStreamSADL(dim, dim, num_groups=groups, perm_period=32, target_window=256).to(device)
        blk_buf_mb = round((3 * groups * (dim // groups) ** 2 * 4) / (1024 ** 2), 3)
        h_in = torch.randn(batch, dim, device=device)
        z_in = torch.randn(batch, dim, device=device)

        def run_blk():
            h = h_in.detach().requires_grad_(True)
            z = z_in.detach().requires_grad_(True)
            reg_blk(h, z)["loss"].backward()

        blk_ms = round(time_fn(run_blk, warmup=3, iters=10), 2)
        speedup = round(dense_ms / blk_ms, 2) if dense_ms is not None else None
        mem_reduction = round(dense_buf_mb / blk_buf_mb, 1)
        row = {
            "dim": dim,
            "num_groups": groups,
            "block_dim": dim // groups,
            "batch": batch,
            "dense_ms": dense_ms,
            "blockdiag_ms": blk_ms,
            "speedup_vs_dense": speedup,
            "dense_cov_mb": dense_buf_mb,
            "blockdiag_cov_mb": blk_buf_mb,
            "mem_reduction_x": mem_reduction,
        }
        speed_rows.append(row)
        print(
            f"  D={dim:4d} (G={groups:2d}, b={dim//groups:3d}) | dense={str(dense_ms):>7s} ms vs "
            f"block={blk_ms:6.2f} ms ({str(speedup)+'x' if speedup else 'N/A (O(D^3) too slow)':>7s}) | "
            f"covRAM {dense_buf_mb:6.2f}MB -> {blk_buf_mb:5.2f}MB ({mem_reduction}x smaller)",
            flush=True,
        )

    # Quality check: Can BlockDiagonalStreamSADL + Periodic Rotation de-collapse a rank-deficient
    # correlated D=512 embedding at B=16 << 512 (proving cross-block correlation suppression)?
    print("\n[Quality Check: D=512, B=16<<512 Cross-Block Decorrelation via Periodic Permutation]", flush=True)
    torch.manual_seed(42)
    # Start from strongly correlated low-rank linear map (rank ~ 16 out of 512!)
    w_enc = torch.nn.Parameter(torch.randn(512, 32) @ torch.randn(32, 512) * 0.05)
    w_proj = torch.nn.Parameter(torch.eye(512) * 0.5 + torch.randn(512, 512) * 0.02)
    opt = torch.optim.Adam([w_enc, w_proj], lr=3e-2)
    reg = BlockDiagonalStreamSADL(512, 512, num_groups=8, perm_period=15, demand_weight=1.0, supply_weight=0.5)

    x_eval = torch.randn(768, 512)
    with torch.no_grad():
        init_h = compute_effective_rank_gated(x_eval @ w_enc)
        init_z = compute_effective_rank_gated((x_eval @ w_enc) @ w_proj)

    rotations = 0
    for step in range(180):
        x = torch.randn(16, 512)
        opt.zero_grad()
        h = x @ w_enc
        z = h @ w_proj
        loss = reg(h, z)["loss"]
        loss.backward()
        opt.step()
        if reg.step_permutation():
            rotations += 1

    with torch.no_grad():
        final_h = compute_effective_rank_gated(x_eval @ w_enc)
        final_z = compute_effective_rank_gated((x_eval @ w_enc) @ w_proj)
        # Measure mean off-diagonal correlation across ALL 512x512 pairs (including cross-block!)
        z_ev = (x_eval @ w_enc) @ w_proj
        zc = z_ev - z_ev.mean(0, keepdim=True)
        zc = zc / zc.std(0, keepdim=True).clamp_min(1e-6)
        corr = (zc.T @ zc) / float(z_ev.size(0))
        off_diag_rms = float((corr - torch.eye(512)).square().mean().sqrt().item())

    quality = {
        "dim": 512,
        "batch": 16,
        "num_groups": 8,
        "steps": 180,
        "rotations": rotations,
        "init_gated_rankme_h": round(init_h["gated_rankme"], 2),
        "final_gated_rankme_h": round(final_h["gated_rankme"], 2),
        "init_gated_rankme_z": round(init_z["gated_rankme"], 2),
        "final_gated_rankme_z": round(final_z["gated_rankme"], 2),
        "final_dead_h_pct": round(final_h["dead_pct"], 2),
        "final_dead_z_pct": round(final_z["dead_pct"], 2),
        "global_off_diag_corr_rms": round(off_diag_rms, 4),
    }
    print(f"  Quality D=512 B=16: {quality}", flush=True)

    out_path = ROOT / "results" / "bench7_blockdiag_scaling.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "benchmark": "Bench 7: BlockDiagonalStreamSADL Scaling (D=512..4096) & Periodic Rotation",
                "device": str(device),
                "speed_and_memory": speed_rows,
                "cross_block_decorrelation_d512": quality,
            },
            f,
            indent=2,
        )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
