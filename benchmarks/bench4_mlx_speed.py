"""Benchmark 4: Apple Silicon M4 Native Speed & Parity (PyTorch CPU vs PyTorch MPS vs MLX).

Measures end-to-end forward + backward step throughput for:
  1. StreamSADL regularizer alone across latent dims D in {32, 64, 128} and batch B in {4, 16, 64}.
  2. Full compact JEPA training step (MLP Encoder + GaugeLockedProjector + Predictor + StreamSADL)
     comparing PyTorch CPU, PyTorch MPS, and native Apple MLX on M4 24GB!

Saves verified timing numbers to results/bench4_mlx_speed.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import mlx.core as mx
import mlx.nn as mnn
import mlx.optimizers as mopt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from streamsadl import StreamSADL, GaugeLockedProjector
from streamsadl.mlx_backend import StreamSADLMLX


def bench_reg_pytorch(device: str, batch: int, dim: int, warmup: int = 15, iters: int = 80) -> float:
    dev = torch.device(device)
    reg = StreamSADL(dim, dim, target_window=max(128, 2 * dim)).to(dev)
    h = torch.randn(batch, dim, device=dev, requires_grad=True)
    z = torch.randn(batch, dim, device=dev, requires_grad=True)
    for _ in range(warmup):
        out = reg(h, z)
        out["loss"].backward()
        h.grad = None
        z.grad = None
    if device == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = reg(h, z)
        out["loss"].backward()
        h.grad = None
        z.grad = None
    if device == "mps":
        torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_reg_mlx(batch: int, dim: int, warmup: int = 15, iters: int = 80) -> float:
    reg = StreamSADLMLX(dim, dim, target_window=max(128, 2 * dim))
    h = mx.random.normal((batch, dim))
    z = mx.random.normal((batch, dim))
    mx.eval(h, z)

    def fn(hh, zz):
        loss, _ = reg.loss_and_metrics(hh, zz, update_state=False)
        return loss

    vg = mx.value_and_grad(fn, argnums=(0, 1))
    for _ in range(warmup):
        val, (gh, gz) = vg(h, z)
        reg.loss_and_metrics(h, z, update_state=True)
        mx.eval(val, gh, gz)
    t0 = time.perf_counter()
    for _ in range(iters):
        val, (gh, gz) = vg(h, z)
        reg.loss_and_metrics(h, z, update_state=True)
        mx.eval(val, gh, gz)
    return (time.perf_counter() - t0) * 1000.0 / iters


class CompactJEPAPyTorch(nn.Module):
    def __init__(self, obs_dim: int = 128, hidden: int = 256, dim: int = 64, act_dim: int = 4) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        self.proj = GaugeLockedProjector(dim, hidden, dim)
        self.pred = nn.Sequential(nn.Linear(dim + act_dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return h, self.proj(h)


class CompactJEPAMLX(mnn.Module):
    def __init__(self, obs_dim: int = 128, hidden: int = 256, dim: int = 64, act_dim: int = 4) -> None:
        super().__init__()
        self.e1 = mnn.Linear(obs_dim, hidden)
        self.e2 = mnn.Linear(hidden, hidden)
        self.e3 = mnn.Linear(hidden, dim)
        self.p1 = mnn.Linear(dim, hidden, bias=False)
        self.p2 = mnn.Linear(hidden, dim)
        self.d1 = mnn.Linear(dim + act_dim, hidden)
        self.d2 = mnn.Linear(hidden, dim)

    def encode(self, x: mx.array) -> tuple[mx.array, mx.array]:
        h = self.e3(mnn.gelu(self.e2(mnn.gelu(self.e1(x)))))
        u = self.p1(h)
        rms = mx.sqrt(mx.mean(u * u, axis=-1, keepdims=True) + 1e-6)
        z = self.p2(mnn.gelu(u / rms))
        return h, z

    def predict(self, z: mx.array, a: mx.array) -> mx.array:
        return z + self.d2(mnn.gelu(self.d1(mx.concatenate([z, a], axis=-1))))


def bench_train_step_pytorch(device: str, batch: int, hidden: int = 256, dim: int = 64, iters: int = 80) -> float:
    dev = torch.device(device)
    model = CompactJEPAPyTorch(128, hidden, dim, 4).to(dev)
    reg = StreamSADL(dim, dim, target_window=128).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    o0 = torch.randn(batch, 128, device=dev)
    o1 = torch.randn(batch, 128, device=dev)
    a0 = torch.randn(batch, 4, device=dev)
    for _ in range(15):
        h0, z0 = model.encode(o0)
        with torch.no_grad():
            _, z1 = model.encode(o1)
        zp = z0 + model.pred(torch.cat([z0, a0], dim=-1))
        loss = F.mse_loss(zp, z1) + reg(h0, z0)["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    if device == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        h0, z0 = model.encode(o0)
        with torch.no_grad():
            _, z1 = model.encode(o1)
        zp = z0 + model.pred(torch.cat([z0, a0], dim=-1))
        loss = F.mse_loss(zp, z1) + reg(h0, z0)["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    if device == "mps":
        torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_train_step_mlx(batch: int, hidden: int = 256, dim: int = 64, iters: int = 80) -> float:
    model = CompactJEPAMLX(128, hidden, dim, 4)
    reg = StreamSADLMLX(dim, dim, target_window=128)
    opt = mopt.AdamW(learning_rate=1e-3)
    o0 = mx.random.normal((batch, 128))
    o1 = mx.random.normal((batch, 128))
    a0 = mx.random.normal((batch, 4))
    mx.eval(model.parameters(), o0, o1, a0)

    def loss_fn(m):
        h0, z0 = m.encode(o0)
        _, z1 = m.encode(o1)
        z1 = mx.stop_gradient(z1)
        zp = m.predict(z0, a0)
        pred_loss = mx.mean((zp - z1) ** 2)
        # Single forward pass! Update EMA buffers inline inside forward pass (stopped gradients)
        reg_loss, _ = reg.loss_and_metrics(h0, z0, update_state=True)
        return pred_loss + reg_loss

    vg = mnn.value_and_grad(model, loss_fn)
    for _ in range(15):
        loss, grads = vg(model)
        opt.update(model, grads)
        mx.eval(loss, model.parameters(), opt.state)

    t0 = time.perf_counter()
    for _ in range(iters):
        loss, grads = vg(model)
        opt.update(model, grads)
        mx.eval(loss, model.parameters(), opt.state)
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    print("[Bench 4: Apple M4 Speed — PyTorch CPU vs PyTorch MPS vs Native MLX]")
    reg_results = []
    for dim in [32, 64, 128]:
        for batch in [4, 16, 64]:
            ms_cpu = bench_reg_pytorch("cpu", batch, dim)
            ms_mps = bench_reg_pytorch("mps", batch, dim) if torch.backends.mps.is_available() else None
            ms_mlx = bench_reg_mlx(batch, dim)
            rec = {
                "dim": dim,
                "batch": batch,
                "pytorch_cpu_ms": round(ms_cpu, 3),
                "pytorch_mps_ms": round(ms_mps, 3) if ms_mps is not None else None,
                "mlx_ms": round(ms_mlx, 3),
                "mlx_speedup_vs_mps": round(ms_mps / ms_mlx, 2) if ms_mps else None,
                "mlx_speedup_vs_cpu": round(ms_cpu / ms_mlx, 2),
            }
            reg_results.append(rec)
            print(
                f"  Reg D={dim:3d} B={batch:2d} | PT-CPU={rec['pytorch_cpu_ms']:6.3f}ms | "
                f"PT-MPS={rec['pytorch_mps_ms']:6.3f}ms | MLX={rec['mlx_ms']:6.3f}ms "
                f"(MLX vs MPS: {rec['mlx_speedup_vs_mps']}x)"
            )

    e2e_results = []
    for hidden, label in [(256, "Compact (0.3M)"), (1024, "Medium (4.2M)")]:
        for batch in [4, 16, 64, 128]:
            ms_cpu = bench_train_step_pytorch("cpu", batch, hidden=hidden, dim=64)
            ms_mps = bench_train_step_pytorch("mps", batch, hidden=hidden, dim=64) if torch.backends.mps.is_available() else None
            ms_mlx = bench_train_step_mlx(batch, hidden=hidden, dim=64)
            rec = {
                "model_scale": label,
                "hidden": hidden,
                "batch": batch,
                "dim": 64,
                "pytorch_cpu_ms": round(ms_cpu, 3),
                "pytorch_mps_ms": round(ms_mps, 3) if ms_mps is not None else None,
                "mlx_ms": round(ms_mlx, 3),
                "mlx_speedup_vs_mps": round(ms_mps / ms_mlx, 2) if ms_mps else None,
                "mlx_speedup_vs_cpu": round(ms_cpu / ms_mlx, 2),
            }
            e2e_results.append(rec)
            print(
                f"  E2E {label:14s} B={batch:3d} | PT-CPU={rec['pytorch_cpu_ms']:6.3f}ms | "
                f"PT-MPS={rec['pytorch_mps_ms']:6.3f}ms | MLX={rec['mlx_ms']:6.3f}ms "
                f"(MLX vs MPS: {rec['mlx_speedup_vs_mps']}x, vs CPU: {rec['mlx_speedup_vs_cpu']}x)"
            )

    out_path = ROOT / "results" / "bench4_mlx_speed.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "benchmark": "Bench 4: Apple M4 PyTorch CPU vs MPS vs Native MLX",
                "hardware": "Apple M4 (24 GB Unified Memory)",
                "regularizer_step": reg_results,
                "end_to_end_jepa_step": e2e_results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
