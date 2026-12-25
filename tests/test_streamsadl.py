"""Unit tests verifying mathematical invariants, edge cases, and MPS parity for streamsadl."""

from __future__ import annotations

import math
import unittest
import torch
from torch import nn

from streamsadl import (
    StreamingJointMoments,
    StreamSpectralDemand,
    StreamSADL,
    VanillaSADL,
    SIGRegBaseline,
    GaugeLockedProjector,
    SyncedChannelNormProjector,
    StandardBNProjector,
    BoundedLayerNorm,
    no_dropout,
    LoRALinear,
    inject_lora,
    adapter_parameters,
    JEPAXRayProfiler,
    schur_canonical_capacity,
    relative_excitation_capacity,
    compute_rankme,
    compute_effective_rank_gated,
    compute_bn_mean_drift_sd,
    safe_spd_logdet_branchless,
    BlockDiagonalStreamSADL,
)


class TestStreamSADLMath(unittest.TestCase):
    def test_schur_canonical_matches_official_cholesky_sadl(self) -> None:
        torch.manual_seed(11)
        snr, ridge, eps = 9.0, 1e-3, 1e-8
        for dh, dz in [(12, 20), (20, 12), (16, 16)]:
            h = torch.randn(48, dh, dtype=torch.float64, requires_grad=True)
            z = torch.randn(48, dz, dtype=torch.float64)

            hc = h - h.mean(0, keepdim=True)
            zc = z - z.mean(0, keepdim=True)
            n = float(h.size(0))
            cov_h = hc.T @ hc / n
            cov_z = zc.T @ zc / n
            cov_hz = hc.T @ zc / n

            # Official SADL reference (Cholesky + solve_triangular + Gram) with scale-normalized ridge
            sh = cov_h.diagonal().mean().detach().clamp_min(eps)
            sz = cov_z.diagonal().mean().detach().clamp_min(eps)
            lh = torch.linalg.cholesky(cov_h / sh + (ridge + 1e-7) * torch.eye(dh, dtype=torch.float64))
            lz = torch.linalg.cholesky(cov_z + (ridge * sz + 1e-7) * torch.eye(dz, dtype=torch.float64))
            lw = torch.linalg.solve_triangular(lh, cov_hz / math.sqrt(sh.item()), upper=False)
            can = torch.linalg.solve_triangular(lz, lw.T, upper=False).T
            gram = can @ can.T if dh <= dz else can.T @ can
            r = gram.size(0)
            _, ld = torch.linalg.slogdet(torch.eye(r, dtype=torch.float64) + snr * gram)
            v_ref = (ld / (r * math.log1p(snr))).clamp(0.0, 1.0)
            g_ref = torch.autograd.grad(v_ref, h, retain_graph=True)[0]

            v_schur = schur_canonical_capacity(cov_h, cov_z, cov_hz, ridge=ridge, snr=snr, eps=eps)
            g_schur = torch.autograd.grad(v_schur, h)[0]

            self.assertLess(abs(v_ref.item() - v_schur.item()), 1e-12)
            self.assertLess((g_ref - g_schur).abs().max().item(), 1e-12)

    def test_streaming_joint_covariance_stays_psd_under_tiny_drifting_batches(self) -> None:
        torch.manual_seed(3)
        dh, dz = 24, 16
        sm = StreamingJointMoments(dh, dz, target_window=128, grad_scale_mode="exact")
        for step in range(40):
            # Tiny batch B=2 << D=24 with wildly shifting mean & scale!
            h = torch.randn(2, dh) * (0.5 + 0.1 * step) + torch.randn(dh) * 3.0
            z = torch.randn(2, dz) * 0.8 + torch.randn(dz) * 2.0
            out = sm(h, z, update_state=True)
            joint = torch.cat(
                [
                    torch.cat([out["cov_h"], out["cov_hz"]], dim=1),
                    torch.cat([out["cov_hz"].T, out["cov_z"]], dim=1),
                ],
                dim=0,
            )
            joint = 0.5 * (joint + joint.T)
            min_eig = torch.linalg.eigvalsh(joint).min().item()
            self.assertGreater(min_eig, -1e-4, f"Step {step} joint cov non-PSD: {min_eig}")

    def test_demand_unique_minimum_and_no_zero_saddle(self) -> None:
        dem = StreamSpectralDemand(delta=1e-2)
        d = 16
        # Exact minimum at mu=0, cov=I
        out_opt = dem(torch.zeros(d), torch.eye(d))
        self.assertLess(out_opt["loss"].item(), 1e-6)

        # Collapse reference matches exact zero input
        out_zero = dem(torch.zeros(d), torch.zeros(d, d))
        self.assertAlmostEqual(out_zero["loss"].item(), dem.collapse_reference(), places=5)

        # Near-zero Z ~ 1e-3: SIGReg gradient vanishes as O(z^3), while StreamSpectralDemand stays O(1)!
        torch.manual_seed(0)
        z_tiny = (torch.randn(32, d) * 1e-3).requires_grad_(True)
        mu = z_tiny.mean(0)
        zc = z_tiny - mu
        cov = (zc.T @ zc) / 32.0
        loss_sd = dem(mu, cov)["loss"]
        g_sd = torch.autograd.grad(loss_sd, z_tiny)[0].norm().item()

        z_tiny2 = z_tiny.detach().clone().requires_grad_(True)
        sig = SIGRegBaseline(num_proj=128)
        loss_sig = sig(z_tiny2)
        g_sig = torch.autograd.grad(loss_sig, z_tiny2)[0].norm().item()

        self.assertGreater(g_sd, 1e-2, "StreamSpectralDemand must have strong escape gradient near Z=0")
        self.assertGreater(g_sd, g_sig * 10.0, "StreamSpectralDemand should vastly beat SIGReg escape near Z=0")

    def test_gauge_locked_projector_zero_train_eval_gap(self) -> None:
        torch.manual_seed(5)
        proj = GaugeLockedProjector(32, 128, 32)
        x = torch.randn(16, 32)
        proj.train()
        y_train = proj(x)
        proj.eval()
        y_eval = proj(x)
        self.assertTrue(torch.allclose(y_train, y_eval, atol=0.0))

    def test_no_dropout_context_restores_state(self) -> None:
        net = nn.Sequential(nn.Linear(16, 16), nn.Dropout(0.5), nn.BatchNorm1d(16))
        net.train()
        x = torch.randn(8, 16)
        with no_dropout(net):
            self.assertFalse(net[1].training)
            self.assertTrue(net[2].training)
            y1 = net(x)
            y2 = net(x)
            self.assertTrue(torch.allclose(y1, y2))
        self.assertTrue(net[1].training)

    def test_streamsadl_cpu_and_mps_tiny_batch_and_zero_edge_case(self) -> None:
        devices = ["cpu"]
        if torch.backends.mps.is_available():
            devices.append("mps")
        for dev in devices:
            reg = StreamSADL(dim_h=32, dim_z=32, target_window=64).to(dev)
            # Edge case 1: B=2 tiny batch
            h = torch.randn(2, 32, device=dev, requires_grad=True)
            z = torch.randn(2, 32, device=dev, requires_grad=True)
            out = reg(h, z)
            out["loss"].backward()
            self.assertTrue(torch.isfinite(out["loss"]))
            self.assertTrue(torch.isfinite(h.grad).all())
            self.assertTrue(torch.isfinite(z.grad).all())

            # Edge case 2: Exact zero input after reset (no NaN!)
            reg.reset_stats()
            h0 = torch.zeros(4, 32, device=dev, requires_grad=True)
            z0 = torch.zeros(4, 32, device=dev, requires_grad=True)
            out0 = reg(h0, z0)
            out0["loss"].backward()
            self.assertTrue(torch.isfinite(out0["loss"]))
            self.assertTrue(torch.isfinite(h0.grad).all())
            self.assertTrue(torch.isfinite(z0.grad).all())

    def test_lora_injection_and_xray_alerts(self) -> None:
        model = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
        x = torch.randn(8, 32)
        y_before = model(x).detach()
        inject_lora(model, rank=4, alpha=8.0)
        y_after = model(x).detach()
        # LoRA B is zero-initialized -> exact identity at step 0!
        self.assertTrue(torch.allclose(y_before, y_after, atol=1e-6))
        trainable = adapter_parameters(model)
        self.assertEqual(len(trainable), 6)
        for name, p in model.named_parameters():
            if "base." in name:
                self.assertFalse(p.requires_grad)

        # X-Ray alerts
        profiler = JEPAXRayProfiler()
        h_dead = torch.zeros(32, 16)
        h_dead[:, 0] = torch.randn(32)
        z_ok = torch.randn(32, 16)
        snap = profiler.record(
            1, h_dead, z_ok, supply_k=0.1, demand_q=0.85, bn_drift_sd=2.4, eval_supply_k=0.01
        )
        alert_str = " ".join(snap.alerts or [])
        self.assertIn("BN_MEAN_DRIFT", alert_str)
        self.assertIn("ENCODER_DEAD_DIMS", alert_str)
        self.assertIn("SUPPLY_STARVATION", alert_str)

    def test_chan_merge_extreme_mean_offset_zero_cancellation(self) -> None:
        """Stress test float32 Chan-merge when ||mu|| = 1e4 >> std = 1e-2 (where M2-mu*mu^T fails)."""
        torch.manual_seed(99)
        reg = StreamSADL(dim_h=64, dim_z=64, target_window=128)
        for step in range(25):
            # Massive shared mean + tiny variance -> classic catastrophic cancellation trigger
            h = (torch.randn(8, 64) * 1e-2 + 1e4 + step * 50.0).requires_grad_(True)
            z = (torch.randn(8, 64) * 1e-2 - 5e3 - step * 20.0).requires_grad_(True)
            out = reg(h, z)
            out["loss"].backward()
            self.assertTrue(torch.isfinite(out["loss"]), f"Non-finite loss at step {step}")
            self.assertTrue(torch.isfinite(h.grad).all(), f"Non-finite h.grad at step {step}")
            self.assertTrue(torch.isfinite(z.grad).all(), f"Non-finite z.grad at step {step}")

    def test_mlx_vs_pytorch_streamsadl_parity(self) -> None:
        """Verify native Apple MLX StreamSADL matches PyTorch StreamSADL in value & gradient."""
        import numpy as np
        import mlx.core as mx
        from streamsadl.mlx_backend import StreamSADLMLX

        rng = np.random.RandomState(123)
        pt_reg = StreamSADL(dim_h=16, dim_z=12, target_window=64, grad_scale_mode="sqrt")
        mx_reg = StreamSADLMLX(dim_h=16, dim_z=12, target_window=64, grad_scale_mode="sqrt")

        for step in range(6):
            h_np = rng.randn(4, 16).astype(np.float32) * 0.7 + 0.5
            z_np = rng.randn(4, 12).astype(np.float32) * 0.8 - 0.3

            h_pt = torch.tensor(h_np, requires_grad=True)
            z_pt = torch.tensor(z_np, requires_grad=True)
            out_pt = pt_reg(h_pt, z_pt, update_state=True)
            out_pt["loss"].backward()

            h_mx = mx.array(h_np)
            z_mx = mx.array(z_np)

            def fn(hh, zz):
                loss, _ = mx_reg.loss_and_metrics(hh, zz, update_state=False)
                return loss

            val_mx, (gh_mx, gz_mx) = mx.value_and_grad(fn, argnums=(0, 1))(h_mx, z_mx)
            # Advance MLX state once to match PyTorch
            mx_reg.loss_and_metrics(h_mx, z_mx, update_state=True)
            mx.eval(val_mx, gh_mx, gz_mx)

            tol_val = 2e-4 if step == 0 else 1e-5
            self.assertLess(abs(val_mx.item() - out_pt["loss"].item()), tol_val)
            self.assertLess(np.max(np.abs(np.array(gh_mx) - h_pt.grad.numpy())), 2e-3)
            self.assertLess(np.max(np.abs(np.array(gz_mx) - z_pt.grad.numpy())), 2e-3)

    def test_temporal_mean_drift_illusion_immunity(self) -> None:
        """Verify collapsed constant outputs wobbling across steps NEVER fake streaming variance."""
        sm = StreamingJointMoments(dim_h=16, dim_z=16, target_window=64)
        for step in range(30):
            # Constant within every batch, but wildly jumping across steps!
            c_h = torch.randn(1, 16) * 5.0
            c_z = torch.randn(1, 16) * 5.0
            h = c_h.expand(4, 16).clone()
            z = c_z.expand(4, 16).clone()
            out = sm(h, z, update_state=True)
            self.assertLess(out["cov_h"].abs().max().item(), 1e-10)
            self.assertLess(out["cov_z"].abs().max().item(), 1e-10)

    def test_eval_mode_zero_ema_pollution(self) -> None:
        """Verify .eval() bypasses stale training EMA buffers completely."""
        sm = StreamingJointMoments(dim_h=12, dim_z=12, target_window=128)
        sm.train()
        for _ in range(10):
            sm(torch.randn(4, 12) * 5.0 + 10.0, torch.randn(4, 12) * 5.0 - 10.0, update_state=True)
        sm.eval()
        h_ev = torch.randn(8, 12) * 0.1
        z_ev = torch.randn(8, 12) * 0.1
        out_ev = sm(h_ev, z_ev)
        # Pure eval batch mean should match h_ev.mean(0), NOT the 10.0 training buffer!
        self.assertLess((out_ev["mu_h"] - h_ev.mean(0)).abs().max().item(), 1e-5)

    def test_singleton_batch_n1_graceful_no_crash(self) -> None:
        """Verify N=1 tail batch (drop_last=False) returns finite zero loss without crashing."""
        reg = StreamSADL(dim_h=16, dim_z=16)
        h = torch.randn(1, 16, requires_grad=True)
        z = torch.randn(1, 16, requires_grad=True)
        out = reg(h, z)
        out["loss"].backward()
        self.assertEqual(out["loss"].item(), 0.0)
        self.assertTrue(bool(out.get("skipped_singleton", False)))

    def test_sylvester_float32_ill_conditioned_stability(self) -> None:
        """Verify scale-normalized Sylvester LogDet stays accurate under huge scale s_h=1e4 in float32."""
        torch.manual_seed(77)
        h_unit = torch.randn(48, 24)
        z_unit = torch.randn(48, 24)
        for scale in [1e-3, 1.0, 1e4]:
            h = (h_unit * scale).requires_grad_(True)
            hc = h - h.mean(0, keepdim=True)
            zc = z_unit - z_unit.mean(0, keepdim=True)
            cov_h = hc.T @ hc / 47.0
            cov_z = zc.T @ zc / 47.0
            cov_hz = hc.T @ zc / 47.0
            c = schur_canonical_capacity(cov_h, cov_z, cov_hz, ridge=1e-3, snr=9.0)
            c.backward()
            self.assertTrue(torch.isfinite(c))
            self.assertTrue(torch.isfinite(h.grad).all())
            if scale == 1.0:
                c_ref = c.item()
            elif scale == 1e4:
                self.assertLess(abs(c.item() - c_ref), 1e-4)

    def test_adaptive_delta_rank_aware_annealing(self) -> None:
        """Verify adaptive_delta starts at delta_max and anneals safely to delta_min."""
        dem_default = StreamSpectralDemand(delta=1e-3, adaptive_delta=True)
        # Default delta_max capped at 0.05 to prevent 333x weakening of zero-repulsion (Bench 6 finding)
        self.assertAlmostEqual(dem_default.effective_delta(192, effective_n=16.0), 0.05, places=6)
        dem = StreamSpectralDemand(delta=0.01, delta_max=0.25, adaptive_delta=True)
        self.assertAlmostEqual(dem.effective_delta(128, effective_n=4.0), 0.25, places=6)
        self.assertAlmostEqual(dem.effective_delta(128, effective_n=1280.0), 0.10, places=6)
        self.assertAlmostEqual(dem.effective_delta(128, effective_n=50000.0), 0.01, places=6)

    def test_xray_amplitude_collapse_guard_blocks_noise_floor_rankme(self) -> None:
        """Verify X-Ray detects std<1e-3 amplitude collapse even when noise-floor RankMe looks high."""
        torch.manual_seed(42)
        # Constant vector + 1e-5 isotropic noise -> raw RankMe looks high, but amplitude is dead!
        z_collapsed = torch.ones(64, 32) * 3.0 + torch.randn(64, 32) * 1e-5
        gated = compute_effective_rank_gated(z_collapsed)
        self.assertGreater(gated["raw_rankme"], 15.0)
        self.assertFalse(gated["amplitude_valid"])
        self.assertEqual(gated["gated_rankme"], 0.0)
        self.assertEqual(gated["dead_pct"], 100.0)

        profiler = JEPAXRayProfiler()
        snap = profiler.record(10, z_collapsed, z_collapsed, supply_k=0.5, demand_q=0.5)
        self.assertFalse(snap.amplitude_valid)
        self.assertIn("AMPLITUDE_COLLAPSE", " ".join(snap.alerts or []))

    def test_block_diagonal_matches_full_streamsadl_when_g1(self) -> None:
        """Verify BlockDiagonalStreamSADL(num_groups=1) matches dense StreamSADL accurately."""
        torch.manual_seed(2026)
        dense = StreamSADL(dim_h=32, dim_z=32, target_window=128, grad_scale_mode="exact")
        block = BlockDiagonalStreamSADL(
            dim_h=32, dim_z=32, num_groups=1, perm_period=0, target_window=128, grad_scale_mode="exact"
        )
        for _ in range(5):
            h1 = torch.randn(8, 32, requires_grad=True)
            z1 = torch.randn(8, 32, requires_grad=True)
            h2 = h1.detach().clone().requires_grad_(True)
            z2 = z1.detach().clone().requires_grad_(True)
            o1 = dense(h1, z1)
            o2 = block(h2, z2)
            o1["loss"].backward()
            o2["loss"].backward()
            self.assertLess(abs(o1["loss"].item() - o2["loss"].item()), 1e-4)
            self.assertLess((h1.grad - h2.grad).abs().max().item(), 1e-3)
            self.assertLess((z1.grad - z2.grad).abs().max().item(), 1e-3)

    def test_block_diagonal_d2048_rotation_and_temporal_drift_immunity(self) -> None:
        """Verify BlockDiagonalStreamSADL scales to D=2048, rotates cleanly, and stays drift-immune."""
        torch.manual_seed(7)
        reg = BlockDiagonalStreamSADL(dim_h=2048, dim_z=2048, num_groups=16, perm_period=2)
        for st in range(5):
            h = torch.randn(8, 2048, requires_grad=True)
            z = torch.randn(8, 2048, requires_grad=True)
            out = reg(h, z)
            out["loss"].backward()
            self.assertTrue(torch.isfinite(out["loss"]))
            self.assertTrue(torch.isfinite(h.grad).all())
            reg.step_permutation()

        # Verify zero Temporal Mean-Drift Illusion on collapsed wobbling constants!
        reg_drift = BlockDiagonalStreamSADL(dim_h=256, dim_z=256, num_groups=4, perm_period=0)
        for _ in range(12):
            c = torch.randn(1, 256) * 5.0
            out = reg_drift(c.expand(4, 256).clone(), c.expand(4, 256).clone())
            self.assertLess(reg_drift.moments.cov_h_buf.abs().max().item(), 1e-10)
            self.assertLess(reg_drift.moments.cov_z_buf.abs().max().item(), 1e-10)

    def test_branchless_spd_logdet_accuracy_and_compile_fullgraph(self) -> None:
        """Verify safe_spd_logdet_branchless matches slogdet and passes torch.compile(fullgraph=True)."""
        torch.manual_seed(13)
        a = torch.randn(4, 32, 32)
        spd = a @ a.mT + 0.5 * torch.eye(32)
        _, ref = torch.linalg.slogdet(spd)
        val = safe_spd_logdet_branchless(spd)
        self.assertLess((val - ref).abs().max().item(), 1e-4)

        # Near-singular PSD matrix must NOT produce NaN gradients!
        sing = torch.zeros(2, 16, 16, requires_grad=True)
        out_sing = safe_spd_logdet_branchless(sing).sum()
        out_sing.backward()
        self.assertTrue(torch.isfinite(out_sing))
        self.assertTrue(torch.isfinite(sing.grad).all())

        # Verify torch.compile(fullgraph=True) executes with 0 graph breaks!
        compiled_fn = torch.compile(safe_spd_logdet_branchless, fullgraph=True)
        val_c = compiled_fn(spd)
        self.assertLess((val_c - ref).abs().max().item(), 1e-4)

    def test_synced_channel_norm_projector_zero_train_eval_gap(self) -> None:
        """Verify SyncedChannelNormProjector has exact 0.0 train/eval output gap after a step."""
        torch.manual_seed(17)
        proj = SyncedChannelNormProjector(32, 128, 32, momentum=0.2, eps=1e-3)
        proj.train()
        # Run 3 training steps with shifting batch mean
        for step in range(3):
            x = torch.randn(16, 32) * 0.2 + float(step) * 3.0
            _ = proj(x)
        # On the final batch, check that eval output matches train output when buffers are frozen
        x_test = torch.randn(16, 32) * 0.2 + 9.0
        proj.eval()
        y_eval = proj(x_test)
        # Next train step updates running_mean/var, then applies that exact buffer:
        proj.train()
        y_train = proj(x_test)
        proj.eval()
        y_eval_after = proj(x_test)
        # Immediately after the train step (checkpoint save moment), eval matches train bit-for-bit!
        self.assertTrue(torch.allclose(y_train, y_eval_after, atol=0.0))
        self.assertTrue(torch.isfinite(y_eval).all())

    def test_mean_lock_modes_and_mlx_parity(self) -> None:
        """Verify energy_ratio, log_energy, and hybrid mean_lock_modes match between PyTorch and MLX."""
        import numpy as np
        import mlx.core as mx
        from streamsadl.mlx_backend import StreamSADLMLX

        rng = np.random.RandomState(55)
        h_np = rng.randn(8, 16).astype(np.float32) * 0.5 + 2.0
        z_np = rng.randn(8, 16).astype(np.float32) * 0.7 - 1.0
        for mode in ["energy_ratio", "log_energy", "hybrid"]:
            pt = StreamSADL(16, 16, mean_lock_weight=0.3, mean_lock_mode=mode)
            ml = StreamSADLMLX(16, 16, mean_lock_weight=0.3, mean_lock_mode=mode)
            h_pt = torch.tensor(h_np, requires_grad=True)
            z_pt = torch.tensor(z_np, requires_grad=True)
            l_pt = pt(h_pt, z_pt)["loss"]
            l_pt.backward()
            l_mx, _ = ml.loss_and_metrics(mx.array(h_np), mx.array(z_np))
            mx.eval(l_mx)
            self.assertLess(abs(l_pt.item() - l_mx.item()), 1e-4, f"Mismatch for mode={mode}")


if __name__ == "__main__":
    unittest.main()
