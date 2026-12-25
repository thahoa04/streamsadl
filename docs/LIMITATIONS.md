# Honest Limitations, Failure Modes & Open Boundaries

This document records transparently where `StreamSADL` **fails, degrades, trades off against baselines, or remains unverified**.

---

## 1. Theoretical & Statistical Boundaries

1. **Within-Batch IID Assumption (Law of Total Covariance):**
   - Dropping Chan's inter-step $\delta\delta^\top$ term cures *Temporal Mean-Drift Illusion*, guaranteeing $\mathbb{E}[S_b] = \Sigma_{\text{true}}$ **only when samples inside each mini-batch are IID**.
   - Under strongly correlated **non-IID sequential streams** (e.g., consecutive frames of a single slow video clip or single-class bursts), `StreamingJointMoments` estimates only within-batch conditional covariance $\mathbb{E}[\operatorname{Cov}(X \mid \text{batch})]$, omitting between-batch semantic variance $\operatorname{Cov}(\mathbb{E}[X \mid \text{batch}])$.
   - **Practical mitigation:** Pair `StreamSADL` with a tiny ring/reservoir shuffle buffer (e.g., 64–256 recent transitions) so each tiny mini-batch ($B = 4..8$) samples uncorrelated transitions before computing $S_b$.

2. **Extreme Tiny-Batch Limit ($B = 2$ Online Domain Shift):**
   - While `StreamingJointMoments` remains numerically finite and Joint-PSD even at $B = 2$, a rank-1 Wishart matrix $S_b = \frac{1}{2}(x_1 - x_2)(x_1 - x_2)^\top$ has diagonal coefficient of variation $\approx 141\%$!
   - Empirically in our Part 3B stress-test at **$B = 2$** under simultaneous 100%-color inversion + 35° steering shift + cross-wind, `StreamSADL` prevented total representation collapse (`RankMe = 8.7` vs `1.7` for `VanillaSADL`, `Env A = 71%` vs `56%`), **yet still failed to converge policy control on Env B (`1.0%`) within 1,100 micro-steps**. Practical online adaptation reliably requires $B \ge 4$ (or micro-batch gradient accumulation to $N \ge 8$).

3. **Straight-Through Gradient Scaling (`"exact"` vs `"sqrt"`):**
   - Because $\log\det(\Sigma)$ is nonlinear and $\Sigma^{(t)}$ correlates with the current batch $S_b$, `grad_scale_mode="exact"` ($1/\alpha_t$) is a **local linear score approximation**, NOT a strictly unbiased estimator of $\nabla_\theta L(\Sigma_{\text{true}})$.
   - Empirically: `"exact"` wins decisively on stationary small-batch pretraining (Bench 3A, $B = 4..32$), whereas `"sqrt"` is safer under noisy online domain shifts with LoRA adapters (Bench 3B).

4. **Anchor-Masking Collapse in Continual Learning:**
   - **Critical pitfall discovered in Bench 3B:** Mixing healthy base-domain Anchor samples (`Env A`, `var ≈ 1.0`) into the same batch passed to `StreamSADL` alongside a newly shifted domain (`Env B`, `var ≈ 1e-5`) masks `Env B`'s collapse and causes `2/5` seeds to fail (`mseB = 9.5–16.1`).
   - **Rule:** Always apply `StreamSADL` strictly to the incoming target-domain stream, keeping Anchor Replay as a separate distillation/retention loss.

---

## 2. Computational & Architectural Scaling Limits

1. **$O(D_H^3 + D_Z^3)$ Dense Complexity — Mitigated to `D = 4096` via `BlockDiagonalStreamSADL` (`v0.2`):**
   - Dense `StreamSADL` ($O(D^2)$ memory, $O(D^3)$ compute) is ideal for compact edge JEPAs (`D = 64..512`, `~4.0 ms` E2E on Apple M4 MLX).
   - For foundation-model widths (`D = 1024..4096`, e.g. V-JEPA 2 / I-JEPA), use **`BlockDiagonalStreamSADL`** (`streamsadl/scaling.py`), which drops compute to $O(D^3 / G^2)$ and memory to $O(D^2 / G)$ (`29.3 ms/step` and `6.0 MB` buffer at `D = 4096, G = 32`) while covering cross-block correlations via periodic random permutation (`step_permutation()`). Note that periodic rotation resets off-diagonal EMA terms upon rotation (preserving 1D means and marginal variances), so off-diagonal decorrelation is stochastic rather than instantaneous across all $D^2$ pairs.
   - When $D_H \gg D_Z$, official `SADL`'s whitened Gram matrix ($O(D_Z^3)$) remains cheaper than dense Sylvester Factorized LogDet ($O(D_H^3)$).

2. **`no_dropout` Clean Supply Pass Overhead:**
   - Closing the `SADL#16` dropout illusion gap via `no_dropout(model)` requires running the encoder on an unmasked clean branch without dropout. In architectures like `T-JEPA` that already run an unmasked regularizer view, marginal overhead is zero; in architectures that previously reused the noisy masked training pass, this adds up to `~1.5–2×` encoder compute during pretraining (zero overhead at inference!).

3. **Early-Step Sensitivity of Fixed `delta = 1e-3` vs `adaptive_delta = True` Trade-off:**
   - In Bench 1 (TwoRoom ViT with aggressive `lr = 3.5e-3` and **zero LR warmup**), fixed `delta = 1e-3` caused early-step gradient shock on `2/5` seeds (`raw_SR` dropped to `37%` on seed 2). Adding a standard **12-step linear LR warmup** restored `99.73 ± 0.33%` across all 5 seeds (`RankMe_H = 57.27`, `dead_h = 0.0%`).
   - **CRITICAL CAUTION on `adaptive_delta = True` (discovered in Bench 6):** Raising `eff_delta` up to `0.25` when $N_{\text{eff}} < D$ reduces `StreamSpectralDemand`'s zero-variance repulsion gradient $\frac{1}{2}(1 - (v + \delta)^{-1})$ at $v = 0$ from `-499.5` ($\delta = 10^{-3}$) down to `-1.5` ($\delta = 0.25$) — **`333×` weaker**! On a scratch 6-layer Post-LN ViT-tiny trained with unnormalized `MSE(z1_pred, z1.detach())` and weak `demand_weight = 0.15` (Bench 6), this allowed full amplitude collapse (`dead_h = 100%, dead_z = 100%`, `std < 1e-3`). Therefore, keep `adaptive_delta = False` (fixed `delta = 1e-3..1e-2` + LR warmup) when pairing with strong unnormalized prediction losses, or cap `adaptive_delta <= 0.02` with explicit `std_weight >= 1.0`.

4. **Multi-GPU DDP & Activation Checkpointing:**
   - Dense `StreamingJointMoments` remains local per-rank; multi-GPU DDP synchronization (`2-Pass Global-Mean-First` Bessel-unbiased `all_reduce`, preserving Temporal Mean-Drift Immunity) is provided in `DistributedBlockJointMoments` / `BlockDiagonalStreamSADL` (`streamsadl/scaling.py`, works at `num_groups = 1` for full dense DDP too!). Live multi-node NCCL scaling benchmarks remain future work.
   - Under `torch.utils.checkpoint`, callers must pass `update_state=False` inside the checkpointed forward pass to prevent double EMA updates on recomputation.

5. **Diagnostic Metric Pitfall (`RankMe` & `BN_drift_sd` Under Amplitude Collapse):**
   - `RankMe` is strictly scale-invariant: if representations collapse to `const + 1e-5 * noise` (`dead_dims_pct = 100%`), `RankMe` can still report `25–54` from the tiny noise floor. Likewise, `compute_bn_mean_drift_sd` divides by `actual_std.clamp_min(1e-6)`, which explodes to `10^4+ SD` whenever pre-BN variance collapses. Never interpret `RankMe` or `BN_drift_sd` without verifying `dead_dims_pct` and raw variance first!

---

## 3. Experimental Scope Verified & Still Open

- **Hardware verified:**
  - **Apple M4 (24 GB Unified Memory):** Benchmarks 1–4 (5 seeds, `PyTorch 2.14.1` CPU/MPS + native Apple `MLX`) & Bench 7 (`BlockDiagonalStreamSADL` scaling `D = 512..4096`, `torch.compile(fullgraph=True)`, `18/18` unit tests PASS).
  - **NVIDIA Tesla T4 (`CUDA 13.0`, `PyTorch 2.14.1+cu130` on Google Colab, total spend `0.15 CU`):**
    - **Bench 5 PASSED cleanly:** `14/14` non-MLX CUDA unit tests PASS, `0` NaN/Inf across `fp32` / `bf16` / `fp16` AMP from `std = 1e-3` (`eval_dead_z_pct = 0.0%`), `D = 256, B = 16` quality `+37.3%` `RankMe_H` + higher `R² = 0.9610` vs `0.9524`.
    - **Bench 6 v2 PASSED amplitude gating on real `DavidSunok/SADL/datasets/tworoom.h5` (`12.78 GB`, `Pre-LN ViT-tiny 192-2048-192`, `T = 4` windows, `380–420` steps):** All 3 methods passed `amplitude_valid = True` (`dead = 0.0%`, `std_Z = 0.42–0.57`). `bn_no_sadl` reproduced `INTACT#19` (`12.4–14.7 SD` BN drift crashing `actMSE` `2.73×–7.06×`). `gauge_locked_streamsadl` (with fixed `delta = 1e-3` + Log-Energy Mean Lock) achieved `0.00 SD` drift and `+80.6%` `gRankMe_H` (`50.4` vs `27.9` at `N = 16`) / `+62.9%` `gRankMe_Z` (`90.6` vs `55.6` at `N = 64`). **Honest caveats on Bench 6 v2:** (a) `bn_vanilla_sadl` achieved lower `actMSE` at 380–420 steps (`0.350` vs `0.563` at `N = 64`, `0.804` vs `0.922` at `N = 16`) because `mean_lock_weight = 0.5` prioritized strong isotropic rank expansion early; (b) `pos_r2` in the saved Bench 6 v2 JSON (`-5.6` to `-6.2`) was invalid due to a missing target intercept `y_mu` in `_ridge_r2` (now patched in code, NOT reported as a metric); (c) the earlier Bench 6 v1 run (Post-LN + `adaptive_delta = 0.25`) collapsed (`dead = 100%`) and catalyzed our `delta_max = 0.05` cap, Log-Energy Mean Lock, and `AMPLITUDE_COLLAPSE` X-Ray guard.
- **Still unverified:** Full converged `1,867`-step `224×224` training on `tworoom.h5` + 100-episode closed-loop `swm/TwoRoom-v1` Direct control evaluation on `A100`/`H100` (Colab `A100`/`L4` slots were unavailable), multi-task `PushT`/`Cube`/`Reacher` official HDF5 suites, live multi-GPU NCCL DDP scaling, and physical `\$249` Jetson edge-board latency measurements.
- **Where `VanillaSADL` already performs strongly:** In Bench 1 (IID large-batch `B = 128`), `bn_vanilla_sadl` already reduced `bn_no_sadl`'s `BN_drift` from `1.09 SD` (peak `3.35 SD`) down to `0.09 SD` with `99.7–99.9%` success. `GaugeLockedProjector + StreamSADL`'s distinct advantages are: (a) unconditional `0.00 SD` drift with zero BN buffers, (b) `+24%` higher `RankMe_H` (`57.3` vs `46.2`), (c) eliminating non-BN dropout illusion (`SADL#16`), and (d) unlocking small-batch (`B << D`) & online continual JEPA regimes where `VanillaSADL` collapses.
- **Baselines reserved for v0.2:** Direct head-to-head comparison against MoCo/VICReg-style FIFO feature queues and multi-step gradient accumulation at equal memory budget on large-scale vision benchmarks.
