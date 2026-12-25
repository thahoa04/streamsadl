# StreamSADL — Gauge-Locked, Dropout-Invariant & Streaming-Covariance Supply-Demand Regularization for JEPA

**PyTorch + Native Apple Silicon MLX (`MIT` License)** · [Interactive JEPA X-Ray Demo](https://thahoa04.github.io/streamsadl/web/) · [Sample Audit Report](https://thahoa04.github.io/streamsadl/web/sample_audit_report.html)

`StreamSADL` addresses three coupled, documented failure modes in compact Joint-Embedding Predictive Architectures (JEPAs) such as [`zju3dv/INTACT-JEPA`](https://github.com/zju3dv/INTACT-JEPA) and [`zju3dv/SADL`](https://github.com/zju3dv/SADL):

1. **`INTACT#19` (Hidden Pre-BN Mean Drift):** Standard `Linear -> BatchNorm1d` projectors allow moving encoder/pre-BN means to outpace `running_mean` by several SDs during rapid training, crashing saved-checkpoint evaluation while weights remain valid.
2. **`SADL#16` (Non-BN Dropout Capacity Illusion & Zero-Saddle):** Removing `BatchNorm1d` exposes `SIGReg`'s $Z \approx 0$ stationary point, LayerNorm affine shrinkage, and `.train()` Bernoulli dropout noise inflating measured supply $k_{\text{train}}$ while `.eval()` capacity $k_{\text{eval}}$ silently collapses.
3. **Small-Batch Rank Starvation ($N \ll D$) & Online Continual JEPA:** Single-batch `SADL` covariance has rank at most $N - 1 \ll D$ (capping measurable capacity at `12.1%` for $D=128, N=8$ even for an ideal isotropic representation), causing rank collapse and severe forgetting during tiny-batch ($B = 4$) online world-model adaptation.

---

## Core Technical Contributions

- **`GaugeLockedProjector` & `SyncedChannelNormProjector` (`0` `BatchNorm1d` train/eval shift):** Replaces `BatchNorm1d` either with bias-free `Linear -> RMSNormNoAffine -> GELU -> Linear` (paired with configurable upstream mean-lock: `mean_lock_mode="energy_ratio"` default for online continual domain shifts, `"log_energy"` for fixed-camera static-background scenes, or `"hybrid"`) or with `SyncedChannelNormProjector` (per-channel equalization using identical `(running_mean, running_var)` in both `.train()` and `.eval()`) — guaranteeing **`0.000 SD`** train/eval mismatch unconditionally.
- **`StreamingJointMoments` (v3 — Bessel-Unbiased Within-Batch Pooled EMA):** Pools unbiased within-batch sample covariances $S_b = \frac{1}{N-1}\tilde{X}_b^\top \tilde{X}_b$ across batches. Eliminates both `float32` catastrophic cancellation (`M2 - mu·mu^T`) **and** the ***Temporal Mean-Drift Illusion*** we discovered in Chan's inter-step merge (`z_var_batch = 0.00000` while `z_var_stream = 0.77251`). Unconditionally Joint-PSD for all $N \ge 2$.
- **Scale-Normalized Sylvester Factorized LogDet (`sylvester_canonical_capacity`):** Matches official Cholesky+`solve_triangular` `SADL` to $< 10^{-12}$ (`float64`) and $< 10^{-4}$ across scale $10^{-3}..10^4$ (`float32`), unlocking an exact analytical $S^{-1}$ VJP in **native Apple MLX**.
- **`BlockDiagonalStreamSADL` + `torch.compile(fullgraph=True)` + 2-Pass DDP (`v0.2`):** Scales to foundation-model widths **`D = 2048..4096`** (`O(D^3/G^2)` compute, `16×–32×` less RAM) with periodic random permutation, branchless GPU `cholesky_ex` LogDet (zero graph breaks), and exact 2-Pass Global-Mean-First DDP synchronization.
- **Amplitude-Gated `JEPAXRayProfiler` & `no_dropout` + `BoundedLayerNorm`:** Closes the `.train()/.eval()` dropout illusion gap to `0.000`, blocks scale-invariant `RankMe` noise-floor traps with `AMPLITUDE_COLLAPSE` gating, and ships an interactive local telemetry lab ([`web/index.html`](./web/index.html)).

Full derivations & proofs: [`docs/MATH.md`](./docs/MATH.md) · Honest limits & failure modes: [`docs/LIMITATIONS.md`](./docs/LIMITATIONS.md) · Raw per-seed logs: [`results/`](./results/)

---

## Verified 5-Seed Experimental Results (Apple M4 · 24 GB Unified Memory)

All figures and numbers below are generated directly from reproducible scripts in [`benchmarks/`](./benchmarks/) and stored as raw per-seed JSON logs in [`results/`](./results/).

### Bench 1 — Reproducing & Resolving `INTACT#19` (`TwoRoom ViT`, 5 Seeds)

| Method | Pre-BN Drift (SD ↓) | Raw Saved Eval SR ↑ | Recalibrated Oracle SR | `RankMe_H` (max 128) ↑ |
|---|---:|---:|---:|---:|
| `bn_no_sadl` *(no warmup run: peak `3.35 SD`, `-23.3 pp` crash)* | `0.618 ± 0.135` | `98.13 ± 2.78%` | `99.73%` | `15.56` |
| `bn_vanilla_sadl` *(already suppresses drift well in IID large-batch)* | `0.089 ± 0.012` | `99.87 ± 0.27%` | `99.73%` | `46.23` |
| **`gauge_locked_streamsadl` (0 BatchNorm)** | **`0.000 ± 0.000`** | **`99.73 ± 0.33%`** | **`99.73%`** | **`57.27`** (+24%) |

![Bench 1 Figure](./results/figures/fig1_bench1_bn_drift.png)

### Bench 2 — Reproducing & Resolving `SADL#16` (`Post-LN` Non-BN JEPA, 5 Seeds)

| Dataset | Method | Probe Acc ↑ | Train $k_{\text{tr}}$ | **True Eval $k_{\text{ev}}$** ↑ | **Dropout Illusion Gap** ↓ | **Eval `RankMe_Z` (/64)** ↑ | Collapses |
|---|---|---:|---:|---:|---:|---:|---:|
| `SparseHighD_128` (`84.6%` zeros) | `visreg_sadl_dropout` | `95.44 ± 0.12%` | `0.946` | `0.429` | **`+0.517`** | `39.9` | `0/5` |
| `SparseHighD_128` (`84.6%` zeros) | `streamsadl_clean_smallinit` | `95.96 ± 0.36%` | `0.934` | `0.934` | **`0.000`** | `62.4` | `0/5` |
| `SparseHighD_128` (`84.6%` zeros) | **`streamsadl_clean` (`BoundedLN`)** | **`96.67 ± 0.37%`** | **`0.924`** | **`0.924`** | **`0.000`** | **`62.6`** | **`0/5`** |
| `Digits_64` (`48.9%` zeros) | `visreg_sadl_dropout` | `95.96 ± 0.79%` | `0.956` | `0.409` | **`+0.547`** | `35.2` | `0/5` |
| `Digits_64` (`48.9%` zeros) | **`streamsadl_clean` (`BoundedLN`)** | **`96.27 ± 0.78%`** | **`0.602`** | **`0.602`** | **`0.000`** | **`59.3`** | **`0/5`** |

![Bench 2 Figure](./results/figures/fig2_bench2_dropout_illusion.png)

### Bench 3 — Small-Batch Scaling (`D = 128`, 5 Seeds) & Online Continual JEPA (`B = 4`, Visual + Physics Shift)

**Part 3A (Small-Batch Scaling):** `StreamSADL` beats single-batch `VanillaSADL` at **every batch size $B \in \{4, 8, 16, 32, 64, 128\}$** on both `RankMe_H` (`+31%` to `+95%`) and state recovery $R^2$, reducing capacity estimation error by up to **`14.3×`** (at $B = 64$: `0.006` vs `0.086`).
- At $B = 8$: `VanillaSADL` `R² = 0.9459, RankMe = 35.0` vs **`StreamSADL (exact)` `R² = 0.9721, RankMe = 63.2`** (`+81%`).
- At $B = 16$: `VanillaSADL` `R² = 0.9448, RankMe = 36.6` vs **`StreamSADL (exact)` `R² = 0.9749, RankMe = 71.2`** (`+95%`).

**Part 3B (Online Continual JEPA at $B = 4$, Zero Reward Labels, Simultaneous Inverted-Lighting + 35° Steering + Wind Shift):**

| Method | Env A Retain ↑ | Forgetting ↓ | Env B Adapt ↑ | Harmonic Mean ↑ | Env B `RankMe_H` |
|---|---:|---:|---:|---:|---:|
| `frozen_jepa` | `73.8 ± 4.3%` | `+0.0 pp` | `5.0 ± 2.9%` | `9.2%` | `32.6` |
| `jepa_ttt_pred_only` *(frozen encoder)* | `12.8 ± 3.4%` | `+61.0 pp` | `4.0 ± 1.4%` | `5.9%` | `32.6` |
| `naive_online_ft` | `0.0 ± 0.0%` | `+73.8 pp` | `3.8 ± 1.3%` | `0.0%` | `25.8` |
| `online_vanilla_sadl` *(no anchor)* | `4.6 ± 8.7%` | `+69.2 pp` | `17.6 ± 25.8%` | `7.0%` | `3.1` *(collapsed)* |
| `online_vanilla_sadl_anchor` *(Full FT + Anchor)* | `65.2 ± 4.3%` | `+8.6 pp` | **`66.6 ± 1.4%`** | **`65.8%`** | `11.3` |
| `streamsadl_ft_anchor` *(Full FT + Adaptive `StreamSADL`)* | `54.8 ± 2.4%` | `+19.0 pp` | `32.4 ± 29.5%` | `32.5%` | **`15.8`** |
| **`streamsadl_lora_anchor` (`LoRA+LN` + `StreamSADL`)** | **`71.8 ± 2.3%`** | **`+2.0 pp`** | `56.0 ± 25.5%` | `57.9%` | `10.7` |

> **Honest Trade-Off Note:** Freezing base weights via `LoRA+LN` + `StreamSADL` cuts forgetting **4.3×** (`+2.0 pp` vs `+8.6 pp` for Full FT) and preserves highest base retention (`71.8%`), whereas under 100%-inverted pixel shift at $B=4$, instantaneous `VISReg` (`online_vanilla_sadl_anchor`) escaped the initial `var ~ 1e-5` cliff faster on `1/5` stubborn seeds than `adaptive_delta=0.25` smoothed `StreamSADL` (`66.6%` vs `56.0%`). See [`docs/LIMITATIONS.md`](./docs/LIMITATIONS.md) for full analysis.

![Bench 3 Figure](./results/figures/fig3_bench3_smallbatch_online.png)

### Bench 4 — Native Apple Silicon M4 Latency (PyTorch CPU vs PyTorch MPS vs MLX Analytical $S^{-1}$ VJP)

| Scale | Batch | PyTorch CPU (AMX) | PyTorch MPS | **Apple MLX** | MLX vs MPS | MLX vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| Compact (`0.3M`) | `B = 16` | `1.82 ms` | `8.29 ms` | **`2.61 ms`** | **`3.17×`** | `0.70×` |
| **Medium (`4.2M`)** | `B = 16` | `5.47 ms` | `9.40 ms` | **`4.01 ms`** | **`2.35×`** | **`1.36×`** |
| **Medium (`4.2M`)** | `B = 128` | `7.51 ms` | `9.06 ms` | **`4.64 ms`** | **`1.95×`** | **`1.62×`** |

![Bench 4 Figure](./results/figures/fig4_bench4_apple_mlx_speed.png)

### Bench 5, Bench 6 v2 (NVIDIA Tesla T4 `CUDA 13.0`) & Bench 7 (`D = 512..4096` Scaling)

Verified directly on Google Colab NVIDIA Tesla T4 (`14/14` non-MLX unit tests PASS on CUDA; total Colab cost across all CUDA runs = `0.15 CU`, GPU terminated at `0.00 CU/hr`):

- **Bench 5 — AMP Numerical Stability (`D = 256, B = 16`, tiny `std = 1e-3` init, `120` steps — [`results/bench5_cuda_amp_highd.json`](./results/bench5_cuda_amp_highd.json)):**
  - `fp32`: `0` NaN/Inf, `supply_k = 0.447`, `RankMe_H = 116.6`, **`deadZ = 0.0%`** (`3.52s`)
  - `bf16`: `0` NaN/Inf, `supply_k = 0.436`, `RankMe_H = 116.9`, **`deadZ = 0.0%`** (`1.62s`, `2.17×` faster)
  - `fp16` (`GradScaler`): `0` NaN/Inf, `supply_k = 0.433`, `RankMe_H = 113.9`, **`deadZ = 0.0%`** (`1.71s`, `2.06×` faster)
- **Bench 5 — High-D Small-Batch Quality (`D = 256, B = 16 << D`, 3 seeds on CUDA):** `StreamSADL (exact)` beats `VanillaSADL` by **`+37.3%` `RankMe_H`** (`102.4 ± 1.0` vs `74.6 ± 0.5`) and state recovery $R^2$ (`0.9610 ± 0.0008` vs `0.9524 ± 0.0007`). On `4.2M` E2E JEPA, Apple M4 MLX (`4.01–4.64 ms`) is **`2.4×–3.6×` faster** than Tesla T4 (`10.97–14.55 ms`).
- **Bench 6 v2 — Real Official `DavidSunok/SADL/datasets/tworoom.h5` (`12.78 GB`, `920,809` frames) + `Pre-LN ViT-tiny (192-2048-192)` (`T = 4` windows, fixed `delta = 1e-3` + Log-Energy Mean Lock — [`results/bench6_official_tworoom_cuda.json`](./results/bench6_official_tworoom_cuda.json)):**

| Regime (`tworoom.h5`, Pre-LN `192-2048-192`) | Method | `dead H/Z` | Pre-BN Drift ↓ | Raw → Recal `actMSE` ↓ | **Gated `RankMe_H`** ↑ | **Gated `RankMe_Z`** ↑ | Speed |
|---|---|---:|---:|---:|---:|---:|---:|
| Small `N = 16` (`B=4×4`, 420 st) | `bn_no_sadl` | `1.6 / 0.0%` | **`12.43 SD`** | `0.951 → 0.348` *(2.73× crash)* | `15.3` | `10.0` | `32.7 ms` |
| Small `N = 16` (`B=4×4`, 420 st) | `bn_vanilla_sadl` | `0.0 / 0.0%` | `0.12 SD` | **`0.804`** `→ 0.806` | `27.9` | `45.7` | `43.6 ms` |
| Small `N = 16` (`B=4×4`, 420 st) | **`gauge_locked_streamsadl` (0 BN)** | **`0.0 / 0.0%`** | **`0.00 SD`** | `0.922 → 0.922` *(0 gap)* | **`50.4`** (**`+80.6%`**) | **`64.9`** (**`+42.0%`**) | **`40.8 ms`** |
| Mid `N = 64` (`B=16×4`, 380 st) | `bn_no_sadl` | `0.0 / 0.0%` | **`14.68 SD`** | `0.941 → 0.133` *(7.06× crash!)* | `15.0` | `14.5` | `51.5 ms` |
| Mid `N = 64` (`B=16×4`, 380 st) | `bn_vanilla_sadl` | `0.0 / 0.0%` | `0.19 SD` | **`0.350`** `→ 0.337` | `61.6` | `55.6` | `61.2 ms` |
| Mid `N = 64` (`B=16×4`, 380 st) | **`gauge_locked_streamsadl` (0 BN)** | **`0.0 / 0.0%`** | **`0.00 SD`** | `0.563 → 0.563` *(0 gap)* | **`64.2`** (`+4.2%`) | **`90.6`** (**`+62.9%`**) | `65.1 ms` |

> **Honest Trade-Off & v1 Self-Audit Note:** On real `tworoom.h5`, `bn_no_sadl` reproduces `INTACT#19` dramatically (`14.68 SD` pre-BN lag crashing saved-checkpoint `actMSE` **`7.06×`** from `0.133` to `0.941`). All Bench 6 v2 arms pass amplitude gating (`dead = 0.0%`, `std_Z = 0.42–0.57`) — resolving our earlier v1 self-audit catch where `adaptive_delta = 0.25` + Post-LN ViT suffered amplitude collapse (`dead = 100%`) hidden by noise-floor `RankMe`. At 380–420 steps, `gauge_locked_streamsadl` (`mean_lock_weight = 0.5`) achieves `+80.6%` higher `RankMe_H` (`N = 16`), `+62.9%` higher `RankMe_Z` (`N = 64`), and `0.00 SD` BN gap, while `bn_vanilla_sadl` converges faster on early `actMSE` (`0.350` vs `0.563`). See [`docs/LIMITATIONS.md`](./docs/LIMITATIONS.md).

- **Bench 7 — Foundation-Width Scaling (`D = 512..4096`) via `BlockDiagonalStreamSADL` + `torch.compile(fullgraph=True)` ([`results/bench7_blockdiag_scaling.json`](./results/bench7_blockdiag_scaling.json)):**
  - `D = 512 (G = 4)`: `5.68 ms` vs `11.32 ms` dense (**`1.99×` faster, `4×` less RAM**).
  - `D = 1024 (G = 8)`: `10.69 ms` vs `72.80 ms` dense (**`6.81×` faster, `8×` less RAM**).
  - `D = 2048 (G = 16)` (V-JEPA / ViT-H width): **`13.31 ms`**, covariance buffer `48 MB → 3.0 MB` (**`16×` smaller**).
  - `D = 4096 (G = 32)` (giant foundation width): **`29.28 ms`**, covariance buffer `192 MB → 6.0 MB` (**`32×` smaller**).
  - Cross-block decorrelation check (`D = 512, B = 16 << 512`, 12 periodic rotations): recovers `gated_rankme_h` from **`31.9 → 151.7`** (`4.75×`, `0.0%` dead dims).

![Bench 6 Real TwoRoom CUDA & Bench 7 Scaling](./results/figures/fig5_cuda_tworoom_and_scaling.png)

---

## Quick Start & Reproduction

```bash
# 1. Run all 25 unit tests (PyTorch + Apple MLX + torch.compile fullgraph + D=2048 BlockDiag + jepa-xray CLI)
python3 -m unittest discover -s tests -v

# 2. Audit any PyTorch / HuggingFace / LeRobot checkpoint + CI Collapse Gate + standalone HTML report
python3 -m streamsadl.cli audit-ckpt path/to/checkpoint_or_dir \
  --activations acts.pt \
  --demo-actions demo.npy --eval-actions rollout.npy \
  --dof-names pan,lift,elbow,wrist_flex,wrist_roll,gripper \
  --html audit_report.html --ci-gate

# 3. Diff a healthy checkpoint against a collapsed/regressed checkpoint (ranks top root causes)
python3 -m streamsadl.cli diff path/to/healthy_ckpt path/to/collapsed_ckpt --ci-gate

# 4. Reproduce any benchmark
python3 benchmarks/bench1_bn_meandrift.py
python3 benchmarks/bench2_nonbn_sparse.py
python3 benchmarks/bench3_smallbatch_online.py
python3 benchmarks/bench4_mlx_speed.py
python3 benchmarks/bench7_blockdiag_scaling.py

# 3. Regenerate figures & interactive JEPA X-Ray dashboard bundle
python3 benchmarks/generate_figures.py && python3 web/build_bundle.py
open web/index.html
```

## Minimal Drop-In API

```python
from streamsadl import StreamSADL, GaugeLockedProjector, no_dropout, JEPAXRayProfiler

projector = GaugeLockedProjector(in_dim=192, hidden_dim=2048, out_dim=192)
reg = StreamSADL(dim_h=192, dim_z=192, delta=1e-3, mean_lock_mode='energy_ratio')
# For fixed-camera static-background scenes (Bench 6): mean_lock_mode='log_energy' or SyncedChannelNormProjector
# For foundation-model widths (D=1024..4096, torch.compile fullgraph + DDP):
# from streamsadl import BlockDiagonalStreamSADL
# reg = BlockDiagonalStreamSADL(dim_h=4096, dim_z=4096, num_groups=32, perm_period=64)
profiler = JEPAXRayProfiler()

with no_dropout(encoder):
    h = encoder(x_unmasked)
    z = projector(h)
out = reg(h, z)
loss = jepa_pred_loss + out["loss"]
```

## Documentation & Live Demos
- [`docs/MATH.md`](./docs/MATH.md) — Proofs, Sylvester LogDet derivation & numerical stability analysis
- [`docs/LIMITATIONS.md`](./docs/LIMITATIONS.md) — Honest failure modes, trade-offs & unverified boundaries
- [`web/index.html`](./web/index.html) — Standalone interactive `JEPA X-Ray` telemetry & rollout playback lab
- [`web/sample_audit_report.html`](./web/sample_audit_report.html) — Sample offline HTML report generated by `jepa-xray audit-ckpt --html`

---

*Transparency note: Code, mathematical checks, and benchmarks were developed with AI-assisted research workflows; every number and figure in this repository is generated directly from the included reproducible scripts and raw JSON logs in `results/`.*
