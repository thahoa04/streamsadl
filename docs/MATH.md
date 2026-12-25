# Mathematical Foundations of `StreamSADL`

This document states and proves the core mathematical primitives underlying `StreamSADL`:
1. **Sylvester Factorized Log-Determinant Identity** (eliminating Cholesky/triangular-solve backprop and enabling exact analytical MLX differentiation, with scale normalization for `float32` conditioning).
2. **Bessel-Unbiased Within-Batch Pooled EMA Covariance** (eliminating both `float32` catastrophic cancellation and *Temporal Mean-Drift Illusion*).
3. **Rank-Aware Saddle-Free Streaming Spectral Demand** (eliminating the $Z \approx 0$ `SIGReg` saddle point, early-step small-$\delta$ gradient shock, and `fp16/bf16` AMP `eps_std` instability).
4. **Gauge-Locked BatchNorm-Free Projection & Eval-Matched Clean Supply** (eliminating `INTACT#19` `running_mean` lag and `SADL#16` `.train()` dropout capacity illusions).

---

## 1. Sylvester Factorized LogDet Form of Canonical Capacity

In `SADL` (*arXiv:2611.21596*), the regularized canonical channel capacity of the aligned representation map $H \to Z$ (with $Z$ detached so supply gradients flow strictly into the encoder $H$) is defined via regularized covariances:
$$C_H = \Sigma_H + \rho s_H I_{D_H}, \qquad C_Z = \Sigma_Z + \rho s_Z I_{D_Z}, \qquad s_H = \operatorname{sg}\!\left(\frac{\operatorname{tr}(\Sigma_H)}{D_H}\right), \quad s_Z = \operatorname{sg}\!\left(\frac{\operatorname{tr}(\Sigma_Z)}{D_Z}\right)$$
Let $L_H L_H^\top = C_H$ and $L_Z L_Z^\top = C_Z$ be Cholesky factorizations, and $K = L_H^{-1} \Sigma_{HZ} L_Z^{-\top}$ be the canonical correlation matrix. Official `SADL` forms the whitened Gram matrix $G = K K^\top$ (if $D_H \le D_Z$) or $G = K^\top K$ (if $D_H > D_Z$) and evaluates:
$$C_{\text{can}}(H \to Z) = \frac{\log\det(I_r + \text{snr}\cdot G)}{r \log(1 + \text{snr})}, \qquad r = \min(D_H, D_Z)$$

### Theorem 1 (Scale-Normalized Sylvester Factorized LogDet Identity)
For all dimensions $(D_H, D_Z) \in \mathbb{N}^2$, any $\text{snr} > 0$, and any symmetric positive-definite $(C_H, C_Z)$, define the scale-normalized matrices $\hat{C}_H = C_H / s_H$ (so $\operatorname{tr}(\hat{C}_H)/D_H \approx 1 + \rho$), $U = L_Z^{-1} \Sigma_{HZ}^\top$ (via triangular solve on detached $L_Z$), and $\hat{Q}_H = (U^\top U) / s_H \succeq 0$. Then:
$$\log\det(I_r + \text{snr}\cdot G) = \log\det(\hat{C}_H + \text{snr}\cdot \hat{Q}_H) - \log\det(\hat{C}_H).$$

**Proof.**
By Sylvester's determinant identity, $\det(I_{D_H} + \text{snr}\cdot K K^\top) = \det(I_{D_Z} + \text{snr}\cdot K^\top K) = \det(I_r + \text{snr}\cdot G)$. Using $L_H L_H^\top = C_H$ and $U^\top U = \Sigma_{HZ} L_Z^{-\top} L_Z^{-1} \Sigma_{HZ}^\top = \Sigma_{HZ} C_Z^{-1} \Sigma_{HZ}^\top$:
$$\det(I_{D_H} + \text{snr}\cdot K K^\top) = \det\!\Big(L_H^{-1}(C_H + \text{snr}\cdot U^\top U) L_H^{-\top}\Big) = \frac{\det(C_H + \text{snr}\cdot U^\top U)}{\det(C_H)} = \frac{\det(\hat{C}_H + \text{snr}\cdot \hat{Q}_H)}{\det(\hat{C}_H)}.$$
Taking logarithms completes the proof. $\blacksquare$

**Numerical & Engineering Properties:**
- Dividing by detached $s_H$ cancels the $O(D_H \log s_H)$ offset before subtracting two `slogdet` calls in `float32`, preventing large-scale cancellation when $s_H \gg 1$ or $s_H \ll 1$.
- Forming $\hat{Q}_H = (U^\top U)/s_H$ via `solve_triangular(L_Z, Sigma_HZ^T)` on detached $L_Z$ avoids squaring the condition number via `cholesky_inverse` and guarantees symmetric PSD by construction.
- On Apple MLX (where `Primitive::vjp` for `Cholesky` is unimplemented), the entire gradient flows through one custom primitive `spd_logdet(S)` with exact analytical VJP $\frac{\partial \log\det(S)}{\partial S} = S^{-1}$.
- Verified against official Cholesky+`solve_triangular` `SADL` across $(12,20), (20,12), (16,16)$ in `float64` (error $< 10^{-12}$) and scale stress-tested across $s_H \in \{10^{-3}, 1, 10^4\}$ in `float32` (error $< 10^{-4}$).

---

## 2. Finite-Batch Rank Ceiling & Bessel-Unbiased Within-Batch Pooled EMA

### The Finite-Batch Rank Ceiling ($N \ll D$)
For a mini-batch of $N < D$ samples, sample covariance $\hat{\Sigma}_H = \frac{1}{N} \tilde{H}^\top \tilde{H}$ has rank at most $r \le N - 1 < D$. Even for an ideal isotropic representation $H \sim \mathcal{N}(0, I_D)$, log-concavity bounds single-batch relative excitation capacity by:
$$C_{\text{exc}}(\hat{\Sigma}_H) \le \frac{(N-1) \log\!\big(1 + \text{snr}\cdot \frac{D}{N-1}\big)}{D \log(1 + \text{snr})}.$$
At $D = 128, N = 8, \text{snr} = 9$, this ceiling is **$0.121$ (`12.1%`)**, distorting capacity estimates whenever $N \ll D$.

### Three Empirical Evolutions of Streaming Covariance
1. **v1 (`M2 - mu mu^T`):** Suffers catastrophic cancellation in `float32` whenever $\|\mu\| \gg \sigma$, producing negative roundoff eigenvalues and `linalg.cholesky` crashes.
2. **v2 (Chan parallel merge with inter-step $\alpha(1-\alpha)\delta\delta^\top$):** Eliminates cancellation, but under severe domain shift suffers ***Temporal Mean-Drift Illusion***: the optimizer can collapse all in-batch samples to a single point $f_{\theta_t}(x) \equiv c_t$ and simply wobble $c_t$ across steps so $\delta\delta^\top$ fakes variance (measured empirically: `z_var_batch = 0.00000` while `z_var_stream = 0.77251`).
3. **v3 (`StreamingJointMoments` — Bessel-Unbiased Within-Batch Pooled EMA):** Drop the inter-step $\delta\delta^\top$ term and pool unbiased within-batch covariances $S_b = \frac{1}{N-1}\tilde{X}_b^\top \tilde{X}_b$:
$$\mu_H^{(t)} = (1 - \alpha_t)\,\mu_H^{(t-1)} + \alpha_t\,\mu_{H,b}, \qquad \Sigma_H^{(t)} = (1 - \alpha_t)\,\Sigma_H^{(t-1)} + \alpha_t\,\frac{1}{N - 1}\tilde{H}_b^\top \tilde{H}_b$$
$$\Sigma_Z^{(t)} = (1 - \alpha_t)\,\Sigma_Z^{(t-1)} + \alpha_t\,\frac{1}{N - 1}\tilde{Z}_b^\top \tilde{Z}_b, \qquad \Sigma_{HZ}^{(t)} = (1 - \alpha_t)\,\Sigma_{HZ}^{(t-1)} + \alpha_t\,\frac{1}{N - 1}\tilde{H}_b^\top \tilde{Z}_b.$$

### Theorem 2 (Drift-Immunity, Within-Batch IID Unbiasedness & Unconditional Joint-PSD)
For every mini-batch size $N \ge 2$ and step $t \ge 1$:
1. **Temporal Mean-Drift Immunity:** If $f_{\theta_t}(x) \equiv c_t$ within each batch, then $\tilde{X}_b \equiv 0 \implies \Sigma^{(t)} \equiv 0$ regardless of how violently $c_t$ moves across steps.
2. **Within-Batch IID Unbiasedness:** Under **within-batch IID sampling**, $\mathbb{E}[S_b] = \Sigma_{\text{true}}$ exactly for all $N \ge 2$; hence any convex EMA $\sum_k w_k S_k$ has expectation $\Sigma_{\text{true}}$. *(Important boundary via Law of Total Covariance: under non-IID class-clustered or sequentially correlated batches, $\mathbb{E}[S_b] = \mathbb{E}[\operatorname{Cov}(X \mid \text{batch})]$, omitting between-batch variance — see [LIMITATIONS.md](./LIMITATIONS.md)).*
3. **Zero Cancellation & Unconditional Joint-PSD:** Every stacked within-batch outer product $\frac{1}{N-1}\tilde{U}_b^\top \tilde{U}_b \succeq 0$ involves zero subtraction; convex combinations stay Joint-PSD unconditionally, guaranteeing $C_{\text{can}} \in [0, 1]$.

### Local Linear Score Scaling (Straight-Through Gradient Scaling)
Because the live batch enters $\Sigma^{(t)}$ with weight $\alpha_t$, raw backprop attenuates the live gradient by $\alpha_t$. Straight-through scaling $\tilde{X} = \operatorname{sg}(X) + s(\alpha_t)\cdot(X - \operatorname{sg}(X))$ keeps forward values exact while scaling local linear score updates by $s(\alpha_t)$ (`"exact"`: $1/\alpha_t$, `"sqrt"`: $1/\sqrt{\alpha_t}$). *(Note: because $\log\det(\Sigma)$ is nonlinear and $\Sigma^{(t)}$ correlates with $S_b$, `"exact"` is a unit-weight local linear score approximation rather than a strictly unbiased estimator of $\nabla_\theta L(\Sigma_{\text{true}})$; at ultra-small $N = 2..4$, `"sqrt"` reduces Wishart gradient variance.)*

---

## 3. Rank-Aware Saddle-Free Spectral Demand (`StreamSpectralDemand`)

For streaming moments $(\tilde{\mu}_Z, \tilde{\Sigma}_Z)$ and shrinkage floor $\delta > 0$, define $S = (\tilde{\Sigma}_Z + \delta I_D) / (1 + \delta) \succ 0$:
$$\mathcal{D}_\delta(\tilde{\mu}_Z, \tilde{\Sigma}_Z) = \frac{1}{2D}\Big(\operatorname{tr}(S) - D - \log\det(S)\Big) + \frac{1}{2D}\|\tilde{\mu}_Z\|_2^2 + \frac{1}{D}\sum_{j=1}^{D}\Big(\sqrt{\tilde{\Sigma}_{Z,jj} + 10^{-4}} - 1\Big)^2.$$
- **Unique global minimum $= 0$** iff $\tilde{\mu}_Z = 0, \tilde{\Sigma}_Z = I_D$.
- **Exact closed-form collapse reference** $\mathcal{D}_\delta(0) = \frac{1}{2}\big(\log\frac{1+\delta}{\delta} - \frac{1}{1+\delta}\big) + (1 - 10^{-2})^2 > 0$.
- **AMP-Safe Zero-Saddle Escape:** Raising $\varepsilon_{\text{std}} = 10^{-4}$ avoids `fp16/bf16` gradient overflow ($O(10^8)$ at $\varepsilon = 10^{-12}$) while still outperforming `SIGReg` near $Z \approx 0$ by $>18\times$ at $\|Z\| = 10^{-3}$.
- **Optional Rank-Aware Shrinkage Floor (`adaptive_delta=True`):** Setting $\delta(t) = \operatorname{clip}(D / N_{\text{eff}}(t),\, \delta_{\min},\, 0.25)$ prevents early-step $O(1/\sqrt{\delta})$ gradient shock when $N_{\text{eff}}(t) \ll D$ (such as un-warmed ViTs).

---

## 4. Gauge-Locked Projection & Eval-Matched Clean Supply

- **Eliminating `INTACT#19`:** Replacing `Linear -> BatchNorm1d` with bias-free `Linear -> RMSNormNoAffine` (`GaugeLockedProjector`) plus bounded upstream mean-lock penalty $\mathcal{L}_\mu = \frac{\|\tilde{\mu}_H\|^2 / D_H}{\operatorname{tr}(\tilde{\Sigma}_H)/D_H + \|\tilde{\mu}_H\|^2 / D_H + 10^{-4}} \in [0, 1]$ eliminates hidden pre-BN mean drift (`0.00 SD` unconditionally) without gradient explosion when $\operatorname{var}(H) \to 0$.
- **Eliminating `SADL#16`:** Evaluating the unmasked supply branch inside `no_dropout(model)` removes `.train()` Bernoulli covariance inflation (`gap = 0.000`), and `BoundedLayerNorm` bounds affine scales $\gamma \in [0.5, 2.0]$ so LayerNorm cannot shrink to dodge demand.


---

## 6. v0.2 Hardening: Log-Energy Mean Lock, `delta_max` Anti-Collapse Bound & Block-Diagonal DDP Scaling

### 6.1 Log-Energy Upstream Mean Lock (Curing Both Domain-Shift Explosion and Fixed-Camera DC Saturation)
Earlier energy-ratio mean locks suffer two opposite extremes:
- $\|\mu_h\|^2 / \bar{v}_h$ explodes ($200\times$) when $\bar{v}_h \to 0$ during abrupt domain shifts (Bench 3B).
- $m / (v + m + \epsilon)$ with $m = \frac{1}{D}\|\mu_h\|^2$ stays bounded in $[0, 1]$ but saturates with vanishing gradient $\partial/\partial m = \frac{v+\epsilon}{(v+m+\epsilon)^2} \approx 6 \times 10^{-4}$ on static-background fixed-camera video (`TwoRoom`, tabletop robotics) where $m \approx 1.0 \gg v \approx 5\times 10^{-4}$ at initialization.

**Solution (`v0.2.1` — Configurable `mean_lock_mode` + `SyncedChannelNormProjector`):**
- `mean_lock_mode="energy_ratio"` (default): $m / (v + m + 10^{-4})$ — preserves active variance-expansion ($\partial/\partial v < 0$) required for online continual domain shifts (Bench 3B, 100% exact 5-seed reproduction).
- `mean_lock_mode="log_energy"`: $\mathcal{L}_\mu(\mu_h) = \frac{1}{2}\log\!\left(1 + \frac{1}{D}\|\mu_h\|_2^2\right)$ — gradient magnitude $\frac{r}{1+r^2} \le \frac{1}{2}$ uniformly over all $r \in [0, \infty)$, breaking fixed-camera DC saturation (Bench 6 `tworoom.h5`) without exploding as $v \to 0$.
- `mean_lock_mode="hybrid"`: $0.5 \cdot \text{energy\_ratio} + 0.5 \cdot \log(1 + m)$.
- **`SyncedChannelNormProjector`:** Per-channel normalization using the **identical** `(running_mean, running_var)` buffers in both `.train()` and `.eval()` — achieving per-channel moving-object sensitivity with bit-exact `0.000 SD` train/eval gap.

### 6.2 Anti-Collapse Ceiling on `adaptive_delta`
Near $v \to 0$, the radial repulsion slope of `StreamSpectralDemand` scales as $\frac{1}{2}(1 - (v+\delta)^{-1})$. Allowing `adaptive_delta` to reach $\delta_{\max} = 0.25$ weakens zero-repulsion by $333\times$ relative to $\delta = 10^{-3}$, permitting unnormalized MSE prediction losses to crush $\operatorname{std}(Z) < 10^{-3}$. Capping default $\delta_{\max} = 0.05$ (below the analytical instability threshold $\delta_{\text{crit}} \approx 0.0698$) and gating `RankMe` via `compute_effective_rank_gated` prevents silent noise-floor illusions.

### 6.3 Foundation-Width Block-Diagonal Scaling & 2-Pass DDP Pooling (`streamsadl/scaling.py`)
Partitioning $D$ into $G$ blocks of width $b = D/G$ reduces covariance memory from $O(D^2)$ to $O(D^2/G)$ and Cholesky/LogDet compute from $O(D^3)$ to $O(D^3/G^2)$. Rotating partitions via deterministic periodic random permutations (`step_permutation()`, preserving 1D means and marginal variances while zeroing rotated off-diagonals) covers cross-block pairs with probability $1 - (1 - 1/G)^R > 99\%$ after $R = 72$ rotations ($G = 16$). Across DDP ranks within a step, exact 2-Pass Global-Mean-First scatter summation $S = \frac{1}{N-1}\sum_k (H_k - \operatorname{sg}(\mu_{\text{global}}))^\top(H_k - \operatorname{sg}(\mu_{\text{global}}))$ preserves Bessel unbiasedness, PSD structure, and Temporal Mean-Drift Immunity (no inter-step $\delta\delta^\top$ term).
