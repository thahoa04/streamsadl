"""Core regularizers: StreamSpectralDemand, StreamSADL, and faithful VanillaSADL / VISReg / SIGReg baselines."""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from .streaming_stats import StreamingJointMoments


def _flatten_bt(tensor: torch.Tensor, time_first: bool = False) -> torch.Tensor:
    """Normalize rank-2 ``[N, D]`` or rank-3 ``[B, T, D]`` / ``[T, B, D]`` to ``[N, D]``."""
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim == 3:
        if time_first:
            tensor = tensor.transpose(0, 1)
        return tensor.reshape(-1, tensor.size(-1))
    raise ValueError(f"Expected rank-2 or rank-3 tensor, got shape {tuple(tensor.shape)}")


def _safe_spd_logdet(mat: torch.Tensor) -> torch.Tensor:
    """Compute logdet(mat) with positive-sign verification against silent float32 roundoff."""
    mat = 0.5 * (mat + mat.T)
    sign, logdet = torch.linalg.slogdet(mat)
    if bool((sign <= 0).detach()):
        # Adaptive minimal jitter fallback if near-singular float32 roundoff occurs
        d = mat.size(0)
        eye = torch.eye(d, device=mat.device, dtype=mat.dtype)
        scale = mat.diagonal().abs().mean().detach().clamp_min(1e-6)
        sign, logdet = torch.linalg.slogdet(mat + 1e-4 * scale * eye)
        if bool((sign <= 0).detach()):
            raise FloatingPointError("SPD logdet matrix is not positive definite")
    return logdet


def relative_excitation_capacity(
    cov: torch.Tensor,
    total_energy: torch.Tensor,
    *,
    snr: float = 9.0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite-SNR capacity relative to total uncentered feature energy ``E[X^2]``.

    ``A = Cov(X) / E[X^2]``. Falls whenever a shared mean consumes representation
    energy OR when centered covariance loses rank. Bounded in ``[0, 1]``.
    """
    d = cov.size(0)
    energy = total_energy.clamp_min(eps)
    rel_cov = cov / energy
    eye = torch.eye(d, device=cov.device, dtype=cov.dtype)
    mat = eye + snr * rel_cov + 1e-7 * eye
    logdet = _safe_spd_logdet(mat)
    max_ld = float(d) * math.log1p(snr)
    cap = (logdet / max_ld).clamp(0.0, 1.0)
    centered_frac = (cov.diagonal().mean() / energy).clamp(0.0, 1.0)
    return cap, centered_frac


def sylvester_canonical_capacity(
    cov_h: torch.Tensor,
    cov_z: torch.Tensor,
    cov_hz: torch.Tensor,
    *,
    ridge: float = 1e-3,
    snr: float = 9.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Sylvester Factorized LogDet form of SADL's canonical channel capacity.

    Mathematically identical (to machine precision) to Cholesky + solve_triangular +
    Gram slogdet in ``zju3dv/SADL`` for all ``(D_h, D_z)``:

        logdet(I_r + snr * G) = logdet(C_h_norm + snr * Q_h_norm) - logdet(C_h_norm)

    Numerical stability hardening:
      - Normalizes ``C_h`` and ``Q_h`` by detached ``scale_h`` prior to ``slogdet``,
        eliminating ``O(D_h log s_h)`` float32 cancellation.
      - Uses ``solve_triangular(L_z, cov_hz^T)`` on detached ``L_z`` to form
        ``Q_h = U^T U`` (avoids squaring condition number via ``cholesky_inverse`` and
        guarantees symmetric PSD by construction).
      - Detaches ``scale_h`` in the isotropic ridge term so the encoder cannot game
        the ridge denominator.
    """
    dh = cov_h.size(0)
    dz = cov_z.size(0)
    eye_h = torch.eye(dh, device=cov_h.device, dtype=cov_h.dtype)
    eye_z = torch.eye(dz, device=cov_z.device, dtype=cov_z.dtype)

    scale_h = cov_h.diagonal().mean().detach().clamp_min(eps)
    scale_z = cov_z.diagonal().mean().detach().clamp_min(eps)

    # Scale-normalized SPD matrices (tr(ch_norm)/dh ≈ 1 + ridge -> avoids O(D log s_h) loss!)
    ch_norm = 0.5 * (cov_h + cov_h.T) / scale_h + (ridge + 1e-7) * eye_h
    cz_reg = (0.5 * (cov_z + cov_z.T) + (ridge * scale_z + 1e-7) * eye_z).detach()

    # Triangular solve on detached L_z: U = L_z^{-1} cov_hz^T => Q = U^T U (guaranteed PSD!)
    lz = torch.linalg.cholesky(cz_reg)
    u = torch.linalg.solve_triangular(lz, cov_hz.T, upper=False)
    q_norm = (u.T @ u) / scale_h
    q_norm = 0.5 * (q_norm + q_norm.T)

    ld_num = _safe_spd_logdet(ch_norm + snr * q_norm)
    ld_den = _safe_spd_logdet(ch_norm)
    rank = min(dh, dz)
    max_ld = float(rank) * math.log1p(snr)
    return ((ld_num - ld_den) / max_ld).clamp(0.0, 1.0)


# Backward-compatible alias
schur_canonical_capacity = sylvester_canonical_capacity


class StreamSpectralDemand(nn.Module):
    """Saddle-free, small-batch-compatible endpoint demand regularizer on streaming moments.

    Combines:
      1. Exact Gaussian KL free energy to N(0, I) on ``(mu_z, cov_z)``:
         ``0.5 / D * (tr(S) + ||mu_z||^2 - D - logdet(S))``, where ``S = (cov_z + delta*I)/(1 + delta)``.
      2. Sqrt-std repulsion ``mean((sqrt(diag(cov_z) + eps_std) - 1)^2)`` ensuring O(1)
         restoring gradient even if ``Z`` initializes near ``1e-5`` (eliminating the
         ``SIGReg`` zero-saddle reported in ``SADL#16``).

    Unique global minimum = 0 iff ``mu_z == 0`` and ``cov_z == I_D``.
    Has an exact closed-form complete-collapse reference ``D(0)`` with zero RNG overhead.
    """

    def __init__(
        self,
        *,
        delta: float = 1e-3,
        delta_max: float = 0.05,
        adaptive_delta: bool = False,
        std_weight: float = 1.0,
        mean_weight: float = 1.0,
        eps_std: float = 1e-4,
    ) -> None:
        super().__init__()
        if delta <= 0:
            raise ValueError("delta must be positive")
        self.delta = float(delta)
        self.delta_max = float(max(delta_max, delta))
        self.adaptive_delta = bool(adaptive_delta)
        self.std_weight = float(std_weight)
        self.mean_weight = float(mean_weight)
        self.eps_std = float(eps_std)

    def effective_delta(self, dim: int, effective_n: float | None = None) -> float:
        """Rank-aware shrinkage floor: delta(t) = clip(D / N_eff(t), delta, delta_max)."""
        if not self.adaptive_delta or effective_n is None or effective_n <= 0:
            return self.delta
        ratio = float(dim) / max(float(effective_n), 1.0)
        return max(min(ratio, self.delta_max), self.delta)

    def collapse_reference(self, delta: float | None = None) -> float:
        """Exact closed-form energy D(0) when mu_z = 0 and cov_z = 0."""
        d = self.delta if delta is None else float(delta)
        kl_zero = 0.5 * (math.log((1.0 + d) / d) - 1.0 / (1.0 + d))
        std_zero = (1.0 - math.sqrt(self.eps_std)) ** 2
        return kl_zero + self.std_weight * std_zero

    def forward(
        self, mu_z: torch.Tensor, cov_z: torch.Tensor, *, effective_n: float | None = None
    ) -> dict[str, torch.Tensor]:
        d = cov_z.size(0)
        eff_delta = self.effective_delta(d, effective_n)
        eye = torch.eye(d, device=cov_z.device, dtype=cov_z.dtype)
        s_mat = (0.5 * (cov_z + cov_z.T) + eff_delta * eye) / (1.0 + eff_delta)
        logdet = _safe_spd_logdet(s_mat)
        kl_cov = 0.5 * (s_mat.diagonal().sum() - float(d) - logdet) / float(d)
        mean_term = 0.5 * self.mean_weight * mu_z.square().mean()
        std_vals = cov_z.diagonal().clamp_min(0.0).add(self.eps_std).sqrt()
        std_term = (std_vals - 1.0).square().mean()
        loss = kl_cov + mean_term + self.std_weight * std_term
        return {
            "loss": loss,
            "kl_cov": kl_cov.detach(),
            "mean_loss": mean_term.detach(),
            "std_loss": std_term.detach(),
            "eff_delta": cov_z.new_tensor(eff_delta),
        }


class StreamSADL(nn.Module):
    """Gauge-Locked, Dropout-Invariant & Streaming-Covariance Supply-Demand Regularizer.

    Solves three coupled failure modes of standard JEPA/SADL regularizers:
      1. ``INTACT#19`` (Pre-BN mean drift): explicitly locks upstream mean ``mu_h`` and
         works natively with BatchNorm-free ``GaugeLockedProjector`` (zero running_mean lag).
      2. ``SADL#16`` (Non-BN saddle & sparse high-D dropout illusion): uses saddle-free
         ``StreamSpectralDemand`` and integrates with eval-matched clean supply passes.
      3. Small-batch / Online regime (``N << D``): estimates full-rank PSD joint covariance
         across batches via ``StreamingJointMoments``, maintaining full-rank capacity
         gradients even at ``B = 2..8``.
    """

    def __init__(
        self,
        dim_h: int,
        dim_z: int,
        *,
        demand_weight: float = 0.2,
        supply_weight: float = 0.1,
        mean_lock_weight: float = 0.05,
        mean_lock_mode: str = "energy_ratio",
        demand_alpha: float = 0.5,
        ridge: float = 1e-3,
        snr: float = 9.0,
        delta: float = 1e-3,
        delta_max: float = 0.05,
        adaptive_delta: bool = False,
        std_weight: float = 1.0,
        target_window: int | None = None,
        beta: float | None = None,
        grad_scale_mode: str = "exact",
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if mean_lock_mode not in {"energy_ratio", "log_energy", "hybrid"}:
            raise ValueError(f"Unknown mean_lock_mode: {mean_lock_mode!r}")
        self.dim_h = int(dim_h)
        self.dim_z = int(dim_z)
        self.demand_weight = float(demand_weight)
        self.supply_weight = float(supply_weight)
        self.mean_lock_weight = float(mean_lock_weight)
        self.mean_lock_mode = str(mean_lock_mode)
        self.demand_alpha = float(demand_alpha)
        self.ridge = float(ridge)
        self.snr = float(snr)
        self.eps = float(eps)

        self.moments = StreamingJointMoments(
            dim_h=dim_h,
            dim_z=dim_z,
            target_window=target_window,
            beta=beta,
            grad_scale_mode=grad_scale_mode,
        )
        self.demand_reg = StreamSpectralDemand(
            delta=delta,
            delta_max=delta_max,
            adaptive_delta=adaptive_delta,
            std_weight=std_weight,
        )

    def reset_stats(self) -> None:
        self.moments.reset_stats()

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        *,
        update_state: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Compute total StreamSADL loss and full diagnostic telemetry.

        Handles ``N == 1`` singleton batches gracefully (returning zero loss without
        crashing on ``DataLoader(drop_last=False)`` tail batches).
        """
        h_flat = _flatten_bt(h)
        z_flat = _flatten_bt(z)

        if h_flat.size(0) < 2:
            zero = (h_flat.sum() * 0.0 + z_flat.sum() * 0.0).float()
            return {
                "loss": zero,
                "demand_loss": zero.detach(),
                "supply_gap": zero.detach(),
                "mean_lock_loss": zero.detach(),
                "demand_q": zero.detach(),
                "supply_k": zero.detach(),
                "h_exc_cap": zero.detach(),
                "chan_cap": zero.detach(),
                "z_exc_cap": zero.detach(),
                "h_centered_frac": zero.detach(),
                "z_centered_frac": zero.detach(),
                "effective_n": zero.detach(),
                "alpha": zero.detach(),
                "skipped_singleton": torch.tensor(True, device=h_flat.device),
            }

        with torch.autocast(device_type=h_flat.device.type, enabled=False):
            stats = self.moments(
                h_flat, z_flat, update_state=update_state, detach_z_for_cross=True
            )
            eff_n_val = float(stats["effective_n"].item())
            # 1. Endpoint Demand D(z) on streaming Z moments
            dem_out = self.demand_reg(stats["mu_z"], stats["cov_z"], effective_n=eff_n_val)
            demand_loss = dem_out["loss"]
            d_ref = self.demand_reg.collapse_reference(delta=float(dem_out["eff_delta"].item()))

            # 2. Compute detached target demand q (matching SADL geometric mean formulation)
            with torch.no_grad():
                output_free_energy = (demand_loss.detach() / d_ref).clamp_min(0.0)
                external_demand = (1.0 - output_free_energy).clamp(0.0, 1.0)
                z_exc_cap, z_centered_frac = relative_excitation_capacity(
                    stats["cov_z"].detach(),
                    stats["energy_z"].detach(),
                    snr=self.snr,
                    eps=self.eps,
                )
                demand_q = (
                    external_demand.pow(1.0 - self.demand_alpha)
                    * z_exc_cap.pow(self.demand_alpha)
                ).clamp(0.0, 1.0)
                demand_free_energy = -torch.log(demand_q + self.eps)

            # 3. Encoder Supply k = min(source_excitation, channel_capacity)
            h_exc_cap, h_centered_frac = relative_excitation_capacity(
                stats["cov_h"], stats["energy_h"], snr=self.snr, eps=self.eps
            )
            chan_cap = schur_canonical_capacity(
                stats["cov_h"],
                stats["cov_z"].detach(),
                stats["cov_hz"],
                ridge=self.ridge,
                snr=self.snr,
                eps=self.eps,
            )
            supply_k = torch.minimum(h_exc_cap, chan_cap)

            # One-sided log-free-energy supply bridge (active ONLY when supply_k < demand_q)
            supply_gap = F.relu(-torch.log(supply_k + self.eps) - demand_free_energy)

            # 4. Upstream Mean-Lock Gauge Penalty:
            #    - "energy_ratio" (default): m / (v + m + 1e-4) in [0, 1]. Actively expands
            #      variance v (d/dv < 0) during online domain shifts (Bench 3B) without exploding.
            #    - "log_energy": 0.5 * log(1 + m). Strictly bounded gradient <= 0.5 everywhere;
            #      immune to fixed-camera static-background saturation when m >> v (Bench 6).
            #    - "hybrid": 0.5 * energy_ratio + 0.5 * log1p(m).
            h_mean_energy = stats["mu_h"].square().mean()
            if self.mean_lock_mode == "energy_ratio":
                h_var_energy = stats["cov_h"].diagonal().mean().clamp_min(0.0)
                mean_lock_loss = h_mean_energy / (h_var_energy + h_mean_energy + 1e-4)
            elif self.mean_lock_mode == "log_energy":
                mean_lock_loss = 0.5 * torch.log1p(h_mean_energy)
            else:
                h_var_energy = stats["cov_h"].diagonal().mean().clamp_min(0.0)
                ratio = h_mean_energy / (h_var_energy + h_mean_energy + 1e-4)
                mean_lock_loss = 0.5 * ratio + 0.5 * torch.log1p(h_mean_energy)

            total_loss = (
                self.demand_weight * demand_loss
                + self.supply_weight * supply_gap
                + self.mean_lock_weight * mean_lock_loss
            )

        return {
            "loss": total_loss,
            "demand_loss": demand_loss.detach(),
            "supply_gap": supply_gap.detach(),
            "mean_lock_loss": mean_lock_loss.detach(),
            "demand_q": demand_q.detach(),
            "supply_k": supply_k.detach(),
            "h_exc_cap": h_exc_cap.detach(),
            "chan_cap": chan_cap.detach(),
            "z_exc_cap": z_exc_cap.detach(),
            "h_centered_frac": h_centered_frac.detach(),
            "z_centered_frac": z_centered_frac.detach(),
            "effective_n": stats["effective_n"].detach(),
            "alpha": stats["alpha"].detach(),
        }


# ---------------------------------------------------------------------------
# Faithful Baselines (matching zju3dv/SADL official regularizers.py)
# ---------------------------------------------------------------------------

class VISRegularizer(nn.Module):
    """Faithful reproduction of ``VISRegularizer`` from ``zju3dv/SADL``."""

    def __init__(
        self,
        num_proj: int = 256,
        scale_weight: float = 1.0,
        shape_weight: float = 1.0,
        center_weight: float = 1.0,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.num_proj = int(num_proj)
        self.scale_weight = float(scale_weight)
        self.shape_weight = float(shape_weight)
        self.center_weight = float(center_weight)
        self.eps = float(eps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_flat = _flatten_bt(z).float()
        n, d = z_flat.shape
        if n < 2:
            raise ValueError("VISRegularizer requires N >= 2")
        mean = z_flat.mean(dim=0, keepdim=True)
        centered = z_flat - mean
        std = centered.square().mean(dim=0).clamp_min(self.eps).sqrt()
        scale = (std - 1.0).square().mean()
        center = mean.square().mean()

        normed = centered / std.detach().unsqueeze(0).clamp_min(self.eps)
        dirs = F.normalize(
            torch.randn(d, self.num_proj, device=z_flat.device, dtype=torch.float32),
            dim=0,
            eps=1e-8,
        )
        ordered = (normed @ dirs).sort(dim=0).values
        probs = (torch.arange(n, device=z_flat.device, dtype=torch.float32) + 0.5) / float(n)
        gauss = (torch.erfinv(2.0 * probs - 1.0) * math.sqrt(2.0)).unsqueeze(1)
        shape = (ordered - gauss).square().mean()
        return self.scale_weight * scale + self.shape_weight * shape + self.center_weight * center


class SIGRegBaseline(nn.Module):
    """Faithful characteristic-function isotropic Gaussian regularizer (LeWM / SIGReg).

    Matches Epps-Pulley CF test used in LeWM & SADL papers (demonstrating the Z≈0 saddle
    in non-BN setups reported in SADL#16).
    """

    def __init__(self, num_proj: int = 256, num_knots: int = 17, t_max: float = 3.0) -> None:
        super().__init__()
        self.num_proj = int(num_proj)
        knots = torch.linspace(0.0, t_max, num_knots)
        self.register_buffer("knots", knots)
        self.register_buffer("phi_target", torch.exp(-0.5 * knots.square()))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_flat = _flatten_bt(z).float()
        n, d = z_flat.shape
        dirs = F.normalize(
            torch.randn(d, self.num_proj, device=z_flat.device, dtype=torch.float32),
            dim=0,
            eps=1e-8,
        )
        proj = z_flat @ dirs  # [N, K]
        # Characteristic function phi_hat(t) = mean(exp(i * t * proj))
        angles = proj.unsqueeze(-1) * self.knots.view(1, 1, -1)  # [N, K, M]
        cos_mean = angles.cos().mean(dim=0)  # [K, M]
        sin_mean = angles.sin().mean(dim=0)  # [K, M]
        diff_sq = (cos_mean - self.phi_target.unsqueeze(0)).square() + sin_mean.square()
        # Weighted integral approximation
        weights = torch.exp(-0.5 * self.knots.square()).unsqueeze(0)
        return (diff_sq * weights).mean() * float(n)


class VanillaSADL(nn.Module):
    """Faithful single-batch ``SADL`` (``reference_excitation_free_energy``) from ``zju3dv/SADL``."""

    def __init__(
        self,
        output_regularizer: nn.Module | None = None,
        *,
        demand_weight: float = 0.2,
        supply_weight: float = 0.1,
        demand_alpha: float = 0.5,
        ridge: float = 1e-3,
        snr: float = 9.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.output_regularizer = output_regularizer or VISRegularizer(eps=1e-12)
        self.demand_weight = float(demand_weight)
        self.supply_weight = float(supply_weight)
        self.demand_alpha = float(demand_alpha)
        self.ridge = float(ridge)
        self.snr = float(snr)
        self.eps = float(eps)
        self._ref_cache: dict[tuple[int, ...], float] = {}

    def _collapse_ref(self, z_flat: torch.Tensor) -> float:
        key = tuple(z_flat.shape)
        if key not in self._ref_cache:
            with torch.no_grad():
                zeros = torch.zeros_like(z_flat, dtype=torch.float32)
                val = float(self.output_regularizer(zeros).item())
                self._ref_cache[key] = max(val, 1e-6)
        return self._ref_cache[key]

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> dict[str, torch.Tensor]:
        h_flat = _flatten_bt(h).float()
        z_flat = _flatten_bt(z).float()
        n = float(h_flat.size(0))

        with torch.autocast(device_type=h_flat.device.type, enabled=False):
            demand_loss = self.output_regularizer(z_flat)
            d_ref = self._collapse_ref(z_flat)

            hc = h_flat - h_flat.mean(dim=0, keepdim=True)
            zc = z_flat.detach() - z_flat.detach().mean(dim=0, keepdim=True)
            cov_h = (hc.T @ hc) / n
            cov_z = (zc.T @ zc) / n
            cov_hz = (hc.T @ zc) / n
            energy_h = h_flat.square().mean()
            energy_z = z_flat.detach().square().mean()

            with torch.no_grad():
                out_fe = (demand_loss.detach() / d_ref).clamp_min(0.0)
                ext_dem = (1.0 - out_fe).clamp(0.0, 1.0)
                z_exc, z_cf = relative_excitation_capacity(
                    cov_z, energy_z, snr=self.snr, eps=self.eps
                )
                demand_q = (
                    ext_dem.pow(1.0 - self.demand_alpha) * z_exc.pow(self.demand_alpha)
                ).clamp(0.0, 1.0)
                dem_fe = -torch.log(demand_q + self.eps)

            h_exc, h_cf = relative_excitation_capacity(
                cov_h, energy_h, snr=self.snr, eps=self.eps
            )
            chan_cap = schur_canonical_capacity(
                cov_h, cov_z, cov_hz, ridge=self.ridge, snr=self.snr, eps=self.eps
            )
            supply_k = torch.minimum(h_exc, chan_cap)
            supply_gap = F.relu(-torch.log(supply_k + self.eps) - dem_fe)

            total_loss = self.demand_weight * demand_loss + self.supply_weight * supply_gap

        return {
            "loss": total_loss,
            "demand_loss": demand_loss.detach(),
            "supply_gap": supply_gap.detach(),
            "demand_q": demand_q.detach(),
            "supply_k": supply_k.detach(),
            "h_exc_cap": h_exc.detach(),
            "chan_cap": chan_cap.detach(),
            "z_exc_cap": z_exc.detach(),
            "h_centered_frac": h_cf.detach(),
            "z_centered_frac": z_cf.detach(),
        }
