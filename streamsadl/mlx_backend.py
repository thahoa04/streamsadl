"""Native Apple Silicon MLX implementation of StreamSADL (Chan-merge + exact SPD logdet VJP)."""

from __future__ import annotations

import math
import mlx.core as mx


@mx.custom_function
def spd_logdet(S: mx.array) -> mx.array:
    """Log-determinant of a symmetric positive-definite matrix via Cholesky (CPU stream)."""
    L = mx.linalg.cholesky(S, stream=mx.cpu)
    return 2.0 * mx.sum(mx.log(mx.diag(L)))


@spd_logdet.vjp
def _spd_logdet_vjp(primals, cotangent, outputs):
    """Exact closed-form VJP: d(logdet S)/dS = S^{-T} = S^{-1} for SPD S."""
    S = primals[0] if isinstance(primals, tuple) else primals
    L = mx.linalg.cholesky(S, stream=mx.cpu)
    S_inv = mx.linalg.cholesky_inv(L, stream=mx.cpu)
    grad = cotangent * S_inv
    return (grad,) if isinstance(primals, tuple) else grad


def _st_scale_mx(blended: mx.array, alpha: float, mode: str) -> mx.array:
    if mode == "raw" or alpha >= 1.0 - 1e-12:
        return blended
    scale = (1.0 / max(alpha, 1e-6)) if mode == "exact" else (1.0 / math.sqrt(max(alpha, 1e-6)))
    det = mx.stop_gradient(blended)
    return det + scale * (blended - det)


def relative_excitation_capacity_mx(
    cov: mx.array, total_energy: mx.array, *, snr: float = 9.0, eps: float = 1e-8
) -> tuple[mx.array, mx.array]:
    d = cov.shape[0]
    energy = mx.maximum(total_energy, mx.array(eps, dtype=mx.float32))
    rel_cov = cov / energy
    eye = mx.eye(d, dtype=mx.float32)
    mat = 0.5 * (eye + snr * rel_cov + (eye + snr * rel_cov).T) + 1e-7 * eye
    ld = spd_logdet(mat)
    max_ld = float(d) * math.log1p(snr)
    cap = mx.clip(ld / max_ld, 0.0, 1.0)
    cfrac = mx.clip(mx.mean(mx.diag(cov)) / energy, 0.0, 1.0)
    return cap, cfrac


def schur_canonical_capacity_mx(
    cov_h: mx.array,
    cov_z: mx.array,
    cov_hz: mx.array,
    *,
    ridge: float = 1e-3,
    snr: float = 9.0,
    eps: float = 1e-8,
) -> mx.array:
    """Exact Schur-Complement LogDet canonical capacity in native Apple MLX."""
    dh = cov_h.shape[0]
    dz = cov_z.shape[0]
    eye_h = mx.eye(dh, dtype=mx.float32)
    eye_z = mx.eye(dz, dtype=mx.float32)

    sh = mx.stop_gradient(mx.maximum(mx.mean(mx.diag(cov_h)), mx.array(eps, dtype=mx.float32)))
    sz = mx.stop_gradient(mx.maximum(mx.mean(mx.diag(cov_z)), mx.array(eps, dtype=mx.float32)))

    ch_norm = 0.5 * (cov_h + cov_h.T) / sh + (ridge + 1e-7) * eye_h
    cz_reg = mx.stop_gradient(0.5 * (cov_z + cov_z.T) + (ridge * sz + 1e-7) * eye_z)

    lz = mx.linalg.cholesky(cz_reg, stream=mx.cpu)
    cz_inv = mx.stop_gradient(mx.linalg.cholesky_inv(lz, stream=mx.cpu))
    q_norm = (cov_hz @ cz_inv @ cov_hz.T) / sh
    q_norm = 0.5 * (q_norm + q_norm.T)

    ld_num = spd_logdet(ch_norm + snr * q_norm)
    ld_den = spd_logdet(ch_norm)
    rank = min(dh, dz)
    max_ld = float(rank) * math.log1p(snr)
    return mx.clip((ld_num - ld_den) / max_ld, 0.0, 1.0)


class StreamSADLMLX:
    """Native Apple Silicon MLX StreamSADL using zero-cancellation Chan covariance merge."""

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
        target_window: int | None = None,
        grad_scale_mode: str = "exact",
        eps: float = 1e-8,
    ) -> None:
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
        self.delta = float(delta)
        self.target_window = int(
            target_window if target_window is not None else max(128, 2 * max(dim_h, dim_z))
        )
        self.grad_scale_mode = grad_scale_mode
        self.eps = float(eps)
        self.d_ref = 0.5 * (math.log((1.0 + delta) / delta) - 1.0 / (1.0 + delta)) + (
            1.0 - math.sqrt(1e-4)
        ) ** 2
        self.reset_stats()

    def reset_stats(self) -> None:
        self.mu_h_buf = mx.zeros((self.dim_h,), dtype=mx.float32)
        self.cov_h_buf = mx.zeros((self.dim_h, self.dim_h), dtype=mx.float32)
        self.mu_z_buf = mx.zeros((self.dim_z,), dtype=mx.float32)
        self.cov_z_buf = mx.zeros((self.dim_z, self.dim_z), dtype=mx.float32)
        self.cov_hz_buf = mx.zeros((self.dim_h, self.dim_z), dtype=mx.float32)
        self.weight_sum = 0.0

    def loss_and_metrics(
        self, h: mx.array, z: mx.array, *, update_state: bool = True
    ) -> tuple[mx.array, dict[str, mx.array]]:
        """Differentiable StreamSADL loss w.r.t. (h, z) in Apple MLX."""
        h32 = h.reshape(-1, self.dim_h).astype(mx.float32)
        z32 = z.reshape(-1, self.dim_z).astype(mx.float32)
        z32_det = mx.stop_gradient(z32)
        n = int(h32.shape[0])
        denom = float(n - 1)

        beta = max(min(float(n) / float(self.target_window), 1.0), 0.01)
        prev_w = self.weight_sum
        new_w = (1.0 - beta) * prev_w + beta
        alpha = beta / max(new_w, 1e-12)
        one_minus = 1.0 - alpha

        mu_h_b = mx.mean(h32, axis=0)
        hc_b = h32 - mu_h_b[None, :]
        cov_h_b = (hc_b.T @ hc_b) / denom

        mu_z_b = mx.mean(z32, axis=0)
        zc_b = z32 - mu_z_b[None, :]
        cov_z_b = (zc_b.T @ zc_b) / denom

        mu_z_b_det = mx.stop_gradient(mu_z_b)
        zc_b_det = z32_det - mu_z_b_det[None, :]
        cov_hz_b = (hc_b.T @ zc_b_det) / denom

        if prev_w > 0.0 and one_minus > 0.0:
            mu_h_raw = one_minus * mx.stop_gradient(self.mu_h_buf) + alpha * mu_h_b
            cov_h_raw = one_minus * mx.stop_gradient(self.cov_h_buf) + alpha * cov_h_b
            mu_z_raw = one_minus * mx.stop_gradient(self.mu_z_buf) + alpha * mu_z_b
            cov_z_raw = one_minus * mx.stop_gradient(self.cov_z_buf) + alpha * cov_z_b
            cov_hz_raw = one_minus * mx.stop_gradient(self.cov_hz_buf) + alpha * cov_hz_b
        else:
            mu_h_raw = mu_h_b
            cov_h_raw = cov_h_b
            mu_z_raw = mu_z_b
            cov_z_raw = cov_z_b
            cov_hz_raw = cov_hz_b

        mu_h = _st_scale_mx(mu_h_raw, alpha, self.grad_scale_mode)
        cov_h = _st_scale_mx(cov_h_raw, alpha, self.grad_scale_mode)
        cov_h = 0.5 * (cov_h + cov_h.T)
        mu_z = _st_scale_mx(mu_z_raw, alpha, self.grad_scale_mode)
        cov_z = _st_scale_mx(cov_z_raw, alpha, self.grad_scale_mode)
        cov_z = 0.5 * (cov_z + cov_z.T)
        cov_hz = _st_scale_mx(cov_hz_raw, alpha, self.grad_scale_mode)

        energy_h = mx.mean(mx.diag(cov_h)) + mx.mean(mu_h * mu_h)
        energy_z = mx.mean(mx.diag(cov_z)) + mx.mean(mu_z * mu_z)

        # Endpoint StreamSpectralDemand
        eye_z = mx.eye(self.dim_z, dtype=mx.float32)
        s_mat = (cov_z + self.delta * eye_z) / (1.0 + self.delta)
        s_mat = 0.5 * (s_mat + s_mat.T)
        kl_cov = 0.5 * (mx.sum(mx.diag(s_mat)) - float(self.dim_z) - spd_logdet(s_mat)) / float(
            self.dim_z
        )
        mean_term = 0.5 * mx.mean(mu_z * mu_z)
        std_vals = mx.sqrt(mx.maximum(mx.diag(cov_z), 0.0) + 1e-4)
        std_term = mx.mean((std_vals - 1.0) ** 2)
        demand_loss = kl_cov + mean_term + std_term

        out_fe = mx.maximum(mx.stop_gradient(demand_loss) / self.d_ref, 0.0)
        ext_dem = mx.clip(1.0 - out_fe, 0.0, 1.0)
        z_exc, _ = relative_excitation_capacity_mx(
            mx.stop_gradient(cov_z), mx.stop_gradient(energy_z), snr=self.snr, eps=self.eps
        )
        demand_q = mx.stop_gradient(
            mx.clip(
                mx.power(ext_dem, 1.0 - self.demand_alpha) * mx.power(z_exc, self.demand_alpha),
                0.0,
                1.0,
            )
        )
        dem_fe = -mx.log(demand_q + self.eps)

        h_exc, _ = relative_excitation_capacity_mx(cov_h, energy_h, snr=self.snr, eps=self.eps)
        chan_cap = schur_canonical_capacity_mx(
            cov_h, cov_z, cov_hz, ridge=self.ridge, snr=self.snr, eps=self.eps
        )
        supply_k = mx.minimum(h_exc, chan_cap)
        supply_gap = mx.maximum(-mx.log(supply_k + self.eps) - dem_fe, 0.0)

        h_mean_energy = mx.mean(mu_h * mu_h)
        if self.mean_lock_mode == "energy_ratio":
            h_var_energy = mx.maximum(mx.mean(mx.diag(cov_h)), 0.0)
            mean_lock = h_mean_energy / (h_var_energy + h_mean_energy + 1e-4)
        elif self.mean_lock_mode == "log_energy":
            mean_lock = 0.5 * mx.log1p(h_mean_energy)
        else:
            h_var_energy = mx.maximum(mx.mean(mx.diag(cov_h)), 0.0)
            ratio = h_mean_energy / (h_var_energy + h_mean_energy + 1e-4)
            mean_lock = 0.5 * ratio + 0.5 * mx.log1p(h_mean_energy)

        total_loss = (
            self.demand_weight * demand_loss
            + self.supply_weight * supply_gap
            + self.mean_lock_weight * mean_lock
        )

        if update_state:
            self.mu_h_buf = mx.stop_gradient(mu_h_raw)
            self.cov_h_buf = mx.stop_gradient(0.5 * (cov_h_raw + cov_h_raw.T))
            self.mu_z_buf = mx.stop_gradient(mu_z_raw)
            self.cov_z_buf = mx.stop_gradient(0.5 * (cov_z_raw + cov_z_raw.T))
            self.cov_hz_buf = mx.stop_gradient(cov_hz_raw)
            self.weight_sum = new_w

        return total_loss, {
            "demand_loss": mx.stop_gradient(demand_loss),
            "supply_gap": mx.stop_gradient(supply_gap),
            "demand_q": demand_q,
            "supply_k": mx.stop_gradient(supply_k),
        }
