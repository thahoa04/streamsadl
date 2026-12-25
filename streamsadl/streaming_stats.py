"""Drift-immune Bessel-unbiased within-batch pooled EMA estimator for small-batch JEPA."""

from __future__ import annotations

import math
import torch
from torch import nn


def _straight_through_scale(
    blended: torch.Tensor, alpha: float, mode: str
) -> torch.Tensor:
    """Preserve exact forward value while scaling the local gradient w.r.t. the live batch.

    In ``blended = (1 - alpha) * sg(hist) + alpha * batch``, raw backprop damps the live
    batch gradient by ``alpha``. Applying a straight-through factor ``s`` keeps
    ``value == blended`` identically while yielding ``s * alpha * d(batch)``:
      - ``"exact"``: ``s = 1 / alpha`` (unit-weight local linear score scaling).
      - ``"sqrt"``:  ``s = 1 / sqrt(alpha)`` (variance-damped for tiny batches).
      - ``"raw"``:   ``s = 1.0`` (unscaled).
    """
    if mode == "raw" or alpha >= 1.0 - 1e-12:
        return blended
    if mode == "exact":
        scale = 1.0 / max(alpha, 1e-6)
    elif mode == "sqrt":
        scale = 1.0 / math.sqrt(max(alpha, 1e-6))
    else:
        raise ValueError(f"Unknown grad_scale_mode: {mode!r}")
    detached = blended.detach()
    return detached + scale * (blended - detached)


class StreamingJointMoments(nn.Module):
    """Bessel-unbiased within-batch pooled EMA of joint (H, Z) covariances.

    Pools pure within-batch unbiased sample covariances ``S_b = (1/(N-1)) X_c^T X_c``:
      1. **Immune to Temporal Mean-Drift Illusion**: collapsed constants wobbling across
         steps yield ``S_b == 0`` identically (zero fake inter-step variance).
      2. **Unbiased under within-batch IID for all ``N >= 2``**: ``E[S_b] = Sigma_true``.
      3. **Zero float32 cancellation & Unconditional Joint-PSD**: convex sum of PSD outer
         products with zero subtraction of uncentered moments.
      4. **Zero eval-mode pollution**: under ``.eval()``, bypasses training EMA buffers
         and evaluates statistics purely on the incoming batch.
      5. **Activation-checkpointing safe**: callers using gradient checkpointing can pass
         ``update_state=False`` on recomputation passes and call ``update_buffers`` once.
    """

    def __init__(
        self,
        dim_h: int,
        dim_z: int,
        *,
        target_window: int | None = None,
        beta: float | None = None,
        beta_min: float = 0.01,
        grad_scale_mode: str = "exact",
    ) -> None:
        super().__init__()
        if dim_h < 1 or dim_z < 1:
            raise ValueError("dim_h and dim_z must be positive")
        if grad_scale_mode not in {"exact", "sqrt", "raw"}:
            raise ValueError(f"Invalid grad_scale_mode: {grad_scale_mode!r}")
        self.dim_h = int(dim_h)
        self.dim_z = int(dim_z)
        self.target_window = int(
            target_window if target_window is not None else max(128, 2 * max(dim_h, dim_z))
        )
        self.fixed_beta = None if beta is None else float(beta)
        self.beta_min = float(beta_min)
        self.grad_scale_mode = grad_scale_mode

        self.register_buffer("mu_h_buf", torch.zeros(self.dim_h, dtype=torch.float32))
        self.register_buffer("cov_h_buf", torch.zeros(self.dim_h, self.dim_h, dtype=torch.float32))
        self.register_buffer("mu_z_buf", torch.zeros(self.dim_z, dtype=torch.float32))
        self.register_buffer("cov_z_buf", torch.zeros(self.dim_z, self.dim_z, dtype=torch.float32))
        self.register_buffer("cov_hz_buf", torch.zeros(self.dim_h, self.dim_z, dtype=torch.float32))
        self.register_buffer("weight_sum", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("effective_n_buf", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("steps", torch.tensor(0, dtype=torch.long))

    def reset_stats(self) -> None:
        """Reset all streaming moment accumulators."""
        self.mu_h_buf.zero_()
        self.cov_h_buf.zero_()
        self.mu_z_buf.zero_()
        self.cov_z_buf.zero_()
        self.cov_hz_buf.zero_()
        self.weight_sum.zero_()
        self.effective_n_buf.zero_()
        self.steps.zero_()

    def _effective_beta(self, num_samples: int) -> float:
        if self.fixed_beta is not None:
            return max(min(self.fixed_beta, 1.0), 1e-6)
        raw = float(num_samples) / float(self.target_window)
        return max(min(raw, 1.0), self.beta_min)

    def forward(
        self,
        h_flat: torch.Tensor,
        z_flat: torch.Tensor,
        *,
        update_state: bool = True,
        detach_z_for_cross: bool = True,
        use_running_stats: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        if h_flat.ndim != 2 or z_flat.ndim != 2:
            raise ValueError("h_flat and z_flat must be rank-2 [N, D] tensors")
        if h_flat.size(0) != z_flat.size(0):
            raise ValueError("h_flat and z_flat must have identical sample count N")
        if h_flat.size(0) < 2:
            raise ValueError("StreamingJointMoments requires at least 2 samples per step")
        if h_flat.size(1) != self.dim_h or z_flat.size(1) != self.dim_z:
            raise ValueError(
                f"Expected dims ({self.dim_h}, {self.dim_z}), got "
                f"({h_flat.size(1)}, {z_flat.size(1)})"
            )

        h32 = h_flat.float()
        z32 = z_flat.float()
        z32_det = z32.detach()
        n = int(h32.size(0))
        denom = float(n - 1)

        # Prevent eval-mode contamination: never blend stale training EMA
        # buffers when in .eval() mode unless caller explicitly sets use_running_stats=True.
        blend_ema = self.training if use_running_stats is None else bool(use_running_stats)

        beta = self._effective_beta(n)
        prev_w = float(self.weight_sum.item())
        new_w = (1.0 - beta) * prev_w + beta
        alpha = (beta / max(new_w, 1e-12)) if blend_ema else 1.0
        one_minus = 1.0 - alpha

        # Exact exponentially weighted effective sample count (accurate even for varying batch size)
        prev_eff_n = float(self.effective_n_buf.item())
        cur_eff_n = ((1.0 - beta) * prev_eff_n + float(n)) if (blend_ema and prev_w > 0.0) else float(n)

        mu_h_b = h32.mean(dim=0)
        hc_b = h32 - mu_h_b.unsqueeze(0)
        cov_h_b = (hc_b.T @ hc_b) / denom

        mu_z_b = z32.mean(dim=0)
        zc_b = z32 - mu_z_b.unsqueeze(0)
        cov_z_b = (zc_b.T @ zc_b) / denom

        mu_z_b_cross = mu_z_b.detach() if detach_z_for_cross else mu_z_b
        zc_b_cross = z32_det - mu_z_b_cross.unsqueeze(0) if detach_z_for_cross else zc_b
        cov_hz_b = (hc_b.T @ zc_b_cross) / denom

        if blend_ema and prev_w > 0.0 and one_minus > 0.0:
            mu_h_raw = one_minus * self.mu_h_buf + alpha * mu_h_b
            cov_h_raw = one_minus * self.cov_h_buf + alpha * cov_h_b
            mu_z_raw = one_minus * self.mu_z_buf + alpha * mu_z_b
            cov_z_raw = one_minus * self.cov_z_buf + alpha * cov_z_b
            cov_hz_raw = one_minus * self.cov_hz_buf + alpha * cov_hz_b
        else:
            mu_h_raw = mu_h_b
            cov_h_raw = cov_h_b
            mu_z_raw = mu_z_b
            cov_z_raw = cov_z_b
            cov_hz_raw = cov_hz_b

        mu_h = _straight_through_scale(mu_h_raw, alpha, self.grad_scale_mode)
        cov_h = _straight_through_scale(cov_h_raw, alpha, self.grad_scale_mode)
        cov_h = 0.5 * (cov_h + cov_h.T)

        mu_z = _straight_through_scale(mu_z_raw, alpha, self.grad_scale_mode)
        cov_z = _straight_through_scale(cov_z_raw, alpha, self.grad_scale_mode)
        cov_z = 0.5 * (cov_z + cov_z.T)

        cov_hz = _straight_through_scale(cov_hz_raw, alpha, self.grad_scale_mode)

        energy_h = cov_h.diagonal().mean() + mu_h.square().mean()
        energy_z = cov_z.diagonal().mean() + mu_z.square().mean()

        if update_state and self.training:
            with torch.no_grad():
                cov_hz_det = (hc_b.detach().T @ (z32_det - mu_z_b.detach().unsqueeze(0))) / denom
                if prev_w > 0.0 and one_minus > 0.0:
                    self.cov_h_buf.mul_(one_minus).add_(cov_h_b.detach(), alpha=alpha)
                    self.cov_h_buf.copy_(0.5 * (self.cov_h_buf + self.cov_h_buf.T))
                    self.cov_z_buf.mul_(one_minus).add_(cov_z_b.detach(), alpha=alpha)
                    self.cov_z_buf.copy_(0.5 * (self.cov_z_buf + self.cov_z_buf.T))
                    self.cov_hz_buf.mul_(one_minus).add_(cov_hz_det, alpha=alpha)
                    self.mu_h_buf.mul_(one_minus).add_(mu_h_b.detach(), alpha=alpha)
                    self.mu_z_buf.mul_(one_minus).add_(mu_z_b.detach(), alpha=alpha)
                else:
                    self.mu_h_buf.copy_(mu_h_b.detach())
                    self.cov_h_buf.copy_(0.5 * (cov_h_b.detach() + cov_h_b.detach().T))
                    self.mu_z_buf.copy_(mu_z_b.detach())
                    self.cov_z_buf.copy_(0.5 * (cov_z_b.detach() + cov_z_b.detach().T))
                    self.cov_hz_buf.copy_(cov_hz_det)
                self.weight_sum.fill_(new_w)
                self.effective_n_buf.fill_(cur_eff_n)
                self.steps.add_(1)

        return {
            "mu_h": mu_h,
            "cov_h": cov_h,
            "energy_h": energy_h,
            "mu_z": mu_z,
            "cov_z": cov_z,
            "energy_z": energy_z,
            "cov_hz": cov_hz,
            "beta": h32.new_tensor(beta),
            "alpha": h32.new_tensor(alpha),
            "effective_n": h32.new_tensor(cur_eff_n),
        }
