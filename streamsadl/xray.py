"""JEPA X-Ray Profiler: Real-time geometry diagnostics and early-warning alerts."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
import torch


@torch.no_grad()
def compute_rankme(x: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Effective Rank (RankMe = exp(H(sigma / sum(sigma)))) of centered ``[N, D]``."""
    x32 = x.reshape(-1, x.size(-1)).float().cpu()
    if x32.size(0) < 2:
        return 1.0
    xc = x32 - x32.mean(dim=0, keepdim=True)
    # Run eigvalsh on CPU for small D x D covariance (avoids MPS 32KB threadgroup fallback warning)
    cov = (xc.T @ xc) / float(x32.size(0))
    cov = 0.5 * (cov + cov.T)
    eigs = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    svals = eigs.sqrt()
    total = svals.sum().item()
    if total <= eps:
        return 0.0
    p = (svals / total).clamp_min(eps)
    entropy = -(p * p.log()).sum().item()
    return float(math.exp(entropy))


@torch.no_grad()
def compute_dead_dims_pct(x: torch.Tensor, threshold: float = 1e-3) -> float:
    """Percentage of dimensions whose standard deviation falls below ``threshold``."""
    x32 = x.reshape(-1, x.size(-1)).float()
    std = x32.std(dim=0, unbiased=False)
    return float((std < threshold).float().mean().item() * 100.0)


@torch.no_grad()
def compute_effective_rank_gated(
    x: torch.Tensor,
    *,
    dead_threshold: float = 1e-3,
    max_dead_pct: float = 50.0,
) -> dict[str, float | bool]:
    """Amplitude-gated RankMe preventing scale-invariant noise-floor illusions.

    Because RankMe is strictly scale-invariant, an amplitude-collapsed representation
    (``std < 1e-3`` across >50% of dims) can still produce artificially high RankMe
    from floating-point noise. This helper reports both raw RankMe and an explicit
    ``amplitude_valid`` flag + ``gated_rankme`` (0.0 when amplitude-collapsed).
    """
    x32 = x.reshape(-1, x.size(-1)).float()
    std = x32.std(dim=0, unbiased=False)
    dead_pct = float((std < dead_threshold).float().mean().item() * 100.0)
    mean_std = float(std.mean().item())
    raw_rankme = compute_rankme(x32)
    valid = dead_pct < max_dead_pct
    return {
        "raw_rankme": raw_rankme,
        "gated_rankme": raw_rankme if valid else 0.0,
        "dead_pct": dead_pct,
        "mean_std": mean_std,
        "amplitude_valid": valid,
    }


@torch.no_grad()
def compute_bn_mean_drift_sd(
    bn_layer: torch.nn.BatchNorm1d, pre_bn_activations: torch.Tensor, eps: float = 1e-6
) -> float:
    """Median channel-wise lag (in SDs) between stored ``bn.running_mean`` and actual mean.

    Directly reproduces the diagnostic metric from ``zju3dv/INTACT-JEPA#19``.
    """
    u = pre_bn_activations.reshape(-1, pre_bn_activations.size(-1)).float()
    actual_mean = u.mean(dim=0)
    actual_std = u.std(dim=0, unbiased=False).clamp_min(eps)
    stored_mean = bn_layer.running_mean.float().to(u.device)
    lag_sd = (stored_mean - actual_mean).abs() / actual_std
    return float(lag_sd.median().item())


@dataclass
class XRaySnapshot:
    step: int
    rankme_h: float
    rankme_z: float
    dead_dims_h_pct: float
    dead_dims_z_pct: float
    supply_k: float
    demand_q: float
    mean_norm_h: float
    std_h_mean: float = 0.0
    std_z_mean: float = 0.0
    amplitude_valid: bool = True
    bn_drift_sd: float | None = None
    train_eval_k_gap: float | None = None
    alerts: list[str] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class JEPAXRayProfiler:
    """Lightweight diagnostic profiler detecting silent collapse, BN lag, and dropout illusion."""

    def __init__(
        self,
        *,
        bn_drift_threshold_sd: float = 0.5,
        dead_dim_alert_pct: float = 20.0,
        supply_deficit_threshold: float = 0.25,
        dropout_gap_threshold: float = 0.15,
    ) -> None:
        self.bn_drift_threshold_sd = float(bn_drift_threshold_sd)
        self.dead_dim_alert_pct = float(dead_dim_alert_pct)
        self.supply_deficit_threshold = float(supply_deficit_threshold)
        self.dropout_gap_threshold = float(dropout_gap_threshold)
        self.history: list[XRaySnapshot] = []

    @torch.no_grad()
    def record(
        self,
        step: int,
        h: torch.Tensor,
        z: torch.Tensor,
        *,
        supply_k: float,
        demand_q: float,
        bn_drift_sd: float | None = None,
        eval_supply_k: float | None = None,
    ) -> XRaySnapshot:
        h32 = h.reshape(-1, h.size(-1)).float()
        z32 = z.reshape(-1, z.size(-1)).float()

        rankme_h = compute_rankme(h32)
        rankme_z = compute_rankme(z32)
        dead_h = compute_dead_dims_pct(h32)
        dead_z = compute_dead_dims_pct(z32)
        std_h_mean = float(h32.std(dim=0, unbiased=False).mean().item())
        std_z_mean = float(z32.std(dim=0, unbiased=False).mean().item())
        amplitude_valid = (dead_h < 50.0) and (dead_z < 50.0)
        mean_norm_h = float(h32.mean(dim=0).norm().item() / math.sqrt(h32.size(-1)))

        alerts: list[str] = []
        if not amplitude_valid:
            alerts.append(
                f"AMPLITUDE_COLLAPSE(dead_h={dead_h:.1f}%,dead_z={dead_z:.1f}%,std_z={std_z_mean:.2e})"
            )
        if bn_drift_sd is not None and bn_drift_sd >= self.bn_drift_threshold_sd:
            alerts.append(f"BN_MEAN_DRIFT({bn_drift_sd:.2f} SD)")
        if dead_h >= self.dead_dim_alert_pct:
            alerts.append(f"ENCODER_DEAD_DIMS({dead_h:.1f}%)")
        if dead_z >= self.dead_dim_alert_pct:
            alerts.append(f"PROJECTOR_DEAD_DIMS({dead_z:.1f}%)")
        if demand_q - supply_k >= self.supply_deficit_threshold:
            alerts.append(f"SUPPLY_STARVATION(q={demand_q:.2f},k={supply_k:.2f})")
        train_eval_gap = None
        if eval_supply_k is not None:
            train_eval_gap = float(supply_k - eval_supply_k)
            if train_eval_gap >= self.dropout_gap_threshold:
                alerts.append(f"DROPOUT_ILLUSION(gap={train_eval_gap:.2f})")

        snap = XRaySnapshot(
            step=int(step),
            rankme_h=rankme_h,
            rankme_z=rankme_z,
            dead_dims_h_pct=dead_h,
            dead_dims_z_pct=dead_z,
            supply_k=float(supply_k),
            demand_q=float(demand_q),
            mean_norm_h=mean_norm_h,
            std_h_mean=std_h_mean,
            std_z_mean=std_z_mean,
            amplitude_valid=amplitude_valid,
            bn_drift_sd=bn_drift_sd,
            train_eval_k_gap=train_eval_gap,
            alerts=alerts,
        )
        self.history.append(snap)
        return snap

    def export_dicts(self) -> list[dict]:
        return [s.to_dict() for s in self.history]
