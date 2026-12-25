"""StreamSADL v0.2 Scaling Module: torch.compile(fullgraph=True), DDP 2-Pass Bessel Pooling, and BlockDiagonalStreamSADL (D=2048..4096).

Design invariants:
  - Uses pure within-batch Bessel-unbiased EMA across optimizer steps (NEVER Chan's inter-step
    delta*delta^T term!) so Temporal Mean-Drift Illusion remains 100% impossible even in DDP
    and high-dimensional block-diagonal regimes.
  - Across DDP ranks WITHIN the same step, uses exact 2-Pass Global-Mean-First scatter
    summation (`S_global = sum_k (H_k - mu_global.detach())^T (H_k - mu_global.detach()) / (N-1)`),
    which is strictly PSD, float32 cancellation-free, and exact for uneven per-rank batch sizes.
  - Eliminates Python data-dependent branches in `safe_spd_logdet_branchless` via GPU-resident
    `torch.linalg.cholesky_ex(..., check_errors=False)` for 100% `torch.compile(fullgraph=True)`
    compatibility.
"""

from __future__ import annotations

import math
import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F

try:
    import torch.distributed._functional_collectives as funcol
except ImportError:
    funcol = None


def safe_spd_logdet_branchless(
    mat: torch.Tensor,
    jitter_tier1: float = 1e-4,
    jitter_tier2: float = 1e-2,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Graph-break-free SPD logdet for ``[D, D]`` or batched ``[G, b, b]`` matrices.

    100% compatible with ``torch.compile(fullgraph=True)``: zero ``.item()`` CPU-GPU syncs,
    zero Python data branches, and zero ``0 * NaN`` backward leaks.
    """
    mat = 0.5 * (mat + mat.mT)
    d = mat.size(-1)
    eye = torch.eye(d, device=mat.device, dtype=mat.dtype)
    scale = (
        mat.diagonal(dim1=-2, dim2=-1)
        .abs()
        .mean(dim=-1)
        .detach()
        .clamp_min(eps)[..., None, None]
    )

    with torch.no_grad():
        mat_det = mat.detach()
        _, info0 = torch.linalg.cholesky_ex(mat_det, check_errors=False)
        _, info1 = torch.linalg.cholesky_ex(
            mat_det + (jitter_tier1 * scale) * eye, check_errors=False
        )
        ok0 = (info0 == 0)[..., None, None]
        ok1 = (info1 == 0)[..., None, None]
        mult = torch.where(
            ok0,
            torch.zeros((), device=mat.device, dtype=mat.dtype),
            torch.where(
                ok1,
                torch.full((), jitter_tier1, device=mat.device, dtype=mat.dtype),
                torch.full((), jitter_tier2, device=mat.device, dtype=mat.dtype),
            ),
        )

    mat_safe = mat + (mult * scale) * eye
    chol, _ = torch.linalg.cholesky_ex(mat_safe, check_errors=False)
    diag = chol.diagonal(dim1=-2, dim2=-1).clamp_min(1e-30)
    return 2.0 * torch.log(diag).sum(dim=-1)


def _ddp_all_reduce_sum_ste(
    tensor: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Compile-friendly all_reduce(SUM) with exact DDP gradient compensation (x * W)."""
    if not (dist.is_available() and dist.is_initialized()):
        return tensor
    pg = dist.group.WORLD if group is None else group
    world_size = dist.get_world_size(pg)
    if world_size <= 1:
        return tensor
    with torch.no_grad():
        if funcol is not None:
            global_sum = funcol.all_reduce(tensor.detach(), reduceOp="sum", group=pg)
        else:
            global_sum = tensor.detach().clone()
            dist.all_reduce(global_sum, op=dist.ReduceOp.SUM, group=pg)
    scaled = tensor * float(world_size)
    return scaled + (global_sum - scaled).detach()


def _ddp_all_reduce_sum_nograd(
    tensor: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized()):
        return tensor
    pg = dist.group.WORLD if group is None else group
    if dist.get_world_size(pg) <= 1:
        return tensor
    if funcol is not None:
        return funcol.all_reduce(tensor, reduceOp="sum", group=pg)
    out = tensor.clone()
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=pg)
    return out


class DistributedBlockJointMoments(nn.Module):
    """DDP-synchronized, Bessel-unbiased within-batch pooled EMA for ``[G, b, b]`` blocks.

    Preserves 100% Temporal Mean-Drift Immunity (zero inter-step ``delta*delta^T`` term)
    while reducing covariance memory from ``O(D^2)`` to ``O(D^2 / G)`` and compute from
    ``O(D^3)`` to ``O(D^3 / G^2)``.
    """

    def __init__(
        self,
        dim_h: int,
        dim_z: int,
        *,
        num_groups: int = 8,
        target_window: int | None = 512,
        beta: float | None = None,
        beta_min: float = 0.01,
        grad_scale_mode: str = "exact",
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        if dim_h % num_groups != 0 or dim_z % num_groups != 0:
            raise ValueError(
                f"dim_h ({dim_h}) and dim_z ({dim_z}) must be divisible by num_groups ({num_groups})"
            )
        if grad_scale_mode not in {"exact", "sqrt", "raw"}:
            raise ValueError(f"Invalid grad_scale_mode: {grad_scale_mode!r}")
        self.dim_h = int(dim_h)
        self.dim_z = int(dim_z)
        self.num_groups = int(num_groups)
        self.bh = self.dim_h // self.num_groups
        self.bz = self.dim_z // self.num_groups
        self.target_window = int(
            target_window if target_window is not None else max(128, 2 * max(self.bh, self.bz))
        )
        self.fixed_beta = None if beta is None else float(beta)
        self.beta_min = float(beta_min)
        self.grad_scale_mode = grad_scale_mode
        self.process_group = process_group

        self.register_buffer("mu_h_buf", torch.zeros(self.num_groups, self.bh))
        self.register_buffer("mu_z_buf", torch.zeros(self.num_groups, self.bz))
        self.register_buffer("cov_h_buf", torch.zeros(self.num_groups, self.bh, self.bh))
        self.register_buffer("cov_z_buf", torch.zeros(self.num_groups, self.bz, self.bz))
        self.register_buffer("cov_hz_buf", torch.zeros(self.num_groups, self.bh, self.bz))
        self.register_buffer("weight_sum", torch.zeros((), dtype=torch.float32))
        self.register_buffer("effective_n_buf", torch.zeros((), dtype=torch.float32))

    @torch.no_grad()
    def reset_stats(self) -> None:
        self.mu_h_buf.zero_()
        self.mu_z_buf.zero_()
        self.cov_h_buf.zero_()
        self.cov_z_buf.zero_()
        self.cov_hz_buf.zero_()
        self.weight_sum.zero_()
        self.effective_n_buf.zero_()

    @torch.no_grad()
    def reindex_for_rotation(
        self,
        old_to_new_h: torch.Tensor,
        old_to_new_z: torch.Tensor,
        warmup_ratio: float = 0.25,
    ) -> None:
        """Preserve 1D means & marginal variances across permutation rotation; reset off-diagonals."""
        var_h = self.cov_h_buf.diagonal(dim1=-2, dim2=-1).reshape(-1).clamp_min(0.0)
        var_z = self.cov_z_buf.diagonal(dim1=-2, dim2=-1).reshape(-1).clamp_min(0.0)
        mu_h_flat = self.mu_h_buf.reshape(-1)[old_to_new_h]
        mu_z_flat = self.mu_z_buf.reshape(-1)[old_to_new_z]

        self.mu_h_buf.copy_(mu_h_flat.view(self.num_groups, self.bh))
        self.mu_z_buf.copy_(mu_z_flat.view(self.num_groups, self.bz))
        self.cov_h_buf.copy_(torch.diag_embed(var_h[old_to_new_h].view(self.num_groups, self.bh)))
        self.cov_z_buf.copy_(torch.diag_embed(var_z[old_to_new_z].view(self.num_groups, self.bz)))
        self.cov_hz_buf.zero_()
        self.weight_sum.mul_(float(warmup_ratio))
        self.effective_n_buf.mul_(float(warmup_ratio))

    def _st_scale(self, blended: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        if self.grad_scale_mode == "raw":
            return blended
        if self.grad_scale_mode == "exact":
            scale = (1.0 / alpha.clamp_min(1e-6)).detach()
        else:
            scale = (1.0 / alpha.clamp_min(1e-6).sqrt()).detach()
        det = blended.detach()
        return det + scale * (blended - det)

    def forward(
        self,
        h_flat: torch.Tensor,
        z_flat: torch.Tensor,
        *,
        update_state: bool = True,
        detach_z_for_cross: bool = True,
    ) -> dict[str, torch.Tensor]:
        h_g = h_flat.float().reshape(-1, self.num_groups, self.bh)
        z_g = z_flat.float().reshape(-1, self.num_groups, self.bz)

        # Pass 1: Global count & global means [G, b] (zero CPU-GPU sync!)
        n_local = torch.tensor(float(h_g.size(0)), device=h_g.device, dtype=torch.float32)
        n_global = _ddp_all_reduce_sum_nograd(n_local, self.process_group).clamp_min(2.0)

        sum_h = _ddp_all_reduce_sum_ste(h_g.sum(dim=0), self.process_group)
        sum_z = _ddp_all_reduce_sum_ste(z_g.sum(dim=0), self.process_group)
        mu_h_b = sum_h / n_global
        mu_z_b = sum_z / n_global

        # Pass 2: Center against detached global mean (exact: dS/dmu == 0, zero W^2 leak, zero cancellation!)
        hc = h_g - mu_h_b.detach().unsqueeze(0)
        zc = z_g - mu_z_b.detach().unsqueeze(0)
        zc_cross = zc.detach() if detach_z_for_cross else zc

        denom = (n_global - 1.0).clamp_min(1.0)
        cov_h_b = _ddp_all_reduce_sum_ste(torch.einsum("ngi,ngj->gij", hc, hc), self.process_group) / denom
        cov_z_b = _ddp_all_reduce_sum_ste(torch.einsum("ngi,ngj->gij", zc, zc), self.process_group) / denom
        cov_hz_b = _ddp_all_reduce_sum_ste(torch.einsum("ngi,ngj->gij", hc, zc_cross), self.process_group) / denom

        # Pure within-batch Bessel EMA (ZERO inter-step delta*delta^T -> immune to Temporal Mean-Drift!)
        if self.fixed_beta is not None:
            beta = torch.full((), max(min(self.fixed_beta, 1.0), 1e-6), device=h_g.device, dtype=torch.float32)
        else:
            beta = (n_global / float(self.target_window)).clamp(self.beta_min, 1.0)

        if self.training:
            prev_w = self.weight_sum.detach()
            new_w = (1.0 - beta) * prev_w + beta
            alpha = beta / new_w.clamp_min(1e-12)
            one_minus = 1.0 - alpha
            cur_eff_n = (1.0 - beta) * self.effective_n_buf.detach() + n_global

            mu_h_raw = one_minus * self.mu_h_buf.detach() + alpha * mu_h_b
            mu_z_raw = one_minus * self.mu_z_buf.detach() + alpha * mu_z_b
            cov_h_raw = one_minus * self.cov_h_buf.detach() + alpha * cov_h_b
            cov_z_raw = one_minus * self.cov_z_buf.detach() + alpha * cov_z_b
            cov_hz_raw = one_minus * self.cov_hz_buf.detach() + alpha * cov_hz_b
        else:
            alpha = torch.ones((), device=h_g.device, dtype=torch.float32)
            cur_eff_n = n_global
            mu_h_raw, mu_z_raw = mu_h_b, mu_z_b
            cov_h_raw, cov_z_raw, cov_hz_raw = cov_h_b, cov_z_b, cov_hz_b
            new_w = self.weight_sum.detach()

        mu_h = self._st_scale(mu_h_raw, alpha)
        mu_z = self._st_scale(mu_z_raw, alpha)
        cov_h = self._st_scale(cov_h_raw, alpha)
        cov_h = 0.5 * (cov_h + cov_h.mT)
        cov_z = self._st_scale(cov_z_raw, alpha)
        cov_z = 0.5 * (cov_z + cov_z.mT)
        cov_hz = self._st_scale(cov_hz_raw, alpha)

        energy_h = cov_h.diagonal(dim1=-2, dim2=-1).mean() + mu_h.square().mean()
        energy_z = cov_z.diagonal(dim1=-2, dim2=-1).mean() + mu_z.square().mean()

        if update_state and self.training:
            with torch.no_grad():
                self.mu_h_buf.copy_(mu_h_raw.detach())
                self.mu_z_buf.copy_(mu_z_raw.detach())
                self.cov_h_buf.copy_(0.5 * (cov_h_raw + cov_h_raw.mT).detach())
                self.cov_z_buf.copy_(0.5 * (cov_z_raw + cov_z_raw.mT).detach())
                self.cov_hz_buf.copy_(cov_hz_raw.detach())
                self.weight_sum.copy_(new_w.detach())
                self.effective_n_buf.copy_(cur_eff_n.detach())

        return {
            "mu_h": mu_h,
            "mu_z": mu_z,
            "cov_h": cov_h,
            "cov_z": cov_z,
            "cov_hz": cov_hz,
            "energy_h": energy_h,
            "energy_z": energy_z,
            "effective_n": cur_eff_n,
            "alpha": alpha,
        }


class BlockDiagonalStreamSADL(nn.Module):
    """Scalable StreamSADL for large backbones (D = 1024..4096, e.g. V-JEPA 2 / I-JEPA).

    Reduces compute from ``O(D^3)`` to ``O(G * (D/G)^3) = O(D^3 / G^2)`` (256x faster at G=16)
    and memory from ``O(D^2)`` to ``O(D^2 / G)`` while covering cross-block correlations via
    deterministic periodic random permutation (`step_permutation()`).

    100% ``torch.compile(fullgraph=True)`` compatible when `step_permutation()` is called
    between compiled steps.
    """

    def __init__(
        self,
        dim_h: int,
        dim_z: int,
        *,
        num_groups: int = 16,
        perm_period: int = 64,
        rot_warmup_ratio: float = 0.25,
        base_seed: int = 42,
        demand_weight: float = 0.2,
        supply_weight: float = 0.1,
        mean_lock_weight: float = 0.05,
        mean_lock_mode: str = "energy_ratio",
        demand_alpha: float = 0.5,
        ridge: float = 1e-3,
        snr: float = 9.0,
        delta: float = 1e-3,
        std_weight: float = 1.0,
        eps_std: float = 1e-4,
        target_window: int | None = 512,
        beta: float | None = None,
        grad_scale_mode: str = "exact",
        eps: float = 1e-8,
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        self.dim_h = int(dim_h)
        self.dim_z = int(dim_z)
        self.num_groups = int(num_groups)
        self.perm_period = int(perm_period)
        self.rot_warmup_ratio = float(rot_warmup_ratio)
        self.base_seed = int(base_seed)
        self.demand_weight = float(demand_weight)
        self.supply_weight = float(supply_weight)
        self.mean_lock_weight = float(mean_lock_weight)
        if mean_lock_mode not in {"energy_ratio", "log_energy", "hybrid"}:
            raise ValueError(f"Unknown mean_lock_mode: {mean_lock_mode!r}")
        self.mean_lock_mode = str(mean_lock_mode)
        self.demand_alpha = float(demand_alpha)
        self.ridge = float(ridge)
        self.snr = float(snr)
        self.delta = float(delta)
        self.std_weight = float(std_weight)
        self.eps_std = float(eps_std)
        self.eps = float(eps)

        self.moments = DistributedBlockJointMoments(
            dim_h=dim_h,
            dim_z=dim_z,
            num_groups=num_groups,
            target_window=target_window,
            beta=beta,
            grad_scale_mode=grad_scale_mode,
            process_group=process_group,
        )
        self.register_buffer("perm_h", torch.arange(self.dim_h, dtype=torch.long))
        self.register_buffer("perm_z", torch.arange(self.dim_z, dtype=torch.long))
        self._step_counter = 0
        self._rotation_id = 0

        kl_zero = 0.5 * (math.log((1.0 + self.delta) / self.delta) - 1.0 / (1.0 + self.delta))
        std_zero = (1.0 - math.sqrt(self.eps_std)) ** 2
        self._d_ref = kl_zero + self.std_weight * std_zero

    @torch.no_grad()
    def step_permutation(self, force: bool = False) -> bool:
        """Rotate block partition deterministically (identical across DDP ranks, 0 comm)."""
        self._step_counter += 1
        if not force and (self.perm_period <= 0 or (self._step_counter % self.perm_period) != 0):
            return False
        self._rotation_id += 1
        g = torch.Generator(device="cpu")
        g.manual_seed(self.base_seed + self._rotation_id * 10007)
        new_h = torch.randperm(self.dim_h, generator=g).to(self.perm_h.device)
        new_z = torch.randperm(self.dim_z, generator=g).to(self.perm_z.device)

        inv_old_h = torch.argsort(self.perm_h)
        inv_old_z = torch.argsort(self.perm_z)
        old_to_new_h = inv_old_h[new_h]
        old_to_new_z = inv_old_z[new_z]

        self.moments.reindex_for_rotation(old_to_new_h, old_to_new_z, warmup_ratio=self.rot_warmup_ratio)
        self.perm_h.copy_(new_h)
        self.perm_z.copy_(new_z)
        return True

    def forward(
        self, h: torch.Tensor, z: torch.Tensor, *, update_state: bool = True
    ) -> dict[str, torch.Tensor]:
        h_flat = h.reshape(-1, self.dim_h)
        z_flat = z.reshape(-1, self.dim_z)

        h_perm = h_flat.index_select(-1, self.perm_h)
        z_perm = z_flat.index_select(-1, self.perm_z)

        with torch.autocast(device_type=h_flat.device.type, enabled=False):
            stats = self.moments(h_perm, z_perm, update_state=update_state, detach_z_for_cross=True)
            cov_h, cov_z, cov_hz = stats["cov_h"], stats["cov_z"], stats["cov_hz"]
            mu_h, mu_z = stats["mu_h"], stats["mu_z"]

            # 1. Batched Spectral Demand across G blocks
            bz = cov_z.size(-1)
            eye_z = torch.eye(bz, device=cov_z.device, dtype=cov_z.dtype)
            s_mat = (0.5 * (cov_z + cov_z.mT) + self.delta * eye_z) / (1.0 + self.delta)
            ld_z = safe_spd_logdet_branchless(s_mat)
            kl_cov = (0.5 * (s_mat.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - float(bz) - ld_z) / float(bz)).mean()
            mean_term = 0.5 * mu_z.square().mean()
            std_vals = cov_z.diagonal(dim1=-2, dim2=-1).clamp_min(0.0).add(self.eps_std).sqrt()
            std_term = (std_vals - 1.0).square().mean()
            demand_loss = kl_cov + mean_term + self.std_weight * std_term

            # 2. Target Demand q
            with torch.no_grad():
                out_fe = (demand_loss.detach() / self._d_ref).clamp_min(0.0)
                ext_dem = (1.0 - out_fe).clamp(0.0, 1.0)
                z_rel = cov_z.detach() / stats["energy_z"].detach().clamp_min(self.eps)
                z_exc = (
                    safe_spd_logdet_branchless(eye_z + self.snr * z_rel + 1e-7 * eye_z).sum()
                    / (float(self.dim_z) * math.log1p(self.snr))
                ).clamp(0.0, 1.0)
                demand_q = (
                    ext_dem.pow(1.0 - self.demand_alpha) * z_exc.pow(self.demand_alpha)
                ).clamp(0.0, 1.0)
                dem_fe = -torch.log(demand_q + self.eps)

            # 3. Batched Encoder Supply k = min(h_exc, chan_cap)
            bh = cov_h.size(-1)
            eye_h = torch.eye(bh, device=cov_h.device, dtype=cov_h.dtype)
            h_rel = cov_h / stats["energy_h"].clamp_min(self.eps)
            h_exc = (
                safe_spd_logdet_branchless(eye_h + self.snr * h_rel + 1e-7 * eye_h).sum()
                / (float(self.dim_h) * math.log1p(self.snr))
            ).clamp(0.0, 1.0)

            scale_h = cov_h.diagonal(dim1=-2, dim2=-1).mean(dim=-1).detach().clamp_min(self.eps)[..., None, None]
            scale_z = cov_z.diagonal(dim1=-2, dim2=-1).mean(dim=-1).detach().clamp_min(self.eps)[..., None, None]
            ch_norm = 0.5 * (cov_h + cov_h.mT) / scale_h + (self.ridge + 1e-7) * eye_h
            cz_reg = (0.5 * (cov_z + cov_z.mT) + (self.ridge * scale_z + 1e-7) * eye_z).detach()
            lz, _ = torch.linalg.cholesky_ex(cz_reg, check_errors=False)
            u = torch.linalg.solve_triangular(lz, cov_hz.mT, upper=False)
            q_norm = 0.5 * ((u.mT @ u) / scale_h + ((u.mT @ u) / scale_h).mT)
            ld_diff = (safe_spd_logdet_branchless(ch_norm + self.snr * q_norm) - safe_spd_logdet_branchless(ch_norm)).sum()
            chan_cap = (ld_diff / (float(self.num_groups * min(bh, bz)) * math.log1p(self.snr))).clamp(0.0, 1.0)

            supply_k = torch.minimum(h_exc, chan_cap)
            supply_gap = F.relu(-torch.log(supply_k + self.eps) - dem_fe)

            # 4. Upstream Mean Lock (matches StreamSADL mean_lock_mode identically)
            h_mean_energy = mu_h.square().mean()
            if self.mean_lock_mode == "energy_ratio":
                h_var_energy = cov_h.diagonal(dim1=-2, dim2=-1).mean().clamp_min(0.0)
                mean_lock_loss = h_mean_energy / (h_var_energy + h_mean_energy + 1e-4)
            elif self.mean_lock_mode == "log_energy":
                mean_lock_loss = 0.5 * torch.log1p(h_mean_energy)
            else:
                h_var_energy = cov_h.diagonal(dim1=-2, dim2=-1).mean().clamp_min(0.0)
                mean_lock_loss = 0.5 * (h_mean_energy / (h_var_energy + h_mean_energy + 1e-4)) + 0.5 * torch.log1p(h_mean_energy)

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
            "effective_n": stats["effective_n"].detach(),
        }
