"""BatchNorm-free GaugeLockedProjector and dropout-invariant supply utilities."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator
import torch
from torch import nn
import torch.nn.functional as F


class RMSNormNoAffine(nn.Module):
    """Parameter-free RMS normalization: zero batch statistics, zero affine collapse."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms


class BoundedLayerNorm(nn.Module):
    """LayerNorm with bounded affine scale to prevent affine-shrinkage stalling (SADL#16)."""

    def __init__(self, dim: int, min_scale: float = 0.5, max_scale: float = 2.0, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.eps = float(eps)
        self.raw_weight = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.layer_norm(x, (self.dim,), eps=self.eps)
        # Map raw_weight smoothly into [min_scale, max_scale], centered near 1.0
        scale = self.min_scale + (self.max_scale - self.min_scale) * torch.sigmoid(self.raw_weight)
        return normed * scale + self.bias


class GaugeLockedProjector(nn.Module):
    """BatchNorm-free JEPA projector immune to ``INTACT#19`` running_mean drift.

    Key design properties:
      - Zero ``BatchNorm1d`` layers -> **zero train/eval statistic mismatch** (deterministic
        at checkpoint save time without post-hoc BN recalibration).
      - Bias-free pre-normalization linear layer + parameter-free ``RMSNormNoAffine`` eliminates
        the hidden null-space mean drift of ``Linear -> BatchNorm1d`` projectors.
      - Paired with ``StreamSADL``, cross-sample gauge anchoring is supplied explicitly via
        streaming moments rather than brittle batch statistics.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        out_dim: int | None = None,
        *,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        out_dim = int(out_dim if out_dim is not None else in_dim)
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = out_dim

        act: nn.Module = nn.GELU() if activation == "gelu" else nn.SiLU()
        # Bias-free pre-norm linear prevents arbitrary hidden mean drift
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim, bias=False)
        self.norm1 = RMSNormNoAffine()
        self.act = act
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim, bias=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.fc1(h)
        x = self.norm1(x)
        x = self.act(x)
        return self.fc2(x)


class SyncedChannelNormProjector(nn.Module):
    """Per-channel running-stat projector with ZERO train/eval mismatch (``INTACT#19`` immune).

    Combines per-channel equalization (critical for fixed-camera static-background scenes
    where moving-object channels have smaller initial variance than background channels)
    with **identical** normalization in ``.train()`` and ``.eval()``: both modes normalize
    using the stored ``(running_mean, running_var)`` buffers rather than switching between
    batch statistics and lagging EMA buffers at checkpoint save time.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        out_dim: int | None = None,
        *,
        momentum: float = 0.2,
        eps: float = 1e-3,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        out_dim = int(out_dim if out_dim is not None else in_dim)
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = out_dim
        self.momentum = float(momentum)
        self.eps = float(eps)

        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim, bias=False)
        self.act: nn.Module = nn.GELU() if activation == "gelu" else nn.SiLU()
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim, bias=True)
        self.register_buffer("running_mean", torch.zeros(self.hidden_dim, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(self.hidden_dim, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = self.fc1(h)
        if self.training:
            with torch.no_grad():
                u_flat = u.detach().float().reshape(-1, u.size(-1))
                bm = u_flat.mean(dim=0)
                bv = u_flat.var(dim=0, unbiased=False) if u_flat.size(0) > 1 else torch.ones_like(bm)
                if not bool(self.initialized.item()):
                    self.running_mean.copy_(bm)
                    self.running_var.copy_(bv)
                    self.initialized.fill_(True)
                else:
                    self.running_mean.mul_(1.0 - self.momentum).add_(bm, alpha=self.momentum)
                    self.running_var.mul_(1.0 - self.momentum).add_(bv, alpha=self.momentum)
        rm = self.running_mean.to(u.dtype)
        rv = self.running_var.to(u.dtype)
        u_norm = (u - rm) / torch.sqrt(rv + self.eps)
        return self.fc2(self.act(u_norm))


class StandardBNProjector(nn.Module):
    """Classic INTACT/LeWM-style ``Linear -> BatchNorm1d -> GELU -> Linear`` projector (baseline)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        out_dim: int | None = None,
        *,
        momentum: float = 0.1,
    ) -> None:
        super().__init__()
        out_dim = int(out_dim if out_dim is not None else in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.bn = nn.BatchNorm1d(hidden_dim, momentum=momentum)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim, bias=True)
        self.last_pre_bn: torch.Tensor | None = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        orig_shape = h.shape
        x = h.reshape(-1, orig_shape[-1])
        u = self.fc1(x)
        self.last_pre_bn = u.detach()
        u = self.bn(u)
        z = self.fc2(self.act(u))
        return z.reshape(*orig_shape[:-1], -1)


@contextmanager
def no_dropout(module: nn.Module) -> Iterator[None]:
    """Temporarily disable all Dropout modules inside ``module`` without touching BatchNorm/eval mode.

    Eliminates the ``SADL#16`` dropout capacity illusion where ``.train()`` dropout noise
    artificially inflates supply ``k`` while the deterministic ``.eval()`` manifold collapses.
    """
    saved: list[tuple[nn.Module, bool]] = []
    for sub in module.modules():
        if isinstance(sub, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            saved.append((sub, sub.training))
            sub.training = False
    try:
        yield
    finally:
        for sub, was_training in saved:
            sub.training = was_training
