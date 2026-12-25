"""Plasticity-Gated LoRA Adapter and Anchor-Protected Online Continual JEPA."""

from __future__ import annotations

import math
from typing import Iterable
import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-rank fast-weight adapter wrapping a frozen base ``nn.Linear``.

    Keeps pretrained base weights ``W_0`` frozen while exposing tiny low-rank residual
    ``(alpha / r) * B @ A`` for online test-time / continual adaptation without
    catastrophic overwriting of base representations.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)

        for p in self.base.parameters():
            p.requires_grad_(False)

        in_f = base.in_features
        out_f = base.out_features
        device = base.weight.device
        dtype = base.weight.dtype

        self.lora_a = nn.Parameter(torch.empty(rank, in_f, device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device=device, dtype=dtype))
        self.lora_bias = nn.Parameter(torch.zeros(out_f, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale + self.lora_bias
        return base_out + delta

    def adapter_l2_norm(self) -> torch.Tensor:
        return (self.lora_a.square().mean() + self.lora_b.square().mean() + self.lora_bias.square().mean()) / 3.0


def inject_lora(
    module: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    min_dim: int = 16,
    skip_names: Iterable[str] = (),
) -> list[LoRALinear]:
    """Replace eligible ``nn.Linear`` submodules with ``LoRALinear`` adapters in-place."""
    skip_set = set(skip_names)
    replaced: list[LoRALinear] = []

    def _recurse(parent: nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if full in skip_set or name in skip_set:
                continue
            if isinstance(child, nn.Linear):
                if min(child.in_features, child.out_features) >= min_dim:
                    wrapped = LoRALinear(child, rank=rank, alpha=alpha)
                    setattr(parent, name, wrapped)
                    replaced.append(wrapped)
            elif not isinstance(child, LoRALinear):
                _recurse(child, full)

    _recurse(module)
    return replaced


def adapter_parameters(module: nn.Module) -> list[nn.Parameter]:
    """Collect only trainable LoRA adapter parameters."""
    params: list[nn.Parameter] = []
    for sub in module.modules():
        if isinstance(sub, LoRALinear):
            params.extend([sub.lora_a, sub.lora_b, sub.lora_bias])
    return params


def adapter_trust_penalty(module: nn.Module) -> torch.Tensor:
    """Elastic L2 trust-region penalty on LoRA adapters to bound drift."""
    norms = [sub.adapter_l2_norm() for sub in module.modules() if isinstance(sub, LoRALinear)]
    if not norms:
        return torch.tensor(0.0)
    return torch.stack(norms).mean()


class AnchorReplayBuffer:
    """Compact fixed-size anchor buffer storing base-domain transitions & reference latents.

    Used during online continual JEPA adaptation:
      - Anchors ``||z_current(obs_anchor) - z_ref_anchor||^2`` to preserve base-domain
        geometry so adapting encoder LoRA to a shifted domain (Env B) does not erase
        the base representation manifold (Env A).
      - Replays base-domain dynamics transitions alongside online shifted batches.
    """

    def __init__(
        self,
        obs_t: torch.Tensor,
        action: torch.Tensor,
        obs_next: torch.Tensor,
        z_t_ref: torch.Tensor,
        z_next_ref: torch.Tensor,
    ) -> None:
        self.obs_t = obs_t.detach().clone()
        self.action = action.detach().clone()
        self.obs_next = obs_next.detach().clone()
        self.z_t_ref = z_t_ref.detach().clone()
        self.z_next_ref = z_next_ref.detach().clone()

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        n = self.obs_t.size(0)
        idx = torch.randint(0, n, (min(batch_size, n),))
        return {
            "obs_t": self.obs_t[idx].to(device),
            "action": self.action[idx].to(device),
            "obs_next": self.obs_next[idx].to(device),
            "z_t_ref": self.z_t_ref[idx].to(device),
            "z_next_ref": self.z_next_ref[idx].to(device),
        }
