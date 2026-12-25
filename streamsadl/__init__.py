"""StreamSADL: Gauge-Locked, Dropout-Invariant & Streaming-Covariance JEPA Regularization."""

from .streaming_stats import StreamingJointMoments
from .regularizers import (
    StreamSADL,
    StreamSpectralDemand,
    VanillaSADL,
    VISRegularizer,
    SIGRegBaseline,
    relative_excitation_capacity,
    sylvester_canonical_capacity,
    schur_canonical_capacity,
)
from .projector import (
    GaugeLockedProjector,
    SyncedChannelNormProjector,
    StandardBNProjector,
    RMSNormNoAffine,
    BoundedLayerNorm,
    no_dropout,
)
from .online_adapter import (
    LoRALinear,
    AnchorReplayBuffer,
    inject_lora,
    adapter_parameters,
    adapter_trust_penalty,
)
from .xray import (
    JEPAXRayProfiler,
    XRaySnapshot,
    compute_rankme,
    compute_dead_dims_pct,
    compute_effective_rank_gated,
    compute_bn_mean_drift_sd,
)
from .scaling import (
    safe_spd_logdet_branchless,
    DistributedBlockJointMoments,
    BlockDiagonalStreamSADL,
)
from .audit import (
    audit_checkpoint,
    diff_checkpoints,
    analyze_action_span,
    render_audit_html,
    load_safetensors_pure,
)

__all__ = [
    "StreamingJointMoments",
    "StreamSADL",
    "StreamSpectralDemand",
    "VanillaSADL",
    "VISRegularizer",
    "SIGRegBaseline",
    "relative_excitation_capacity",
    "sylvester_canonical_capacity",
    "schur_canonical_capacity",
    "GaugeLockedProjector",
    "SyncedChannelNormProjector",
    "StandardBNProjector",
    "RMSNormNoAffine",
    "BoundedLayerNorm",
    "no_dropout",
    "LoRALinear",
    "AnchorReplayBuffer",
    "inject_lora",
    "adapter_parameters",
    "adapter_trust_penalty",
    "JEPAXRayProfiler",
    "XRaySnapshot",
    "compute_rankme",
    "compute_dead_dims_pct",
    "compute_effective_rank_gated",
    "compute_bn_mean_drift_sd",
    "safe_spd_logdet_branchless",
    "DistributedBlockJointMoments",
    "BlockDiagonalStreamSADL",
    "audit_checkpoint",
    "diff_checkpoints",
    "analyze_action_span",
    "render_audit_html",
    "load_safetensors_pure",
]
