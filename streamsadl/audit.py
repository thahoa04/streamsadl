"""JEPA X-Ray Checkpoint, Normalizer & Action-Span Audit Engine (v0.3.0).

Zero-bloat diagnostic engine unifying four documented World-Model / Robotics failure modes:
  1. ``INTACT#19`` — Pre-BN ``running_mean`` lag & static/dynamic BatchNorm drift.
  2. ``SADL#16``   — LayerNorm affine shrinkage & ``.train()`` vs ``.eval()`` dropout capacity illusion.
  3. Amplitude-Gated Effective Rank — blocking scale-invariant ``RankMe`` noise-floor false positives.
  4. ``LeRobot#5082`` — Fine-tuned VLA / world-model action amplitude collapse, OOD drift,
     normalizer degeneracy, and side-by-side healthy-vs-collapsed checkpoint regression diffing.

Supports PyTorch (``.pt``/``.pth``/``.ckpt``), HuggingFace/LeRobot ``pretrained_model/`` folders
(with a built-in zero-dependency ``.safetensors`` binary reader), and activation / action arrays.
"""

from __future__ import annotations

import html
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .regularizers import relative_excitation_capacity
from .xray import (
    compute_bn_mean_drift_sd,
    compute_effective_rank_gated,
    compute_rankme,
)


# ---------------------------------------------------------------------------
# 1. Zero-Dependency Loaders (.pt / .safetensors / HF-LeRobot dir / arrays)
# ---------------------------------------------------------------------------

_SAFETENSORS_DTYPES: dict[str, tuple[np.dtype, int]] = {
    "F64": (np.dtype("<f8"), 8),
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("<i1"), 1),
    "U8": (np.dtype("<u1"), 1),
    "BOOL": (np.dtype("?"), 1),
}


def load_safetensors_pure(path: Path) -> dict[str, torch.Tensor]:
    """Read a HuggingFace ``.safetensors`` file without requiring the ``safetensors`` package."""
    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        tensors: dict[str, torch.Tensor] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype_str = meta["dtype"]
            shape = tuple(int(s) for s in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            f.seek(data_start + start)
            raw = f.read(end - start)
            if dtype_str == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
                f32 = (u16 << 16).view(np.float32).reshape(shape).copy()
                tensors[name] = torch.from_numpy(f32)
            elif dtype_str in _SAFETENSORS_DTYPES:
                np_dt, _ = _SAFETENSORS_DTYPES[dtype_str]
                arr = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
                tensors[name] = torch.from_numpy(arr)
            else:
                # Skip exotic quantized dtypes gracefully
                continue
    return tensors


def _unwrap_state_dict(obj: Any) -> dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "ema_model", "network"):
            if key in obj and isinstance(obj[key], dict):
                inner = obj[key]
                if any(torch.is_tensor(v) for v in inner.values()):
                    return {k: v.detach().cpu() for k, v in inner.items() if torch.is_tensor(v)}
        if any(torch.is_tensor(v) for v in obj.values()):
            return {k: v.detach().cpu() for k, v in obj.items() if torch.is_tensor(v)}
    return {}


def load_checkpoint_bundle(path: str | Path) -> dict[str, Any]:
    """Load tensors, JSON configs, and normalizer stats from a checkpoint file or model directory."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path not found: {p}")

    tensors: dict[str, torch.Tensor] = {}
    configs: dict[str, Any] = {}
    stats_json: dict[str, Any] = {}
    sources: list[str] = []

    if p.is_file():
        sources.append(p.name)
        if p.suffix == ".safetensors":
            tensors.update(load_safetensors_pure(p))
        elif p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if "stats" in p.name.lower() or _looks_like_stats_dict(data):
                stats_json[p.name] = data
            else:
                configs[p.name] = data
        else:
            obj = torch.load(p, map_location="cpu", weights_only=False)
            tensors.update(_unwrap_state_dict(obj))
            if isinstance(obj, dict):
                for cfg_key in ("config", "hparams", "hyper_parameters"):
                    if cfg_key in obj and isinstance(obj[cfg_key], dict):
                        configs[cfg_key] = obj[cfg_key]
    else:
        for st_file in sorted(p.glob("*.safetensors")):
            sources.append(st_file.name)
            tensors.update(load_safetensors_pure(st_file))
        for pt_file in sorted(list(p.glob("*.pt")) + list(p.glob("*.pth")) + list(p.glob("*.ckpt"))):
            sources.append(pt_file.name)
            obj = torch.load(pt_file, map_location="cpu", weights_only=False)
            tensors.update(_unwrap_state_dict(obj))
        for js_file in sorted(p.glob("*.json")):
            if js_file.name.endswith("index.json"):
                continue
            try:
                data = json.loads(js_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            sources.append(js_file.name)
            if isinstance(data, dict):
                if "stats" in js_file.name.lower() or _looks_like_stats_dict(data):
                    stats_json[js_file.name] = data
                else:
                    configs[js_file.name] = data

    return {
        "path": str(p),
        "sources": sources,
        "tensors": tensors,
        "configs": configs,
        "stats_json": stats_json,
    }


def _looks_like_stats_dict(d: Any) -> bool:
    if not isinstance(d, dict):
        return False
    for v in d.values():
        if isinstance(v, dict) and any(k in v for k in ("mean", "std", "min", "max", "q01", "q99")):
            return True
    return False


def load_array_file(path: str | Path) -> np.ndarray:
    """Load a 1D/2D/3D numeric array from ``.npy``, ``.npz``, ``.pt``, or ``.json``."""
    p = Path(path).expanduser().resolve()
    if p.suffix == ".npy":
        return np.asarray(np.load(p), dtype=np.float64)
    if p.suffix == ".npz":
        z = np.load(p)
        key = list(z.keys())[0]
        return np.asarray(z[key], dtype=np.float64)
    if p.suffix in {".pt", ".pth"}:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if torch.is_tensor(obj):
            return obj.detach().cpu().double().numpy()
        if isinstance(obj, dict):
            for k in ("actions", "action", "pred", "demo", "data"):
                if k in obj and torch.is_tensor(obj[k]):
                    return obj[k].detach().cpu().double().numpy()
        raise ValueError(f"Could not find tensor in {p}")
    if p.suffix == ".json":
        return np.asarray(json.loads(p.read_text(encoding="utf-8")), dtype=np.float64)
    raise ValueError(f"Unsupported array format: {p.suffix}")


def load_activations_file(path: str | Path) -> dict[str, torch.Tensor]:
    """Load activation dict (``h``, ``z``, optional ``z_eval``, ``pre_bn``) from ``.pt`` or ``.npz``."""
    p = Path(path).expanduser().resolve()
    if p.suffix == ".npz":
        data = np.load(p)
        return {k: torch.from_numpy(np.asarray(data[k], dtype=np.float32)) for k in data.files}
    obj = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise ValueError(f"Activations file must contain a dict of tensors: {p}")
    return {k: v.detach().cpu().float() for k, v in obj.items() if torch.is_tensor(v)}


# ---------------------------------------------------------------------------
# 2. Core Diagnostic Analyzers
# ---------------------------------------------------------------------------

def _weight_effective_rank(mat: torch.Tensor) -> float:
    w = mat.float()
    if w.ndim > 2:
        w = w.reshape(w.size(0), -1)
    if min(w.shape) < 2:
        return float(min(w.shape))
    # Limit huge matrices cleanly via random sketch if > 2048 to keep CLI sub-second
    if max(w.shape) > 2048:
        g = torch.Generator().manual_seed(0)
        if w.size(0) > 2048:
            w = w[torch.randperm(w.size(0), generator=g)[:2048]]
        if w.size(1) > 2048:
            w = w[:, torch.randperm(w.size(1), generator=g)[:2048]]
    svals = torch.linalg.svdvals(w)
    tot = float(svals.sum().item())
    if tot <= 1e-12:
        return 0.0
    p = (svals / tot).clamp_min(1e-12)
    return float(math.exp(-(p * p.log()).sum().item()))


def _extract_normalizer_entries(
    tensors: dict[str, torch.Tensor], stats_json: dict[str, Any]
) -> dict[str, dict[str, np.ndarray]]:
    """Extract per-feature normalizer stats (mean/std/min/max/q01/q99) from tensors & JSON."""
    entries: dict[str, dict[str, np.ndarray]] = {}

    # 1. From checkpoint tensors (e.g. LeRobot normalize_inputs.buffer_action.mean / std)
    stat_suffixes = ("mean", "std", "min", "max", "q01", "q99")
    for k, v in tensors.items():
        kl = k.lower()
        if not any(tok in kl for tok in ("normaliz", "unnormaliz", "stats", "buffer_")):
            continue
        parts = k.split(".")
        if parts[-1].lower() in stat_suffixes and v.numel() <= 4096:
            prefix = ".".join(parts[:-1])
            entries.setdefault(prefix, {})[parts[-1].lower()] = v.detach().cpu().float().reshape(-1).numpy()

    # 2. From JSON stats files (e.g. stats.json -> {"action": {"mean": [...], "std": [...]}})
    for fname, d in stats_json.items():
        if not isinstance(d, dict):
            continue
        for feat, val in d.items():
            if isinstance(val, dict) and any(s in val for s in stat_suffixes):
                key = f"{fname}:{feat}"
                for s in stat_suffixes:
                    if s in val and isinstance(val[s], (list, int, float)):
                        entries.setdefault(key, {})[s] = np.asarray(val[s], dtype=np.float64).reshape(-1)
    return entries


def analyze_action_span(
    demo_actions: np.ndarray,
    eval_actions: np.ndarray,
    *,
    collapse_ratio_threshold: float = 0.35,
    ood_drift_threshold: float = 0.25,
    dof_names: list[str] | None = None,
) -> dict[str, Any]:
    """Quantify Action Amplitude Collapse & OOD Drift (directly targeting ``LeRobot#5082``)."""
    demo = np.asarray(demo_actions, dtype=np.float64)
    pred = np.asarray(eval_actions, dtype=np.float64)
    if demo.ndim == 1:
        demo = demo[:, None]
    if pred.ndim == 1:
        pred = pred[:, None]
    demo = demo.reshape(-1, demo.shape[-1])
    pred = pred.reshape(-1, pred.shape[-1])
    if demo.shape[-1] != pred.shape[-1]:
        raise ValueError(f"Action DOF mismatch: demo={demo.shape[-1]} vs eval={pred.shape[-1]}")

    n_dof = demo.shape[-1]
    rows: list[dict[str, Any]] = []
    collapsed_dofs: list[str] = []
    drifted_dofs: list[str] = []

    for j in range(n_dof):
        name = dof_names[j] if (dof_names and j < len(dof_names)) else f"dof_{j}"
        d_min, d_max = float(np.min(demo[:, j])), float(np.max(demo[:, j]))
        p_min, p_max = float(np.min(pred[:, j])), float(np.max(pred[:, j]))
        d_span = max(d_max - d_min, 1e-8)
        p_span = max(p_max - p_min, 0.0)
        d_std = float(np.std(demo[:, j]))
        p_std = float(np.std(pred[:, j]))
        span_ratio = p_span / d_span
        std_ratio = p_std / max(d_std, 1e-8)
        # How far predicted rollout drifts outside [demo_min, demo_max], normalized by demo_span
        low_exc = max(0.0, d_min - p_min)
        high_exc = max(0.0, p_max - d_max)
        ood_drift_frac = max(low_exc, high_exc) / d_span

        is_collapsed = (d_span > 1e-4) and (span_ratio < collapse_ratio_threshold)
        is_drifted = (d_span > 1e-4) and (ood_drift_frac > ood_drift_threshold)
        if is_collapsed:
            collapsed_dofs.append(name)
        if is_drifted:
            drifted_dofs.append(name)

        rows.append(
            {
                "dof": name,
                "demo_min": round(d_min, 4),
                "demo_max": round(d_max, 4),
                "demo_span": round(d_span, 4),
                "pred_min": round(p_min, 4),
                "pred_max": round(p_max, 4),
                "pred_span": round(p_span, 4),
                "span_ratio": round(span_ratio, 4),
                "std_ratio": round(std_ratio, 4),
                "ood_drift_frac": round(ood_drift_frac, 4),
                "collapsed": is_collapsed,
                "drifted": is_drifted,
            }
        )

    return {
        "n_dof": n_dof,
        "demo_samples": int(demo.shape[0]),
        "eval_samples": int(pred.shape[0]),
        "min_span_ratio": round(min(r["span_ratio"] for r in rows), 4),
        "max_ood_drift_frac": round(max(r["ood_drift_frac"] for r in rows), 4),
        "collapsed_dofs": collapsed_dofs,
        "drifted_dofs": drifted_dofs,
        "per_dof": rows,
    }


def _make_alert(severity: str, code: str, message: str, recommendation: str) -> dict[str, str]:
    return {
        "severity": severity,  # CRITICAL | WARN | INFO
        "code": code,
        "message": message,
        "recommendation": recommendation,
    }


def audit_checkpoint(
    path: str | Path,
    *,
    activations_path: str | Path | None = None,
    demo_actions_path: str | Path | None = None,
    eval_actions_path: str | Path | None = None,
    dof_names: list[str] | None = None,
    bn_drift_threshold_sd: float = 0.5,
    dropout_gap_threshold: float = 0.15,
    action_span_threshold: float = 0.35,
) -> dict[str, Any]:
    """Run complete JEPA / Robotics checkpoint & telemetry diagnostic audit."""
    bundle = load_checkpoint_bundle(path)
    tensors: dict[str, torch.Tensor] = bundle["tensors"]
    alerts: list[dict[str, str]] = []

    # 1. NaN / Inf & Weight Rank Audit
    nan_keys: list[str] = []
    head_weights: list[dict[str, Any]] = []
    total_params = 0
    for k, t in tensors.items():
        total_params += int(t.numel())
        if t.is_floating_point():
            if not bool(torch.isfinite(t).all().item()):
                nan_keys.append(k)
            kl = k.lower()
            if t.ndim == 2 and min(t.shape) >= 4 and any(
                tok in kl for tok in ("proj", "head", "actor", "action", "pred", "fc", "out")
            ):
                row_norms = t.float().norm(dim=1)
                dead_rows_pct = float((row_norms < 1e-4).float().mean().item() * 100.0)
                eff_rank = _weight_effective_rank(t)
                max_rank = min(t.shape)
                rank_frac = eff_rank / float(max_rank)
                head_weights.append(
                    {
                        "name": k,
                        "shape": list(t.shape),
                        "eff_rank": round(eff_rank, 2),
                        "max_rank": max_rank,
                        "rank_frac": round(rank_frac, 3),
                        "dead_rows_pct": round(dead_rows_pct, 2),
                        "weight_rms": round(float(t.float().square().mean().sqrt().item()), 5),
                    }
                )
                if dead_rows_pct >= 25.0:
                    alerts.append(
                        _make_alert(
                            "WARN",
                            "DEAD_HEAD_NEURONS",
                            f"{k} has {dead_rows_pct:.1f}% near-zero output rows (norm < 1e-4).",
                            "Check learning rate, weight decay, or dead ReLU/projector collapse.",
                        )
                    )

    if nan_keys:
        alerts.append(
            _make_alert(
                "CRITICAL",
                "NAN_OR_INF_WEIGHTS",
                f"Found NaN/Inf in {len(nan_keys)} tensors (e.g. {nan_keys[:3]}).",
                "Abort deployment immediately; check AMP GradScaler and eps_std >= 1e-4.",
            )
        )

    # 2. BatchNorm Audit (INTACT#19)
    bn_layers: list[dict[str, Any]] = []
    for k, rm in tensors.items():
        if not k.endswith(".running_mean"):
            continue
        prefix = k[: -len(".running_mean")]
        rv = tensors.get(f"{prefix}.running_var")
        if rv is None:
            continue
        nbt = tensors.get(f"{prefix}.num_batches_tracked")
        rm_f = rm.float().reshape(-1)
        rv_f = rv.float().reshape(-1)
        zero_var_pct = float((rv_f < 1e-4).float().mean().item() * 100.0)
        mean_to_std = float((rm_f.abs() / rv_f.clamp_min(1e-6).sqrt()).median().item())
        rec = {
            "layer": prefix,
            "channels": int(rm_f.numel()),
            "running_mean_rms": round(float(rm_f.square().mean().sqrt().item()), 5),
            "running_var_median": round(float(rv_f.median().item()), 5),
            "running_var_min": round(float(rv_f.min().item()), 6),
            "zero_var_pct": round(zero_var_pct, 2),
            "static_mean_to_std_median": round(mean_to_std, 3),
            "num_batches_tracked": int(nbt.item()) if (nbt is not None and nbt.numel() == 1) else None,
        }
        bn_layers.append(rec)
        if zero_var_pct >= 10.0:
            alerts.append(
                _make_alert(
                    "CRITICAL",
                    "BN_COLLAPSED_VARIANCE",
                    f"BatchNorm {prefix} has {zero_var_pct:.1f}% channels with running_var < 1e-4.",
                    "Replace BatchNorm1d with GaugeLockedProjector or SyncedChannelNormProjector.",
                )
            )
        elif mean_to_std >= 3.0:
            alerts.append(
                _make_alert(
                    "WARN",
                    "BN_HIGH_OFFSET_RISK",
                    f"BatchNorm {prefix} has high static |running_mean|/std = {mean_to_std:.2f} SD (INTACT#19 drift risk).",
                    "Verify live pre-BN activations with --activations or switch to BatchNorm-free GaugeLockedProjector.",
                )
            )

    # 3. LayerNorm Affine Shrinkage Audit (SADL#16)
    ln_layers: list[dict[str, Any]] = []
    for k, w in tensors.items():
        if not k.endswith(".weight") or w.ndim != 1:
            continue
        prefix = k[: -len(".weight")]
        if f"{prefix}.running_mean" in tensors:
            continue  # BatchNorm, already audited above
        kl = prefix.lower()
        if any(tok in kl for tok in ("norm", "ln", "layernorm")):
            wf = w.float().abs()
            med_g = float(wf.median().item())
            min_g = float(wf.min().item())
            ln_layers.append(
                {
                    "layer": prefix,
                    "dim": int(wf.numel()),
                    "gamma_median": round(med_g, 4),
                    "gamma_min": round(min_g, 4),
                    "gamma_max": round(float(wf.max().item()), 4),
                }
            )
            if med_g < 0.35 or min_g < 0.10:
                alerts.append(
                    _make_alert(
                        "WARN",
                        "LN_AFFINE_SHRINKAGE",
                        f"LayerNorm {prefix} shows affine scale shrinkage (median={med_g:.3f}, min={min_g:.3f} — SADL#16).",
                        "Use BoundedLayerNorm(min_scale=0.5, max_scale=2.0) or affine-free RMSNormNoAffine.",
                    )
                )

    # 4. Normalizer Stats Audit (LeRobot / VLA)
    norm_entries = _extract_normalizer_entries(tensors, bundle["stats_json"])
    normalizer_report: list[dict[str, Any]] = []
    for name, fields in norm_entries.items():
        row: dict[str, Any] = {"name": name, "fields": sorted(fields.keys())}
        degenerate = False
        if "std" in fields:
            std_min = float(np.min(fields["std"]))
            row["std_min"] = round(std_min, 6)
            row["std_max"] = round(float(np.max(fields["std"])), 6)
            if std_min < 1e-3:
                degenerate = True
        if "min" in fields and "max" in fields:
            span = fields["max"] - fields["min"]
            span_min = float(np.min(span))
            row["span_min"] = round(span_min, 6)
            row["span_max"] = round(float(np.max(span)), 6)
            if span_min < 1e-3:
                degenerate = True
        row["degenerate"] = degenerate
        normalizer_report.append(row)
        if degenerate:
            alerts.append(
                _make_alert(
                    "CRITICAL",
                    "NORMALIZER_DEGENERACY",
                    f"Normalizer '{name}' contains near-zero std/span (< 1e-3), risking exploding or collapsed actions.",
                    "Inspect dataset stats for constant/stuck DOFs and verify normalization mode before fine-tuning.",
                )
            )

    # 5. Optional Action Span & OOD Drift Audit (LeRobot#5082)
    action_report: dict[str, Any] | None = None
    if demo_actions_path is not None and eval_actions_path is not None:
        demo_arr = load_array_file(demo_actions_path)
        eval_arr = load_array_file(eval_actions_path)
        action_report = analyze_action_span(
            demo_arr,
            eval_arr,
            collapse_ratio_threshold=action_span_threshold,
            dof_names=dof_names,
        )
        if action_report["collapsed_dofs"]:
            alerts.append(
                _make_alert(
                    "CRITICAL",
                    "ACTION_AMPLITUDE_COLLAPSE",
                    f"Action amplitude collapsed on {len(action_report['collapsed_dofs'])}/{action_report['n_dof']} DOFs "
                    f"({', '.join(action_report['collapsed_dofs'])}; min span_ratio={action_report['min_span_ratio']:.2f} < {action_span_threshold}).",
                    "Check action normalizer mismatch, small-dataset overfitting, or multimodal mean-averaging collapse (LeRobot#5082).",
                )
            )
        if action_report["drifted_dofs"]:
            alerts.append(
                _make_alert(
                    "WARN",
                    "ACTION_OOD_DRIFT",
                    f"Predicted actions drift outside demo range on {', '.join(action_report['drifted_dofs'])} "
                    f"(max drift={action_report['max_ood_drift_frac']*100:.1f}% of demo span).",
                    "Run `jepa-xray diff` against a healthy checkpoint to isolate normalizer/encoder shift.",
                )
            )

    # 6. Optional Live Activations Audit (Amplitude-Gated RankMe + INTACT#19 + SADL#16)
    act_report: dict[str, Any] | None = None
    if activations_path is not None:
        acts = load_activations_file(activations_path)
        act_report = {}
        if "h" in acts:
            gh = compute_effective_rank_gated(acts["h"])
            act_report["h"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in gh.items()}
            if not gh["amplitude_valid"]:
                alerts.append(
                    _make_alert(
                        "CRITICAL",
                        "AMPLITUDE_COLLAPSE",
                        f"Encoder H amplitude collapsed (dead={gh['dead_pct']:.1f}%, mean_std={gh['mean_std']:.2e}; raw RankMe={gh['raw_rankme']:.1f} is INVALID noise floor!).",
                        "Use fixed delta=1e-3 (delta_max<=0.05) and verify StreamSpectralDemand weight vs prediction loss.",
                    )
                )
        if "z" in acts:
            gz = compute_effective_rank_gated(acts["z"])
            act_report["z"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in gz.items()}
            if not gz["amplitude_valid"]:
                alerts.append(
                    _make_alert(
                        "CRITICAL",
                        "AMPLITUDE_COLLAPSE",
                        f"Projector Z amplitude collapsed (dead={gz['dead_pct']:.1f}%, mean_std={gz['mean_std']:.2e}; raw RankMe={gz['raw_rankme']:.1f} is INVALID!).",
                        "Gate all dashboard RankMe plots on dead_dims_pct < 50% and check demand_weight/adaptive_delta.",
                    )
                )
        # Dropout Capacity Illusion check (z_train vs z_eval)
        if "z" in acts and "z_eval" in acts:
            def _exc_k(t: torch.Tensor) -> float:
                x = t.reshape(-1, t.size(-1)).float()
                mu = x.mean(0)
                xc = x - mu
                cov = (xc.T @ xc) / max(float(x.size(0) - 1), 1.0)
                energy = cov.diagonal().mean() + mu.square().mean()
                cap, _ = relative_excitation_capacity(cov, energy)
                return float(cap.item())

            k_tr = _exc_k(acts["z"])
            k_ev = _exc_k(acts["z_eval"])
            gap = k_tr - k_ev
            act_report["dropout_check"] = {
                "k_train": round(k_tr, 4),
                "k_eval": round(k_ev, 4),
                "train_eval_k_gap": round(gap, 4),
                "eval_rankme_z": round(compute_rankme(acts["z_eval"]), 2),
            }
            if gap >= dropout_gap_threshold:
                alerts.append(
                    _make_alert(
                        "CRITICAL",
                        "DROPOUT_ILLUSION",
                        f"Train-eval supply gap = +{gap:.3f} (k_train={k_tr:.3f} vs k_eval={k_ev:.3f}) — SADL#16 dropout illusion detected!",
                        "Wrap the regularizer pass in `with no_dropout(model):` so .train() dropout noise cannot mask .eval() collapse.",
                    )
                )
        # Live Pre-BN Mean Drift check (INTACT#19, scale-safe!)
        if "pre_bn" in acts and bn_layers:
            u = acts["pre_bn"].reshape(-1, acts["pre_bn"].size(-1)).float()
            u_std_med = float(u.std(dim=0, unbiased=False).median().item())
            matched_bn = None
            for rec in bn_layers:
                if rec["channels"] == u.size(-1):
                    matched_bn = rec["layer"]
                    break
            if matched_bn is not None:
                bn_mod = torch.nn.BatchNorm1d(u.size(-1))
                bn_mod.running_mean.copy_(tensors[f"{matched_bn}.running_mean"].float().reshape(-1))
                bn_mod.running_var.copy_(tensors[f"{matched_bn}.running_var"].float().reshape(-1))
                if u_std_med < 1e-4:
                    act_report["bn_drift_check"] = {
                        "layer": matched_bn,
                        "pre_bn_std_median": round(u_std_med, 6),
                        "bn_drift_sd": None,
                        "amplitude_valid": False,
                    }
                    alerts.append(
                        _make_alert(
                            "CRITICAL",
                            "AMPLITUDE_COLLAPSE",
                            f"Pre-BN activations at {matched_bn} collapsed (median std={u_std_med:.2e}); BN drift SD is undefined.",
                            "Fix upstream encoder collapse before computing BN drift.",
                        )
                    )
                else:
                    drift_sd = compute_bn_mean_drift_sd(bn_mod, u)
                    act_report["bn_drift_check"] = {
                        "layer": matched_bn,
                        "pre_bn_std_median": round(u_std_med, 5),
                        "bn_drift_sd": round(drift_sd, 4),
                        "amplitude_valid": True,
                    }
                    if drift_sd >= bn_drift_threshold_sd:
                        alerts.append(
                            _make_alert(
                                "CRITICAL",
                                "BN_MEAN_DRIFT",
                                f"INTACT#19 detected at {matched_bn}: stored running_mean lags actual pre-BN mean by {drift_sd:.2f} SD (>= {bn_drift_threshold_sd} SD)!",
                                "Replace BatchNorm1d with GaugeLockedProjector or SyncedChannelNormProjector (0.00 SD mismatch).",
                            )
                        )

    n_crit = sum(1 for a in alerts if a["severity"] == "CRITICAL")
    n_warn = sum(1 for a in alerts if a["severity"] == "WARN")
    verdict = "FAIL" if n_crit > 0 else ("WARN" if n_warn > 0 else "PASS")

    return {
        "tool": "jepa-xray",
        "version": "0.3.0",
        "target": bundle["path"],
        "sources": bundle["sources"],
        "verdict": verdict,
        "summary": {
            "total_tensors": len(tensors),
            "total_params": total_params,
            "bn_layers": len(bn_layers),
            "ln_layers": len(ln_layers),
            "normalizers": len(normalizer_report),
            "critical_alerts": n_crit,
            "warn_alerts": n_warn,
        },
        "alerts": alerts,
        "batchnorm_layers": bn_layers,
        "layernorm_layers": ln_layers,
        "head_weights": head_weights[:25],
        "normalizers": normalizer_report,
        "action_span": action_report,
        "activations": act_report,
    }


def diff_checkpoints(path_a: str | Path, path_b: str | Path) -> dict[str, Any]:
    """Side-by-side diagnostic diff comparing healthy checkpoint A vs suspect checkpoint B."""
    ba = load_checkpoint_bundle(path_a)
    bb = load_checkpoint_bundle(path_b)
    ta, tb = ba["tensors"], bb["tensors"]
    suspects: list[dict[str, Any]] = []

    # 1. Config diffs
    config_diffs: list[dict[str, Any]] = []
    all_cfg_files = sorted(set(ba["configs"].keys()) | set(bb["configs"].keys()))
    for fname in all_cfg_files:
        ca = ba["configs"].get(fname, {})
        cb = bb["configs"].get(fname, {})
        if isinstance(ca, dict) and isinstance(cb, dict):
            for k in sorted(set(ca.keys()) | set(cb.keys())):
                if ca.get(k) != cb.get(k):
                    config_diffs.append({"file": fname, "key": k, "a": ca.get(k), "b": cb.get(k)})
                    if any(tok in k.lower() for tok in ("norm", "stat", "action", "lr", "dropout", "horizon", "chunk")):
                        suspects.append(
                            {
                                "severity": "WARN",
                                "category": "CONFIG_DIFF",
                                "target": f"{fname}:{k}",
                                "detail": f"Changed from {ca.get(k)!r} -> {cb.get(k)!r}",
                            }
                        )

    # 2. Normalizer diffs (critical for LeRobot#5082 v7 vs 100-ep checkpoints!)
    na = _extract_normalizer_entries(ta, ba["stats_json"])
    nb = _extract_normalizer_entries(tb, bb["stats_json"])
    norm_diffs: list[dict[str, Any]] = []
    for name in sorted(set(na.keys()) & set(nb.keys())):
        fa, fb = na[name], nb[name]
        entry: dict[str, Any] = {"name": name}
        if "std" in fa and "std" in fb and fa["std"].shape == fb["std"].shape:
            ratio = fb["std"] / np.maximum(fa["std"], 1e-8)
            entry["std_ratio_min"] = round(float(np.min(ratio)), 4)
            entry["std_ratio_max"] = round(float(np.max(ratio)), 4)
            if np.min(ratio) < 0.5 or np.max(ratio) > 2.0:
                suspects.append(
                    {
                        "severity": "CRITICAL",
                        "category": "NORMALIZER_STD_SHIFT",
                        "target": name,
                        "detail": f"Normalizer std ratio B/A in [{entry['std_ratio_min']}, {entry['std_ratio_max']}].",
                    }
                )
        if "mean" in fa and "mean" in fb and fa["mean"].shape == fb["mean"].shape:
            scale = fa.get("std", np.ones_like(fa["mean"]))
            shift_sd = float(np.max(np.abs(fb["mean"] - fa["mean"]) / np.maximum(scale, 1e-6)))
            entry["max_mean_shift_sd"] = round(shift_sd, 4)
            if shift_sd >= 0.5:
                suspects.append(
                    {
                        "severity": "CRITICAL" if shift_sd >= 1.5 else "WARN",
                        "category": "NORMALIZER_MEAN_SHIFT",
                        "target": name,
                        "detail": f"Max normalizer mean shift = {shift_sd:.2f} SD between A and B.",
                    }
                )
        norm_diffs.append(entry)

    # 3. BatchNorm running_mean / running_var drift between A and B
    bn_diffs: list[dict[str, Any]] = []
    for k in sorted(set(ta.keys()) & set(tb.keys())):
        if not k.endswith(".running_mean"):
            continue
        pref = k[: -len(".running_mean")]
        va, vb = ta.get(f"{pref}.running_var"), tb.get(f"{pref}.running_var")
        if va is None or vb is None or ta[k].shape != tb[k].shape:
            continue
        shift_sd = float(((tb[k].float() - ta[k].float()).abs() / va.float().clamp_min(1e-6).sqrt()).median().item())
        var_ratio = float((vb.float().clamp_min(1e-8) / va.float().clamp_min(1e-8)).median().item())
        bn_diffs.append({"layer": pref, "mean_shift_sd": round(shift_sd, 4), "var_ratio_median": round(var_ratio, 4)})
        if shift_sd >= 0.5 or var_ratio < 0.25 or var_ratio > 4.0:
            suspects.append(
                {
                    "severity": "CRITICAL" if shift_sd >= 1.0 else "WARN",
                    "category": "BN_STAT_SHIFT",
                    "target": pref,
                    "detail": f"running_mean shifted {shift_sd:.2f} SD; running_var median ratio B/A = {var_ratio:.2f}x.",
                }
            )

    # 4. Head / Projector weight rank drop & norm shift
    weight_diffs: list[dict[str, Any]] = []
    for k in sorted(set(ta.keys()) & set(tb.keys())):
        wa, wb = ta[k], tb[k]
        if wa.ndim == 2 and wa.shape == wb.shape and wa.is_floating_point() and min(wa.shape) >= 4:
            kl = k.lower()
            if any(tok in kl for tok in ("proj", "head", "actor", "action", "pred", "fc", "out")):
                ra = _weight_effective_rank(wa)
                rb = _weight_effective_rank(wb)
                rel_l2 = float((wb.float() - wa.float()).norm().item() / max(wa.float().norm().item(), 1e-8))
                rank_ratio = rb / max(ra, 1e-6)
                weight_diffs.append(
                    {
                        "layer": k,
                        "rank_a": round(ra, 2),
                        "rank_b": round(rb, 2),
                        "rank_ratio": round(rank_ratio, 3),
                        "rel_l2_drift": round(rel_l2, 4),
                    }
                )
                if rank_ratio < 0.65:
                    suspects.append(
                        {
                            "severity": "CRITICAL",
                            "category": "HEAD_RANK_COLLAPSE",
                            "target": k,
                            "detail": f"Weight effective rank dropped {(1 - rank_ratio)*100:.1f}% ({ra:.1f} -> {rb:.1f}).",
                        }
                    )

    sev_order = {"CRITICAL": 0, "WARN": 1, "INFO": 2}
    suspects.sort(key=lambda x: sev_order.get(x["severity"], 9))

    return {
        "tool": "jepa-xray-diff",
        "version": "0.3.0",
        "checkpoint_a": ba["path"],
        "checkpoint_b": bb["path"],
        "verdict": "FAIL" if any(s["severity"] == "CRITICAL" for s in suspects) else (
            "WARN" if suspects else "PASS"
        ),
        "suspects": suspects,
        "config_diffs": config_diffs,
        "normalizer_diffs": norm_diffs,
        "batchnorm_diffs": bn_diffs,
        "weight_diffs": weight_diffs[:25],
    }


# ---------------------------------------------------------------------------
# 3. Standalone Zero-CDN Dark-Theme HTML Diagnostic Report Renderer
# ---------------------------------------------------------------------------

def render_audit_html(report: dict[str, Any]) -> str:
    """Render a standalone, offline interactive HTML diagnostic report from an audit dict."""
    esc = html.escape
    verdict = report.get("verdict", "PASS")
    v_color = {"PASS": "#3fb950", "WARN": "#f0883e", "FAIL": "#f85149"}.get(verdict, "#58a6ff")
    s = report.get("summary", {})
    alerts = report.get("alerts", [])

    alert_html = ""
    if not alerts:
        alert_html = '<div class="alert ok"><strong>ALL CLEAR</strong> — No collapse, BN drift, normalizer degeneracy, or dropout illusion detected.</div>'
    else:
        for a in alerts:
            cls = "crit" if a["severity"] == "CRITICAL" else "warn"
            alert_html += (
                f'<div class="alert {cls}">'
                f'<div class="a-head"><span class="badge {cls}">{esc(a["severity"])}</span> '
                f'<code>{esc(a["code"])}</code></div>'
                f'<div class="a-msg">{esc(a["message"])}</div>'
                f'<div class="a-rec">Fix: {esc(a["recommendation"])}</div></div>'
            )

    # Action Span section (LeRobot#5082 visual bars)
    action_html = ""
    if report.get("action_span"):
        ar = report["action_span"]
        rows = ""
        for r in ar["per_dof"]:
            pct = min(100.0, max(2.0, r["span_ratio"] * 100.0))
            bar_col = "#f85149" if r["collapsed"] else ("#f0883e" if r["drifted"] else "#3fb950")
            status = "COLLAPSED" if r["collapsed"] else ("OOD DRIFT" if r["drifted"] else "OK")
            s_cls = "crit" if r["collapsed"] else ("warn" if r["drifted"] else "ok")
            rows += (
                f"<tr><td><strong>{esc(r['dof'])}</strong></td>"
                f"<td>[{r['demo_min']}, {r['demo_max']}] ({r['demo_span']})</td>"
                f"<td>[{r['pred_min']}, {r['pred_max']}] ({r['pred_span']})</td>"
                f"<td><div class='bar-wrap'><div class='bar-fill' style='width:{pct:.1f}%;background:{bar_col};'></div></div>"
                f"<span class='mono'>{r['span_ratio']*100:.1f}%</span></td>"
                f"<td>{r['ood_drift_frac']*100:.1f}%</td>"
                f"<td><span class='badge {s_cls}'>{status}</span></td></tr>"
            )
        action_html = (
            "<div class='card'><h2>Action Amplitude &amp; OOD Drift Audit (Robot Policy / LeRobot#5082)</h2>"
            f"<p class='desc'>Demo samples: {ar['demo_samples']} · Eval rollout samples: {ar['eval_samples']} · "
            f"Min span ratio: <strong>{ar['min_span_ratio']*100:.1f}%</strong> · Max OOD drift: <strong>{ar['max_ood_drift_frac']*100:.1f}%</strong></p>"
            "<table><thead><tr><th>DOF</th><th>Demo Range (Span)</th><th>Pred Range (Span)</th>"
            "<th>Span Ratio (Pred/Demo)</th><th>OOD Drift</th><th>Status</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )

    # Live activations section
    act_html = ""
    if report.get("activations"):
        ac = report["activations"]
        items = []
        for tag in ("h", "z"):
            if tag in ac:
                g = ac[tag]
                v_badge = "<span class='badge ok'>VALID</span>" if g["amplitude_valid"] else "<span class='badge crit'>AMPLITUDE COLLAPSE</span>"
                items.append(
                    f"<tr><td><strong>{tag.upper()}</strong></td><td>{g['gated_rankme']} (raw {g['raw_rankme']})</td>"
                    f"<td>{g['dead_pct']}%</td><td>{g['mean_std']}</td><td>{v_badge}</td></tr>"
                )
        extra = ""
        if "bn_drift_check" in ac:
            b = ac["bn_drift_check"]
            extra += f"<p class='mono'>INTACT#19 Live Pre-BN Drift ({esc(b['layer'])}): <strong>{b['bn_drift_sd']} SD</strong> (median pre-BN std = {b['pre_bn_std_median']})</p>"
        if "dropout_check" in ac:
            d = ac["dropout_check"]
            extra += f"<p class='mono'>SADL#16 Train/Eval Supply Gap: k_train=<strong>{d['k_train']}</strong> vs k_eval=<strong>{d['k_eval']}</strong> (gap = <strong>{d['train_eval_k_gap']:+.3f}</strong>)</p>"
        act_html = (
            "<div class='card'><h2>Amplitude-Gated Latent Geometry &amp; Live Diagnostics</h2>"
            f"{extra}<table><thead><tr><th>Tensor</th><th>Gated RankMe</th><th>Dead Dims (&lt;1e-3)</th>"
            f"<th>Mean Std</th><th>Gate</th></tr></thead><tbody>{''.join(items)}</tbody></table></div>"
        )

    # BatchNorm table
    bn_html = ""
    if report.get("batchnorm_layers"):
        brows = "".join(
            f"<tr><td><code>{esc(b['layer'])}</code></td><td>{b['channels']}</td>"
            f"<td>{b['running_mean_rms']}</td><td>{b['running_var_median']}</td>"
            f"<td>{b['zero_var_pct']}%</td><td>{b['static_mean_to_std_median']} SD</td>"
            f"<td>{b['num_batches_tracked']}</td></tr>"
            for b in report["batchnorm_layers"]
        )
        bn_html = (
            "<div class='card'><h2>BatchNorm Static Audit (INTACT#19)</h2>"
            "<table><thead><tr><th>Layer</th><th>Ch</th><th>Mean RMS</th><th>Var Med</th>"
            "<th>Zero-Var %</th><th>|Mean|/Std</th><th>Batches</th></tr></thead>"
            f"<tbody>{brows}</tbody></table></div>"
        )

    # Head weights table
    hw_html = ""
    if report.get("head_weights"):
        hrows = "".join(
            f"<tr><td><code>{esc(h['name'])}</code></td><td>{h['shape']}</td>"
            f"<td>{h['eff_rank']} / {h['max_rank']} ({h['rank_frac']*100:.0f}%)</td>"
            f"<td>{h['dead_rows_pct']}%</td><td>{h['weight_rms']}</td></tr>"
            for h in report["head_weights"][:12]
        )
        hw_html = (
            "<div class='card'><h2>Projector &amp; Policy Head Weight Spectrum</h2>"
            "<table><thead><tr><th>Weight Tensor</th><th>Shape</th><th>Effective Rank</th>"
            "<th>Dead Rows %</th><th>RMS</th></tr></thead>"
            f"<tbody>{hrows}</tbody></table></div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>JEPA X-Ray Audit Report — {esc(verdict)}</title>
<style>
:root{{--bg:#0b0f14;--panel:#131922;--border:#273244;--text:#e6edf3;--muted:#8b9bb0;--mono:ui-monospace,SFMono-Regular,Menlo,monospace;--sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;}}
*{{box-sizing:border-box;}}body{{margin:0;background:var(--bg);color:var(--text);font-family:var(--sans);line-height:1.5;}}
header{{background:#111824;border-bottom:1px solid var(--border);padding:20px 28px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;}}
h1{{margin:0;font-size:20px;}} .sub{{color:var(--muted);font-size:12.5px;font-family:var(--mono);}}
.verdict{{font-family:var(--mono);font-size:18px;font-weight:800;padding:8px 18px;border-radius:8px;border:2px solid {v_color};color:{v_color};background:rgba(255,255,255,0.03);}}
main{{max-width:1280px;margin:0 auto;padding:22px 28px 40px;}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:18px;}}
.kpi{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px 15px;}}
.kpi .l{{font-size:11px;text-transform:uppercase;color:var(--muted);font-family:var(--mono);}}
.kpi .v{{font-size:22px;font-weight:700;font-family:var(--mono);margin-top:4px;}}
.card{{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:18px 20px;margin-bottom:18px;}}
.card h2{{margin:0 0 10px;font-size:15.5px;}} .desc{{margin:0 0 12px;font-size:12.5px;color:var(--muted);}}
.alert{{padding:12px 14px;border-radius:8px;margin-bottom:10px;border-left:4px solid #3fb950;background:rgba(63,185,80,0.08);}}
.alert.crit{{border-left-color:#f85149;background:rgba(248,81,73,0.10);}}
.alert.warn{{border-left-color:#f0883e;background:rgba(240,136,62,0.10);}}
.a-head{{font-family:var(--mono);font-size:12.5px;margin-bottom:4px;}} .a-msg{{font-size:13.5px;}} .a-rec{{font-size:12px;color:var(--muted);margin-top:4px;font-family:var(--mono);}}
.badge{{font-family:var(--mono);font-size:11px;padding:2px 7px;border-radius:5px;font-weight:700;}}
.badge.ok{{background:rgba(63,185,80,0.2);color:#3fb950;}} .badge.crit{{background:rgba(248,81,73,0.2);color:#f85149;}} .badge.warn{{background:rgba(240,136,62,0.2);color:#f0883e;}}
table{{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:12px;}}
th,td{{padding:8px 10px;text-align:left;border-bottom:1px solid var(--border);}} th{{color:var(--muted);font-size:11px;text-transform:uppercase;}}
.bar-wrap{{display:inline-block;width:96px;height:10px;background:#202938;border-radius:99px;overflow:hidden;vertical-align:middle;margin-right:8px;}}
.bar-fill{{height:100%;}} .mono{{font-family:var(--mono);font-size:12.5px;}}
</style></head><body>
<header>
  <div><h1>JEPA X-Ray · Checkpoint &amp; Collapse Audit Report</h1>
  <div class="sub">Target: {esc(str(Path(report.get('target', '')).name))} · Sources: {esc(', '.join(report.get('sources', [])))} · StreamSADL v0.3.0</div></div>
  <div class="verdict">CI GATE: {esc(verdict)}</div>
</header>
<main>
  <div class="kpis">
    <div class="kpi"><div class="l">Critical Alerts</div><div class="v" style="color:{'#f85149' if s.get('critical_alerts',0)>0 else '#3fb950'};">{s.get('critical_alerts',0)}</div></div>
    <div class="kpi"><div class="l">Warnings</div><div class="v" style="color:{'#f0883e' if s.get('warn_alerts',0)>0 else '#e6edf3'};">{s.get('warn_alerts',0)}</div></div>
    <div class="kpi"><div class="l">Parameters</div><div class="v">{s.get('total_params',0):,}</div></div>
    <div class="kpi"><div class="l">BatchNorm Layers</div><div class="v">{s.get('bn_layers',0)}</div></div>
    <div class="kpi"><div class="l">Normalizers</div><div class="v">{s.get('normalizers',0)}</div></div>
  </div>
  <div class="card"><h2>Diagnostic Alerts &amp; Root-Cause Actions</h2>{alert_html}</div>
  {action_html}
  {act_html}
  {bn_html}
  {hw_html}
</main></body></html>"""
