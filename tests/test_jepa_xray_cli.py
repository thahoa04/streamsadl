"""End-to-end unit tests for jepa-xray CLI, pure safetensors reader, INTACT#19, SADL#16 & LeRobot#5082 audits."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from streamsadl import (
    GaugeLockedProjector,
    StandardBNProjector,
    audit_checkpoint,
    diff_checkpoints,
    load_safetensors_pure,
    render_audit_html,
)
from streamsadl.cli import main as cli_main


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a spec-compliant HuggingFace .safetensors file for testing."""
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (dtype_str, arr) in tensors.items():
        if dtype_str == "BF16":
            f32 = np.asarray(arr, dtype="<f4")
            u16 = (f32.view(np.uint32) >> 16).astype("<u2")
            raw = u16.tobytes()
            shape = list(f32.shape)
        else:
            raw = arr.tobytes()
            shape = list(arr.shape)
        header[name] = {"dtype": dtype_str, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)


class TestJEPAXRayCLI(unittest.TestCase):
    def test_pure_safetensors_binary_reader_f32_bf16_i64(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.safetensors"
            w_f32 = np.arange(12, dtype="<f4").reshape(3, 4) * 0.25
            w_bf16 = np.array([[1.5, -2.25], [0.5, 4.0]], dtype="<f4")
            idx = np.array([10, 20, 30], dtype="<i8")
            _write_safetensors(p, {"proj.weight": ("F32", w_f32), "head.weight": ("BF16", w_bf16), "step": ("I64", idx)})
            loaded = load_safetensors_pure(p)
            self.assertTrue(torch.allclose(loaded["proj.weight"], torch.from_numpy(w_f32)))
            self.assertTrue(torch.allclose(loaded["head.weight"], torch.from_numpy(w_bf16), atol=1e-2))
            self.assertEqual(loaded["step"].tolist(), [10, 20, 30])

    def test_audit_intact19_bn_drift_and_ci_gate_exit2(self) -> None:
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 1. Broken INTACT#19 checkpoint: BN running_mean lags actual pre-BN mean by ~8 SD!
            bn_proj = StandardBNProjector(32, 64, 32)
            bn_proj.bn.running_mean.fill_(0.0)
            bn_proj.bn.running_var.fill_(1.0)
            ckpt_bad = tdp / "intact_bad.pt"
            torch.save({"state_dict": bn_proj.state_dict()}, ckpt_bad)
            acts_path = tdp / "acts.pt"
            torch.save(
                {
                    "h": torch.randn(64, 32),
                    "z": torch.randn(64, 32),
                    "pre_bn": torch.randn(64, 64) * 0.5 + 4.0,  # 8 SD away from running_mean=0!
                },
                acts_path,
            )
            rep_json = tdp / "rep_bad.json"
            rc_bad = cli_main(
                ["audit-ckpt", str(ckpt_bad), "--activations", str(acts_path), "--json-out", str(rep_json), "--ci-gate", "--quiet"]
            )
            self.assertEqual(rc_bad, 2)
            rep = json.loads(rep_json.read_text())
            codes = {a["code"] for a in rep["alerts"]}
            self.assertIn("BN_MEAN_DRIFT", codes)
            self.assertGreater(rep["activations"]["bn_drift_check"]["bn_drift_sd"], 5.0)
            # Re-check `gate` subcommand
            self.assertEqual(cli_main(["gate", str(rep_json)]), 2)

            # 2. Healthy GaugeLockedProjector checkpoint passes CI gate with exit 0!
            gl_proj = GaugeLockedProjector(32, 64, 32)
            ckpt_ok = tdp / "gauge_ok.pt"
            torch.save({"state_dict": gl_proj.state_dict()}, ckpt_ok)
            rc_ok = cli_main(["audit-ckpt", str(ckpt_ok), "--activations", str(acts_path), "--ci-gate", "--quiet"])
            self.assertEqual(rc_ok, 0)

    def test_audit_sadl16_dropout_illusion_and_amplitude_collapse_gate(self) -> None:
        torch.manual_seed(1)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Model with shrunk LayerNorm gamma + dropout illusion + collapsed H
            ln = torch.nn.LayerNorm(32)
            with torch.no_grad():
                ln.weight.fill_(0.08)
            ckpt = tdp / "sadl_ln.pt"
            torch.save({"state_dict": {"encoder.ln.weight": ln.weight, "encoder.ln.bias": ln.bias}}, ckpt)

            # Collapsed H (std=1e-5 noise floor -> high raw RankMe, but amplitude dead!)
            h_dead = torch.ones(64, 32) * 2.0 + torch.randn(64, 32) * 1e-5
            # Train Z looks full-rank (dropout noise), eval Z collapsed to 1D + huge mean!
            z_train = torch.randn(64, 32)
            z_eval = torch.ones(64, 32) * 3.0 + torch.randn(64, 1) * 0.2
            acts = tdp / "acts_sadl.pt"
            torch.save({"h": h_dead, "z": z_train, "z_eval": z_eval}, acts)

            rep = audit_checkpoint(ckpt, activations_path=acts)
            codes = {a["code"] for a in rep["alerts"]}
            self.assertEqual(rep["verdict"], "FAIL")
            self.assertIn("AMPLITUDE_COLLAPSE", codes)
            self.assertIn("DROPOUT_ILLUSION", codes)
            self.assertIn("LN_AFFINE_SHRINKAGE", codes)
            self.assertEqual(rep["activations"]["h"]["gated_rankme"], 0.0)
            self.assertGreater(rep["activations"]["h"]["raw_rankme"], 15.0)

    def test_audit_lerobot5082_smolvla_action_collapse_and_html(self) -> None:
        rng = np.random.RandomState(42)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            model_dir = tdp / "smolvla_100ep"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps({"type": "smolvla", "chunk_size": 50, "normalization_mapping": {"ACTION": "MEAN_STD"}})
            )
            (model_dir / "stats.json").write_text(
                json.dumps(
                    {
                        "action": {
                            "mean": [-22.0, 45.0, 60.0, 10.0, 0.0, 16.0],
                            "std": [11.0, 42.0, 44.0, 15.0, 12.0, 9.5],
                        }
                    }
                )
            )
            _write_safetensors(
                model_dir / "model.safetensors",
                {
                    "action_head.weight": ("F32", rng.randn(6, 64).astype("<f4") * 0.1),
                    "normalize_outputs.buffer_action.std": ("F32", np.array([11.0, 42.0, 44.0, 15.0, 12.0, 9.5], dtype="<f4")),
                },
            )
            # Replicate exact LeRobot#5082 SO-101 telemetry:
            # demo: pan [-42,-3], lift span 158, elbow span 163, gripper span 32
            demo = np.column_stack(
                [
                    rng.uniform(-42.0, -3.0, 300),
                    rng.uniform(-30.0, 128.0, 300),
                    rng.uniform(-20.0, 143.0, 300),
                    rng.uniform(-30.0, 30.0, 300),
                    rng.uniform(-45.0, 45.0, 300),
                    rng.uniform(0.0, 32.0, 300),
                ]
            )
            # collapsed rollout: pan drifts to -155, lift span 31, elbow span 36, gripper span 6.9
            pred = np.column_stack(
                [
                    rng.uniform(-155.0, -20.0, 200),
                    rng.uniform(30.0, 61.0, 200),
                    rng.uniform(45.0, 81.0, 200),
                    rng.uniform(-20.0, 20.0, 200),
                    rng.uniform(-35.0, 35.0, 200),
                    rng.uniform(12.0, 18.9, 200),
                ]
            )
            np.save(tdp / "demo.npy", demo)
            np.save(tdp / "eval.npy", pred)
            html_out = tdp / "report.html"
            json_out = tdp / "report.json"

            rc = cli_main(
                [
                    "audit-ckpt",
                    str(model_dir),
                    "--demo-actions",
                    str(tdp / "demo.npy"),
                    "--eval-actions",
                    str(tdp / "eval.npy"),
                    "--dof-names",
                    "pan,lift,elbow,wrist_flex,wrist_roll,gripper",
                    "--html",
                    str(html_out),
                    "--json-out",
                    str(json_out),
                    "--ci-gate",
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 2)
            rep = json.loads(json_out.read_text())
            codes = {a["code"] for a in rep["alerts"]}
            self.assertIn("ACTION_AMPLITUDE_COLLAPSE", codes)
            self.assertIn("ACTION_OOD_DRIFT", codes)
            self.assertIn("gripper", rep["action_span"]["collapsed_dofs"])
            self.assertIn("pan", rep["action_span"]["drifted_dofs"])
            html_txt = html_out.read_text()
            self.assertIn("CI GATE: FAIL", html_txt)
            self.assertIn("ACTION_AMPLITUDE_COLLAPSE", html_txt)
            self.assertIn("gripper", html_txt)

    def test_diff_healthy_vs_collapsed_checkpoints_suspect_ranking(self) -> None:
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            dir_a, dir_b = tdp / "ckpt_v7_ok", tdp / "ckpt_100ep_bad"
            dir_a.mkdir(); dir_b.mkdir()
            (dir_a / "config.json").write_text(json.dumps({"normalization_mode": "MIN_MAX", "chunk_size": 50}))
            (dir_b / "config.json").write_text(json.dumps({"normalization_mode": "MEAN_STD", "chunk_size": 50}))

            w_ok = torch.randn(32, 32)
            # Rank-1 collapsed action head in B!
            w_bad = torch.randn(32, 1) @ torch.randn(1, 32)
            torch.save(
                {
                    "projector.bn.running_mean": torch.zeros(32),
                    "projector.bn.running_var": torch.ones(32),
                    "action_head.weight": w_ok,
                    "normalize_outputs.buffer_action.mean": torch.zeros(6),
                    "normalize_outputs.buffer_action.std": torch.ones(6) * 10.0,
                },
                dir_a / "model.pt",
            )
            torch.save(
                {
                    "projector.bn.running_mean": torch.ones(32) * 3.5,  # 3.5 SD BN shift!
                    "projector.bn.running_var": torch.ones(32) * 0.1,
                    "action_head.weight": w_bad,  # Rank collapse!
                    "normalize_outputs.buffer_action.mean": torch.ones(6) * 25.0,  # 2.5 SD normalizer shift!
                    "normalize_outputs.buffer_action.std": torch.ones(6) * 1.5,  # 0.15x std ratio!
                },
                dir_b / "model.pt",
            )
            diff_json = tdp / "diff.json"
            rc = cli_main(["diff", str(dir_a), str(dir_b), "--json-out", str(diff_json), "--ci-gate", "--quiet"])
            self.assertEqual(rc, 2)
            rep = json.loads(diff_json.read_text())
            cats = {s["category"] for s in rep["suspects"]}
            self.assertIn("NORMALIZER_STD_SHIFT", cats)
            self.assertIn("NORMALIZER_MEAN_SHIFT", cats)
            self.assertIn("BN_STAT_SHIFT", cats)
            self.assertIn("HEAD_RANK_COLLAPSE", cats)
            self.assertIn("CONFIG_DIFF", cats)


if __name__ == "__main__":
    unittest.main()
