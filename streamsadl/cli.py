"""Command-line interface for ``jepa-xray`` (Checkpoint Audit, Regression Diff & CI Collapse Gate)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .audit import audit_checkpoint, diff_checkpoints, render_audit_html


def _print_audit_summary(report: dict) -> None:
    s = report["summary"]
    print(f"[jepa-xray v{report['version']}] Target: {report['target']}")
    print(
        f"  Verdict: {report['verdict']} | Critical={s['critical_alerts']} Warn={s['warn_alerts']} | "
        f"Tensors={s['total_tensors']} Params={s['total_params']:,} BN={s['bn_layers']} LN={s['ln_layers']} Norm={s['normalizers']}"
    )
    if not report["alerts"]:
        print("  [OK] No collapse, BN drift, normalizer degeneracy, or dropout illusion detected.")
    else:
        for a in report["alerts"]:
            print(f"  [{a['severity']:8s}] {a['code']}: {a['message']}")
            print(f"             -> {a['recommendation']}")


def _print_diff_summary(report: dict) -> None:
    print(f"[jepa-xray diff v{report['version']}]")
    print(f"  A (ref):     {report['checkpoint_a']}")
    print(f"  B (suspect): {report['checkpoint_b']}")
    print(f"  Verdict:     {report['verdict']} | Suspects={len(report['suspects'])}")
    for s in report["suspects"]:
        print(f"  [{s['severity']:8s}] {s['category']} @ {s['target']}: {s['detail']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jepa-xray",
        description="JEPA & Robotics Checkpoint Collapse Auditor, Regression Differ & CI Gate.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. audit-ckpt
    p_aud = sub.add_parser("audit-ckpt", help="Audit a .pt/.safetensors checkpoint or HF/LeRobot directory.")
    p_aud.add_argument("target", help="Path to checkpoint file or pretrained_model directory.")
    p_aud.add_argument("--activations", default=None, help="Optional .pt/.npz containing h, z, z_eval, pre_bn.")
    p_aud.add_argument("--demo-actions", default=None, help="Optional demo action array (.npy/.pt/.json).")
    p_aud.add_argument("--eval-actions", default=None, help="Optional predicted rollout action array (.npy/.pt/.json).")
    p_aud.add_argument("--dof-names", default=None, help="Comma-separated DOF names (e.g. pan,lift,elbow,wrist_flex,wrist_roll,gripper).")
    p_aud.add_argument("--json-out", default=None, help="Write structured JSON audit report to path.")
    p_aud.add_argument("--html", default=None, help="Write standalone offline HTML diagnostic report to path.")
    p_aud.add_argument("--ci-gate", action="store_true", help="Exit with code 2 if any CRITICAL alert fires.")
    p_aud.add_argument("--quiet", action="store_true", help="Suppress terminal summary (use with --json-out).")

    # 2. diff
    p_dif = sub.add_parser("diff", help="Compare healthy checkpoint A against collapsed/suspect checkpoint B.")
    p_dif.add_argument("ckpt_a", help="Healthy reference checkpoint file or directory.")
    p_dif.add_argument("ckpt_b", help="Suspect/regressed checkpoint file or directory.")
    p_dif.add_argument("--json-out", default=None, help="Write structured JSON diff report to path.")
    p_dif.add_argument("--ci-gate", action="store_true", help="Exit with code 2 if any CRITICAL regression fires.")
    p_dif.add_argument("--quiet", action="store_true")

    # 3. gate (re-check an existing JSON report in CI)
    p_gate = sub.add_parser("gate", help="Evaluate an existing jepa-xray JSON report as a CI gate.")
    p_gate.add_argument("report_json", help="Path to JSON report created by audit-ckpt or diff.")

    args = parser.parse_args(argv)

    if args.cmd == "audit-ckpt":
        dofs = [x.strip() for x in args.dof_names.split(",") if x.strip()] if args.dof_names else None
        rep = audit_checkpoint(
            args.target,
            activations_path=args.activations,
            demo_actions_path=args.demo_actions,
            eval_actions_path=args.eval_actions,
            dof_names=dofs,
        )
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        if args.html:
            Path(args.html).write_text(render_audit_html(rep), encoding="utf-8")
        if not args.quiet:
            _print_audit_summary(rep)
        if args.ci_gate and rep["verdict"] == "FAIL":
            return 2
        return 0

    if args.cmd == "diff":
        rep = diff_checkpoints(args.ckpt_a, args.ckpt_b)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        if not args.quiet:
            _print_diff_summary(rep)
        if args.ci_gate and rep["verdict"] == "FAIL":
            return 2
        return 0

    if args.cmd == "gate":
        rep = json.loads(Path(args.report_json).read_text(encoding="utf-8"))
        verdict = rep.get("verdict", "FAIL")
        print(f"[jepa-xray gate] {args.report_json} -> {verdict}")
        return 2 if verdict == "FAIL" else 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
