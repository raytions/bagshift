"""Command-line interface for ``bagshift-audit``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from bagshift.audit.policies import DEFAULT_AUDIT_POLICIES
from bagshift.audit.runner import (
    check_environment,
    run_audit,
    run_audit_from_config,
    summarize_predictions,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bagshift-audit",
        description="Paired front-end and bag-construction auditing for whole-slide MIL models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser(
        "run",
        help="Run paired front-end audit on frozen patch features and a frozen MIL predictor.",
    )
    p_run.add_argument("--config", type=Path, default=None, help="Optional YAML audit configuration.")
    p_run.add_argument("--features-dir", type=Path, default=None, help="Directory of <slide_id>.h5 or .pt feature bags.")
    p_run.add_argument("--metadata", type=Path, default=None, help="Metadata CSV with slide_id, label, [split], [group_id | patient_id | patient], [subgroup].")
    p_run.add_argument("--checkpoint", type=Path, default=None, help="Frozen PyTorch MIL checkpoint (.pt/.pth).")
    p_run.add_argument("--predictor", type=str, default=None, help="Custom predictor callable 'module.path:fn'.")
    p_run.add_argument(
        "--output-type",
        choices=["prob", "logit"],
        default=None,
        help="What the model returns; required when it returns a single number per slide.",
    )
    p_run.add_argument("--out", type=Path, default=None, help="Output directory for audit_report.{json,md} and predictions.csv.")
    p_run.add_argument(
        "--policies",
        nargs="+",
        default=None,
        help=f"Policies to audit (default: {' '.join(DEFAULT_AUDIT_POLICIES[:8])} ...).",
    )
    p_run.add_argument("--task", choices=["auto", "binary", "grading"], default=None)
    p_run.add_argument("--draws", type=int, default=None, help="Stochastic draws per policy / E_rand control (default: 5).")
    p_run.add_argument("--bootstrap", type=int, default=None, help="Paired bootstrap replicates (default: 2000).")
    p_run.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed (default: 3407).")
    p_run.add_argument("--device", type=str, default=None, help="Torch device (default: cpu).")
    p_run.add_argument(
        "--level0-span",
        type=int,
        default=None,
        help="Level-0 pixels between neighbouring patches; overrides the grid step recorded in the feature files.",
    )

    # summarize
    p_sum = sub.add_parser(
        "summarize",
        help="Run paired statistics, E_rand, multi-draw, and calibration audit directly on a predictions CSV/JSON.",
    )
    p_sum.add_argument("--predictions", type=Path, required=True, help="Input predictions CSV or JSON file.")
    p_sum.add_argument("--out", type=Path, required=True, help="Output directory for audit_report.{json,md}.")
    p_sum.add_argument("--reference", type=str, default="full", help="Reference policy name (default: full).")
    p_sum.add_argument("--task", choices=["auto", "binary", "grading"], default="auto")
    p_sum.add_argument("--bootstrap", type=int, default=2000, help="Paired bootstrap replicates (default: 2000).")
    p_sum.add_argument("--seed", type=int, default=3407, help="Deterministic RNG seed (default: 3407).")
    p_sum.add_argument(
        "--draws-agg",
        nargs="+",
        default=["mean", "max", "noisy_or"],
        choices=["mean", "max", "noisy_or"],
        help="Multi-draw aggregation modes to compare against single-draw evaluation.",
    )

    # check-env
    p_env = sub.add_parser(
        "check-env",
        help="Check Python environment, core/optional dependencies, and dataset path health.",
    )
    p_env.add_argument("--features-dir", type=Path, default=None, help="Optional feature directory to validate.")
    p_env.add_argument("--metadata", type=Path, default=None, help="Optional metadata CSV to validate.")
    p_env.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

    return parser


def _print_env_human(report: dict) -> None:
    status = "OK" if report["ok"] else "ISSUES DETECTED"
    print(f"bagshift-audit check-env: {status}")
    print(f"Python: {report['python']} ({report['executable']})")
    print("Core dependencies:")
    for pkg, info in report["core_dependencies"].items():
        mark = f"ok ({info['version']})" if info["installed"] else f"MISSING ({info.get('error', '')})"
        print(f"  - {pkg}: {mark}")
    print("Optional dependency groups:")
    for group, pkgs in report["optional_dependencies"].items():
        parts = [
            f"{pkg}={'ok' if info['installed'] else 'missing'}" for pkg, info in pkgs.items()
        ]
        print(f"  - [{group}]: {', '.join(parts)}")
    print("Paths:")
    for key, info in report["paths"].items():
        print(f"  - {key}: {json.dumps(info)}")


def _print_findings(report: dict) -> None:
    for item in report["deployment_checklist"]:
        print(f"[{item['status'].upper()}] {item['check']}: {item['detail']}")
    for warning in report["warnings"]:
        print(f"[WARN] {warning}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "check-env":
        report = check_environment(features_dir=args.features_dir, metadata_csv=args.metadata)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_env_human(report)
        return 0 if report["ok"] else 1

    if args.command == "summarize":
        report = summarize_predictions(
            args.predictions,
            out_dir=args.out,
            reference=args.reference,
            task=args.task,
            n_bootstrap=args.bootstrap,
            seed=args.seed,
            draws_agg=tuple(args.draws_agg),
        )
        print(
            f"Wrote {args.out / 'audit_report.json'} and {args.out / 'audit_report.md'} "
            f"({report['metadata']['n_test_slides']} slides, {len(report['policy_results'])} policies)."
        )
        _print_findings(report)
        return 0

    if args.command == "run":
        if args.config is not None:
            overrides = {
                "features_dir": str(args.features_dir) if args.features_dir is not None else None,
                "metadata": str(args.metadata) if args.metadata is not None else None,
                "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
                "predictor": args.predictor,
                "out": str(args.out) if args.out is not None else None,
                "policies": args.policies,
                "task": args.task,
                "draws": args.draws,
                "bootstrap": args.bootstrap,
                "seed": args.seed,
                "device": args.device,
                "level0_span": args.level0_span,
                "output_type": args.output_type,
            }
            report = run_audit_from_config(args.config, overrides=overrides)
            out_dir = Path(args.out) if args.out is not None else Path(report["metadata"]["out_dir"])
        else:
            missing = [
                flag
                for flag, val in (
                    ("--features-dir", args.features_dir),
                    ("--metadata", args.metadata),
                    ("--out", args.out),
                )
                if val is None
            ]
            if missing:
                parser.error(f"run without --config requires: {', '.join(missing)}")
            if args.checkpoint is None and args.predictor is None:
                parser.error("run requires either --checkpoint or --predictor")
            report = run_audit(
                features_dir=args.features_dir,
                metadata_csv=args.metadata,
                out_dir=args.out,
                checkpoint=args.checkpoint,
                predictor_spec=args.predictor,
                policies=args.policies,
                task=args.task or "auto",
                draws=args.draws if args.draws is not None else 5,
                n_bootstrap=args.bootstrap if args.bootstrap is not None else 2000,
                seed=args.seed if args.seed is not None else 3407,
                device=args.device or "cpu",
                level0_span=args.level0_span,
                output_type=args.output_type,
            )
            out_dir = args.out
        print(
            f"Audit complete ({report['metadata']['n_test_slides']} test slides, "
            f"{len(report['policy_results'])} policies). Output: {out_dir}"
        )
        _print_findings(report)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
