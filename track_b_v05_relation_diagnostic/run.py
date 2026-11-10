
"""CLI runner for Track B v0.5 Relation Identification Diagnostic."""
import argparse
from pathlib import Path

from .predecessor_probe import E5_FAMILY, probe_state_grid
from .relation_audit import (
    _guard_output_dir,
    audit_v05_run,
    compare_with_v05_reference,
    write_diagnostic_json,
)


def run_standalone_physical_verification(out_dir: Path, seed: int = 8101) -> dict:
    """Execute pure-NumPy physical predecessor verification across E5 family and E2 guard."""
    _guard_output_dir(None, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grids = {}
    for kind in (*E5_FAMILY, "E2"):
        grids[kind] = probe_state_grid(kind, seed=seed, num_states=32)

    all_e5_verified = all(grids[k]["status"] == "VERIFIED" for k in E5_FAMILY)
    e2_not_applicable = grids["E2"]["status"] == "NOT_APPLICABLE"

    diagnostics_payload = {
        "audit_type": "EVALUATOR_AUDIT",
        "mode": "standalone_physical_verification",
        "model_status": "MODEL_NOT_AVAILABLE",
        "grids": grids,
    }
    classification_payload = {
        "audit_type": "EVALUATOR_AUDIT",
        "mode": "standalone_physical_verification",
        "model_status": "MODEL_NOT_AVAILABLE",
        "classifications": [],
    }
    summary_payload = {
        "audit_type": "EVALUATOR_AUDIT",
        "mode": "standalone_physical_verification",
        "model_status": "MODEL_NOT_AVAILABLE",
        "seed": seed,
        "all_e5_family_verified": all_e5_verified,
        "e2_marked_not_applicable": e2_not_applicable,
        "status_by_environment": {k: v["status"] for k, v in grids.items()},
    }

    write_diagnostic_json(out_dir / "interaction_diagnostics.json", diagnostics_payload)
    write_diagnostic_json(out_dir / "relation_classification.json", classification_payload)
    write_diagnostic_json(out_dir / "diagnostic_summary.json", summary_payload)
    return summary_payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("standalone", "audit-run", "audit-suite"),
        default="standalone",
    )
    parser.add_argument("--run-dir", type=Path, help="Path to a single v0.5 run directory")
    parser.add_argument("--suite-dir", type=Path, help="Path to a v0.5 suite directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory (must be outside source run/suite)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=8101)
    args = parser.parse_args()

    if args.mode == "standalone":
        summary = run_standalone_physical_verification(args.out, seed=args.seed)
        print("STANDALONE_VERIFICATION:", summary["status_by_environment"], flush=True)
        return 0 if (summary["all_e5_family_verified"] and summary["e2_marked_not_applicable"]) else 1

    if args.mode == "audit-run":
        if args.run_dir is None:
            raise ValueError("--run-dir is required for --mode audit-run")
        summary = audit_v05_run(args.run_dir, args.out, device=args.device)
        print("AUDIT_RUN_SUMMARY:", summary["kind"], summary["model_status"], summary["verdict_counts_v05_approved"], flush=True)
        return 0

    if args.mode == "audit-suite":
        if args.suite_dir is None:
            raise ValueError("--suite-dir is required for --mode audit-suite")
        summary = compare_with_v05_reference(args.suite_dir, args.out, device=args.device)
        print("AUDIT_SUITE_SUMMARY:", summary["observed_v05_approved_counts_by_env"], flush=True)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

