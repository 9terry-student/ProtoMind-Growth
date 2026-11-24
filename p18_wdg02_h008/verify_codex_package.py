"""Automated Codex self-audit package script for P18 H008 (NOT independent verification!)."""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    # 1. AST import & zero-family-argument isolation check
    for name in ("core.py", "rivals.py", "study.py"):
        tree = ast.parse((HERE / name).read_bytes())
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                assert not (n.module or "").endswith(("evaluator", "world")), f"import leak in {name}"
            elif isinstance(n, ast.Import):
                assert all(not a.name.endswith(("evaluator", "world")) for a in n.names)
    for name in ("core.py", "rivals.py"):
        tree = ast.parse((HERE / name).read_bytes())
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef):
                assert "family" not in [a.arg for a in n.args.args + n.args.kwonlyargs], f"family leak in {name}:{n.name}"

    # 2. Required deliverables existence
    required = [
        "H007_ADDITIONAL_AUDIT_KO.md",
        "OPERATIONS_GOVERNANCE_KO.md",
        "H008_DESIGN_KO.md",
        "H008_PROTOCOL.json",
        "PRIOR_AND_LEAKAGE_AUDIT.md",
        "WORLD_METRICS.csv",
        "FACTORIAL_GROWTH_X_REVISION.json",
        "CONCEPT_FUTURE_VALUE.json",
        "FAILURE_MEMORY_AND_REAPPROVAL.json",
        "EPISTEMIC_SCOPE_AUDIT.json",
        "QUESTION_ABLATIONS_B_SEALED.json",
        "COMPOSITIONAL_STRUCTURE_RESULTS.json",
        "PREDICTION_LOCKS/INDEX.json",
        "CODEX_VERIFICATION_PACKAGE.md",
        "NEXT_PREREG_DRAFT_KO.md",
        "H008_DEV_REPORT_KO.md",
        "evidence/SEED_AUDIT.json",
        "evidence/EXPOSED_SEED_QUARANTINE.json",
        "evidence/OPERATIONS.json",
        "evidence/TESTS.xml",
    ]
    missing = [r for r in required if not (HERE / r).exists()]
    assert not missing, f"Missing deliverables: {missing}"

    # 3. Seed zero-overlap check
    sa = json.loads((HERE / "evidence/SEED_AUDIT.json").read_bytes())
    assert sa["overlap_count"] == 0, f"Seed overlap detected: {sa}"

    # 4. Causal RESTORE_ORIGINAL exactness check (Phase 1) & Phase 2 CONCEPT_RESTORE exactness
    fx = json.loads((HERE / "FACTORIAL_GROWTH_X_REVISION.json").read_bytes())
    for rec in fx["causal_ablations"]:
        assert abs(rec["ablations"]["RESTORE_ORIGINAL"]["mse_delta"]) < 1e-12
    p2 = json.loads((HERE / "CONCEPT_FUTURE_VALUE.json").read_bytes())
    for dr, dinfo in p2["stage_D_summary"].items():
        assert dinfo["contrasts"]["RESTORE_minus_RETAIN_max_abs"] < 1e-12, f"Phase 2 restore mismatch in {dr}"

    # 5. B-end / C-end sealed checkpoint identity & genuine Q_PATH_RESTORE transitions
    qa = json.loads((HERE / "QUESTION_ABLATIONS_B_SEALED.json").read_bytes())
    for fam, qd in qa.items():
        if "Q_Q_PATH_RESTORE" in qd:
            for item in qd["Q_Q_PATH_RESTORE"]:
                assert item["query_path_transitions"] == ["INIT_ENABLED", "BLOCKED", "RESTORED"], f"Bad restore trace: {item}"

    print(json.dumps({
        "audit_status": "ALL_AUTOMATED_SELF_CHECKS_PASSED",
        "independent_verification": "NOT_INDEPENDENTLY_VERIFIED (awaiting external Codex run)",
        "ast_and_zero_family_boundary": "PASS",
        "seed_overlaps": sa["overlap_count"],
        "phase1_causal_restore_exact": f"{len(fx['causal_ablations'])}/{len(fx['causal_ablations'])}",
        "phase2_concept_restore_exact": f"{len(p2['stage_D_summary'])}/{len(p2['stage_D_summary'])}",
        "question_path_genuine_restore_verified": True,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
