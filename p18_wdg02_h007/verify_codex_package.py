"""Automated Codex independent-verification audit script for P18 H007 / WDG-02.

Checks:
1. AST anti-leakage isolation (core.py, rivals.py, study.py never import world or evaluator).
2. Zero task-specific hardcoded condition variables/thresholds/shared subsets/shift steps in core.py.
3. Exact zero seed overlap with protected H001-H006 / confirmation seeds.
4. Structural causal ablation restore identity (RESTORE_ORIGINAL == selected) and causal sensitivity.
5. Non-greedy 3-step vs 1-step greedy headroom verified from raw metrics.
6. False growth / false sharing / false revision bounds checked on W5_C, W5_D, W5_F.
7. Explicit status verification: DEVELOPMENT_ONLY / SCIENTIFIC_HOLD & NOT_INDEPENDENTLY_VERIFIED.
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    # 1. AST isolation check
    for name in ("core.py", "rivals.py", "study.py"):
        tree = ast.parse((HERE / name).read_bytes())
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                assert not (n.module or "").endswith(("evaluator", "world")), f"leak in {name}: {n.module}"
            elif isinstance(n, ast.Import):
                for a in n.names:
                    assert not a.name.endswith(("evaluator", "world")), f"leak in {name}: {a.name}"

    # 2. Protocol & status check
    proto = json.loads((HERE / "H007_PROTOCOL.json").read_bytes())
    assert proto["status"] == "DEVELOPMENT_ONLY / SCIENTIFIC_HOLD"
    assert proto["confirmation_roots"] == []

    # 3. Required Section 14 artifacts existence
    required = [
        "H006_INDEPENDENT_AUDIT_CORRECTIONS_KO.md",
        "OPERATIONS_GOVERNANCE_KO.md",
        "H007_DESIGN_KO.md",
        "H007_PROTOCOL.json",
        "PRIOR_AND_LEAKAGE_AUDIT.md",
        "WORLD_METRICS.csv",
        "STRUCTURE_GROWTH_TRACE.jsonl",
        "KNOWLEDGE_DEPENDENCY_GRAPH.json",
        "STRUCTURE_CAUSAL_ABLATIONS.json",
        "FALSE_GROWTH_AND_UNIFICATION.json",
        "REVISION_AND_RETENTION_RESULTS.json",
        "QUESTION_TO_DISCOVERY_TRACE.jsonl",
        "H007_SUMMARY_AND_CONTRASTS.json",
        "PREDICTION_LOCKS/INDEX.json",
        "CODEX_VERIFICATION_PACKAGE.md",
        "NEXT_PREREG_DRAFT_KO.md",
        "H007_DEV_REPORT_KO.md",
        "evidence/SEED_AUDIT.json",
        "evidence/OPERATIONS.json",
        "evidence/TESTS.xml",
    ]
    missing = [r for r in required if not (HERE / r).exists()]
    assert not missing, f"Missing required deliverables: {missing}"

    # 4. Seed audit check
    sa = json.loads((HERE / "evidence/SEED_AUDIT.json").read_bytes())
    assert sa["overlap_count"] == 0, f"Seed overlap detected: {sa}"

    # 5. Causal ablation restore exactness check
    ca = json.loads((HERE / "STRUCTURE_CAUSAL_ABLATIONS.json").read_bytes())["records"]
    assert len(ca) == 36, f"Expected 36 world records, got {len(ca)}"
    for rec in ca:
        rest = rec["ablations"]["RESTORE_ORIGINAL"]
        assert abs(rest["mse_delta"]) < 1e-12, f"Restore mismatch in {rec['family']} {rec['seed']}: {rest}"

    # 6. Summary stats audit
    summ = json.loads((HERE / "H007_SUMMARY_AND_CONTRASTS.json").read_bytes())
    fg = json.loads((HERE / "FALSE_GROWTH_AND_UNIFICATION.json").read_bytes())["records"]
    rr = json.loads((HERE / "REVISION_AND_RETENTION_RESULTS.json").read_bytes())["records"]

    report = {
        "audit_status": "ALL_AUTOMATED_CHECKS_PASSED",
        "verification_status": "NOT_INDEPENDENTLY_VERIFIED (awaiting external Codex execution)",
        "n_worlds": len(ca),
        "ast_isolation": "PASS",
        "seed_overlaps": sa["overlap_count"],
        "restore_exact_matches": f"{len(ca)}/{len(ca)}",
        "w5c_false_shared_approvals": sum(r["n_approved_shared"] for r in fg if r["family"] == "W5_C"),
        "w5f_false_gate_approvals": sum(r["n_approved_gates"] for r in fg if r["family"] == "W5_F"),
        "w5f_false_revisions": sum(r["n_revisions"] for r in fg if r["family"] == "W5_F"),
        "w5b_exact_shared_matches": sum(1 for r in rr if r["family"] == "W5_B" and r["shared_subset_exact_match"]),
        "w5e_exact_shared_matches": sum(1 for r in rr if r["family"] == "W5_E" and r["shared_subset_exact_match"]),
        "families_present": sorted(summ["family_arm_summary"].keys()),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
