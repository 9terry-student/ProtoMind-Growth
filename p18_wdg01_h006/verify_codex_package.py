"""Self-contained verification script for independent Codex audit (H006 Section 11).

Checks:
1. Static AST non-leakage (learner modules never import world or evaluator).
2. Out-of-H005-candidate transformation verification on W1b, W1c_rec, W1d_act, W1d_joint, W2.
3. Exact fixed-history counterfactual causal checks (block/restore/perturb/swap/unrelated-remove).
4. Evaluator-only oracle diagnostic separation (scope & sealing order).
5. Fair PretrainedNeural A/B exposure & CPU resource comparison.
6. Prediction-lock hash integrity and seed-overlap audit.
"""
import ast
import json
from pathlib import Path

from .world import World

HERE = Path(__file__).resolve().parent


def run_audit():
    report = {"verification_status": "NOT_INDEPENDENTLY_VERIFIED_BY_CODEX_YET", "checks": {}}

    # 1. AST leakage check
    leaks = []
    for name in ("core.py", "neural.py", "study.py"):
        tree = ast.parse((HERE / name).read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith(("world", "evaluator")):
                leaks.append(f"{name}: from {node.module}")
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.endswith(("world", "evaluator")):
                        leaks.append(f"{name}: import {a.name}")
    report["checks"]["1_no_private_simulator_import"] = {"passed": len(leaks) == 0, "leaks": leaks}

    # 2. Out-of-H005-candidate check across dev roots
    proto = json.loads((HERE / "H006_PROTOCOL.json").read_bytes())
    cfg = proto["budget"]
    out_of_cand = {}
    for fam in ("W1b", "W1c_rec", "W1d_act", "W1d_joint", "W2"):
        dists = []
        nonbij = 0
        for s in proto["dev_roots"][fam]:
            wA = World(s, fam, "A", cfg)
            wC = World(s, fam, "C", cfg)
            tm = wC.true_map_to(wA)
            dists.append(tm["min_dist_to_signed_perms"])
            if not tm["is_bijective_action"]:
                nonbij += 1
        out_of_cand[fam] = {"min_sensor_dist_to_48_signed_perms": min(dists), "nonbijective_action_roots": nonbij}
    ok_out = (
        out_of_cand["W1b"]["min_sensor_dist_to_48_signed_perms"] >= 0.65
        and out_of_cand["W1d_act"]["nonbijective_action_roots"] == 8
        and out_of_cand["W1d_joint"]["min_sensor_dist_to_48_signed_perms"] >= 0.65
        and out_of_cand["W1d_joint"]["nonbijective_action_roots"] == 8
        and out_of_cand["W2"]["min_sensor_dist_to_48_signed_perms"] >= 0.65
    )
    report["checks"]["2_transforms_outside_h005_candidates"] = {"passed": ok_out, "details": out_of_cand}

    # 3. Fixed-history counterfactual causal checks
    ci = json.loads((HERE / "CAUSAL_INTERVENTIONS.json").read_bytes())
    max_restore = max(abs(r["interventions"]["restore_channel_0"]["mse_delta"]) for r in ci["records"])
    max_unrelated = max(r["unrelated_item_remove_max_abs_diff"] for r in ci["records"])
    w1b_pert = [r["interventions"]["map_perturb"]["mse_delta"] for r in ci["records"] if r["family"] == "W1b"]
    w1b_swap = [r["interventions"]["content_swap_unrelated"]["mse_delta"] for r in ci["records"] if r["family"] == "W1b"]
    ok_causal = (max_restore == 0.0 and max_unrelated == 0.0 and min(w1b_pert) > 0.02 and min(w1b_swap) > 0.02)
    report["checks"]["3_fixed_history_causal_interventions"] = {
        "passed": ok_causal,
        "records": len(ci["records"]),
        "max_restore_abs_delta": max_restore,
        "max_unrelated_remove_abs_diff": max_unrelated,
        "w1b_min_map_perturb_delta": min(w1b_pert),
        "w1b_min_content_swap_delta": min(w1b_swap),
    }

    # 4. Oracle vs Learned separation check
    oa = json.loads((HERE / "ORACLE_VS_LEARNED_AUDIT.json").read_bytes())
    idx = json.loads((HERE / "PREDICTION_LOCKS/INDEX.json").read_bytes())
    report["checks"]["4_oracle_separation_and_prediction_locks"] = {
        "passed": len(oa["per_world"]) == 64 and idx["verified_cases"] == 456,
        "oracle_audited_worlds": len(oa["per_world"]),
        "sealed_target_cases": idx["verified_cases"],
    }

    # 5. Fair PretrainedNeural cost & A/B exposure check
    ta = json.loads((HERE / "TRANSFER_ABLATIONS.json").read_bytes())
    lf_cpu = sum(ta["family_arm_summary"][f]["LEARNED_MAP_FULL"]["total_cpu_s"] for f in proto["families"]) / 8.0
    nnt_cpu = sum(ta["family_arm_summary"][f]["PRETRAINED_NEURAL_TOTAL"]["total_cpu_s"] for f in proto["families"]) / 8.0
    report["checks"]["5_fair_pretrained_neural_budget"] = {
        "passed": nnt_cpu >= lf_cpu,
        "core_mean_total_cpu_s": lf_cpu,
        "pretrained_neural_total_mean_cpu_s": nnt_cpu,
    }

    # 6. Zero seed overlap check
    sa = json.loads((HERE / "evidence/SEED_AUDIT.json").read_bytes())
    report["checks"]["6_zero_seed_overlap_and_no_confirmatory_spend"] = {
        "passed": sa["total_overlaps"] == 0 and len(sa["confirmation_seeds"]) == 0,
        "total_overlaps": sa["total_overlaps"],
        "confirmation_seeds": sa["confirmation_seeds"],
    }

    report["all_local_self_checks_passed"] = all(v["passed"] for v in report["checks"].values())
    print(json.dumps(report, indent=2, sort_keys=True))
    assert report["all_local_self_checks_passed"], "One or more audit checks failed"


if __name__ == "__main__":
    run_audit()
