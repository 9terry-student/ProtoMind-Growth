"""Verify the recovered run and summarize world-paired development evidence."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

from p18_m1a.analysis import read, suite

from .analysis import depth_summary, group, legacy_summary, mean
from .resume_v2 import completed_prefix


def recovered(root):
    old_dir, new_dir = root / "depth-v2", root / "depth-v2-resumed"
    manifest = read(old_dir / "intent.json")
    continuation = read(new_dir / "resume_intent.json")
    assert continuation["parent_intent_sha256"] == sha256((old_dir / "intent.json").read_bytes()).hexdigest()
    old = completed_prefix(old_dir, manifest)
    new = completed_prefix(new_dir, manifest)
    assert {str(i): row for i, row in old.items()} == continuation["prior_completed_files"]
    assert not (set(old) & set(new))
    assert set(old) | set(new) == set(range(len(manifest["tasks"])))
    assert {v["file"]: v["sha256"] for v in new.values()} == read(new_dir / "ledger.json")
    rows = [read((old_dir if i in old else new_dir) / v["file"]) for i, v in sorted({**old, **new}.items())]
    return rows, {"original_process": "INTERRUPTED_NO_TERMINAL_LEDGER", "intact_prefix": len(old),
                  "newly_executed_missing_only": len(new), "proven_combined_coverage": len(rows),
                  "original_hashes": old, "continuation_hashes": new}


def verify_failures(root):
    folder = root / "FAILURE_PRESERVATION_20261122"
    manifest = read(folder / "SHA256_MANIFEST.json")
    for name, value in manifest.items():
        hexdigest = value["sha256"] if isinstance(value, dict) else value
        assert sha256((folder / name).read_bytes()).hexdigest() == hexdigest, name
    return {name: len(read(folder / name)["cases"]) for name in manifest if name.startswith("FAILURE")}


def panel_stats(rows):
    result = {}
    for label in ("old_goal_panel", "remap_goal_panel", "requalified_goal_panel"):
        goals = [g for row in rows for g in row[label]]
        executed = [g for g in goals if g["decision"]["action"] is not None]
        result[label] = {"worlds": len(rows), "n_goals": len(goals), "executed": len(executed),
                         "successes": sum(g["delivered"] for g in goals),
                         "wrong_executed": sum(g["signed_delta"] < 0 for g in executed),
                         "below_goal_threshold": sum(not g["delivered"] for g in executed),
                         "old_rule_forecast_wrong_evaluator": sum(g["unguarded_wrong_effect_evaluator"] for g in goals),
                         "attestation_actions": sum(g["sandbox_actions"] for g in goals)}
    result["changes_detected_and_retired"] = sum(r["post_remap_attestation_detected"] for r in rows)
    result["reidentified_new_epoch"] = sum(r["new_certificate_sealed"] for r in rows)
    result["relearning_actions"] = sum(len(r["reidentification_observations"]) for r in rows)
    return result


def legacy_diagnostics(rows):
    out = {}
    for regime, worlds in group(rows, "regime").items():
        arms = {tag: [r["arms"][tag] for r in worlds] for tag in worlds[0]["arms"]}
        result = {"worlds": len(worlds)}
        for tag, quantities in arms.items():
            gs = [g for r in quantities for g in r["goals"]]
            execs = [g for g in gs if g["executions"]]
            bad = sum(s.get("signed_innovation", math.inf) <= 0
                      for g in gs for s in g["trace"] if s["decision"]["decision_mode"] == "QUALIFIED_GOAL")
            steps = [s for g in gs for s in g["trace"]]
            fore = [v for r in quantities for v in r["diagnostics"].values()]
            last_failures = Counter(k for z in fore for q in z["qualification_attempts"] for k, passing in
                                    q["checks"].items() if not passing)
            result[tag] = {"goals": len(gs), "success": sum(g["success"] for g in gs), "executed_goals": len(execs),
                           "abstention": sum(not g["executions"] for g in gs),
                           "bad_qualified_probe_signs": bad, "decision_modes": Counter(s["decision"]["decision_mode"]
                                                                                       for s in steps),
                           "abstention_reasons": Counter(s["decision"]["reason"] for s in steps
                                                        if s["decision"]["action"] is None),
                           "actions_per_success": mean(g["executions"] for g in gs if g["success"]),
                           "fit_match": sum(z["fit_matches_evaluator"] for z in fore),
                           "prediction_mse": mean(z["prediction_mse"] for z in fore),
                           "candidate_generation": sum(z["candidate_generated"] for z in fore),
                           "has_matching_bidirectional_axis": sum(bool(z["bidirectional_inputs"]) for z in fore),
                           "matched_experiment_reached": sum(z["matched_experiment_reached"] for z in fore),
                           "approved": sum(z["approved"] for z in fore), "checks_failed": last_failures,
                           "cpu_seconds": mean(r["cpu_seconds"] for r in quantities),
                           "cost": {k: sum(r["cost"][k] for r in quantities) for k in quantities[0]["cost"]}}
        out[regime] = result
    return out


def budgets(rows):
    result = {}
    for row in rows:
        table = {}
        for tag, r in row["arms"].items():
            outcomes = r["outcomes"]
            table[tag] = {**r["cost"], **{k: outcomes[k] for k in ("success", "conditional_success", "abstention",
                           "wrong_effect_per_goal", "wrong_effect_per_execution", "actions_until_success",
                           "average_failure_cost")}, "scoped_goal_execution_rate": r["scoped_executions"] / len(outcomes["trials"]),
                           "candidate_evaluations": r["model_details"].get("candidate_evaluations"),
                           "flat_fit_calls": r["model_details"].get("fit_calls"), "cpu_seconds": r["cpu_seconds"],
                           "rss_start": r["rss_start"], "rss_end": r["rss_end"], "cumulative_peak": r["cumulative_peak"]}
        result[row["regime"]] = {"worlds": 1, "seed": row["seed"], "total_cap": row["common_total_action_cap"], "arms": table}
    return result


def v7_legacy(root):
    path = root / "e2-sequences-v7"
    ledger = read(path / "ledger.json")
    intents = read(path / "intent.json")
    assert len(ledger) == len(intents["fresh_tasks"]) + 1
    rows = []
    for name, value in ledger.items():
        raw = path / name
        assert sha256(raw.read_bytes()).hexdigest() == value
        rows.append(read(raw))
    assert [rows[0]["seed"], rows[0]["regime"]] == intents["paired_failure_replay"]
    return rows[0], rows[1:]


def goal_noninferiority(rows):
    difference = [(sum(g["success"] for g in r["arms"]["M1B_MATCHED_LEGACY"]["goals"]) -
                   sum(g["success"] for g in r["arms"]["M01_FROZEN"]["goals"])) / 16 for r in rows]
    avg = statistics.mean(difference)
    # Development-only fixed bounded-world diagnostic, paired outcomes lie in [-1, +1].
    return {"worlds": len(difference), "mean_difference": avg,
            "one_sided_hoeffding_lower95": max(-1.0, avg - math.sqrt(2 * math.log(20.0) / len(difference))),
            "illustrative_margin": -0.05}


def summarize(root):
    cases, custody = recovered(root)
    rs = group(suite(root / "resumed-science-v6"), "experiment")
    replay, new = v7_legacy(root)
    return {"phase": "DEVELOPMENT_ONLY", "independent_confirmation": "SCIENTIFIC_HOLD",
            "failure_custody": verify_failures(root), "original_comparison_custody": custody,
            "original_same_cap": depth_summary(cases),
            "original_legacy": legacy_summary(suite(root / "legacy-v2")),
            "E1": panel_stats(rs["E1"]), "E2_v6": legacy_diagnostics(rs["E2"]),
            "E2_v7_failure_replay": legacy_diagnostics([replay]), "E2_v7_fresh": legacy_diagnostics(new),
            "E2_v7_noninferiority": goal_noninferiority(new),
            "E3": depth_summary(rs["E3"]), "original_repeated_integration_v3": depth_summary(suite(root / "integration-v3")),
            "current_same_cap": budgets(suite(root / "guarded-budget-v7"))}


if __name__ == "__main__":
    print(json.dumps(summarize(Path("development-out")), indent=2, allow_nan=False))
