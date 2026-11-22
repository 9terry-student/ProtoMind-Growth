"""Verified development summaries with conservative world-level confidence bounds."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import subprocess

from p18_m1a.analysis import suite
from p18_m1a.confirmation_design import paired_lower


BASE = "99bef1fb6254e4ceb3546fa5ada41b048bf29750"


def mean(values):
    seen = [v for v in values if v is not None]
    return statistics.mean(seen) if seen else None


def group(rows, field):
    return {key: [row for row in rows if row[field] == key] for key in sorted({r[field] for r in rows})}


def goals(frames):
    return {key: mean(f[key] for f in frames) for key in
            ("success", "conditional_success", "abstention", "wrong_effect_per_goal", "wrong_effect_per_execution",
             "average_failure_cost", "actions_until_success")}


def arm_phase(frames):
    result = goals([f["goal_results"] for f in frames])
    result["n_worlds"] = len(frames)
    result["action_cost"] = {key: mean(f["action_cost"].get(key, 0) for f in frames) for key in
                             ("DISCOVERY", "INTERVENTION", "GOAL", "ENVIRONMENT_GOAL_SETUP")}
    result["total_cpu_seconds"] = sum(f["cost"]["cpu_seconds"] for f in frames)
    result["cpu_seconds_mean"] = mean(f["cost"]["cpu_seconds"] for f in frames)
    result["rss_delta_mean"] = mean(f["cost"]["rss_end"] - f["cost"]["rss_start"] for f in frames)
    result["cumulative_process_peak_max"] = max(f["cost"]["process_peak_working_set"] or 0 for f in frames)
    result["candidate_evaluations"] = mean(f["knowledge"].get("candidate_evaluations") for f in frames)
    result["fit_calls"] = mean(f["knowledge"].get("fit_calls") for f in frames)
    if "records" in frames[0]:
        result["checkpoint_matching"] = sum(f["checkpoint_equal"] for f in frames)
        result["checkpoint_bytes_mean"] = mean(f["checkpoint_bytes"] for f in frames)
        for key in ("lower_found", "reified", "upper_found", "upper_reuse", "upper_qualified", "source_qualified",
                    "source_revision", "independent_1d", "independent_2d"):
            result[key] = sum(f["knowledge"][key] for f in frames)
    return result


def per_world_integrity(row):
    first, second = row["arms"]["M1B_FULL"]
    truth = row["evaluator_truth"]
    source, upper = truth["source"], set(truth["upper"])
    phases = []
    for frame in (first, second):
        executed = [g for g in frame["goal_results"]["trials"] if g["success"]
                    and g["decision"]["decision_mode"] == "QUALIFIED_GOAL"]
        used = {g["goal"][0] for g in executed if any(ref[0] == source for ref in g["decision"]["depends_on"])}
        phases.append({"goal_targets_via_reused_qualified_record": len(used),
                       "traceable_uses": sum(len(r["reuse_log"]) for r in frame["records"].values()),
                       "ablation": {arm: goals([r]) for arm, r in frame.get("ablations", {}).items()}})
    new = second["events"][len(first["events"]):]
    source_hold = [e for e in new if e["claim"] == source and e["event"] == "HOLD"]
    deps_hold = [e for e in new if e["claim"] in upper and e["event"] == "HOLD"]
    requalified = [e for e in new if e["claim"] in upper and e["event"] == "ACTION_QUALIFICATION"
                   and e["result"]["qualified"]]
    independence = {key: first["records"].get(key) is not None and
                    first["records"][key]["revision_id"] == second["records"].get(key, {}).get("revision_id") and
                    second["records"][key]["status"] == "LIVE"
                    for key in (truth["unrelated_1d"], truth["independent"])}
    src_revision_before = first["knowledge"]["source_revision"]
    src_revision_after = second["knowledge"]["source_revision"]
    steps = [trial["step"] for block in second["trials"][len(first["trials"]):]
             for routes in block["blocks"] for path in routes.values() for trial in path]
    curve = first["experience_curve"]
    start = min((e["step"] for e in first["events"] if e["claim"] == source and e["event"] == "REIFIED"), default=None)
    first_b = min((e["step"] for e in first["events"] if e["claim"] in upper and e["event"] == "PREDICTIVE_APPROVAL"),
                  default=None)
    extra = None if start is None or first_b is None else sum(
        start < r[0] <= first_b and r[2]["decision_mode"] == "DISCOVERY" for r in first["experience"])
    return {"seed": row["seed"], "regime": row["regime"], "phases": phases,
            "source_hold": source_hold, "dependent_holds": deps_hold,
            "directly_cascading_holds": sum(e["reason"] == "DEPENDENCY_HOLD" for e in deps_hold),
            "requalified_upper": len(requalified), "independence": independence,
            "replacement": src_revision_after > src_revision_before > 0,
            "phase2_trial_interactions": len(steps),
            "additional_observations_source_to_first_upper": extra,
            "cold_curve": curve}


def depth_summary(rows):
    result = {}
    for regime, cases in group(rows, "regime").items():
        arms = list(cases[0]["arms"])
        per_world = [per_world_integrity(r) for r in cases]
        result[regime] = {
            "phases": [{a: arm_phase([r["arms"][a][phase] for r in cases]) for a in arms} for phase in range(2)],
            "worlds": per_world,
            "transfer": {name: goals([r["arms"]["M1B_FULL"][0][name] for r in cases])
                         for name in ("DISTRIBUTION_NOISE", "UNMAPPED_LAYOUT")},
            "source_to_upper_mean_added_observations": mean(
                item["additional_observations_source_to_first_upper"] for item in per_world),
        }
    return result


def lower_binary(x, y):
    plus = sum(a and not b for a, b in zip(x, y, strict=True))
    minus = sum(b and not a for a, b in zip(x, y, strict=True))
    return {"n": len(x), "favorable_discordance": plus, "adverse_discordance": minus,
            "point_difference": (plus - minus) / len(x),
            "conservative_lower95": float(paired_lower(plus, minus, len(x), 0.05))}


def legacy_summary(rows):
    grouped = group(rows, "setting")
    table = {}
    for regime, subset in grouped.items():
        table[regime] = {"n": len(subset)}
        for mode in ("M01_FROZEN", "M1B_FULL"):
            cooked = [r["arms"][mode] for r in subset]
            keys = cooked[0].keys() & {"p1_1d", "p1_2d", "both", "recovery", "unaffected", "false_revision", "joint",
                                      "goal_success", "active_2d", "predictive_only", "xor_found", "goal_abstention"}
            table[regime][mode] = {key: mean(x[key] for x in cooked) for key in sorted(keys)}
    mixed = [r["arms"] for r in rows if "p1_1d" in r["arms"]["M01_FROZEN"]]
    binary = {}
    for metric in ("p1_1d", "p1_2d", "recovery", "unaffected"):
        binary[metric] = lower_binary([r["M1B_FULL"][metric] for r in mixed],
                                      [r["M01_FROZEN"][metric] for r in mixed])
    delta = [r["M1B_FULL"]["goal_success"] - r["M01_FROZEN"]["goal_success"] for r in mixed]
    confidence = max(-1.0, statistics.mean(delta) - math.sqrt(2 * math.log(1 / 0.05) / len(delta)))
    return {"table": table, "paired_diagnostics": binary, "world_goal_noninferiority_diagnostic": {
        "n": len(delta), "margin": -0.05, "mean_difference": statistics.mean(delta),
        "one_sided_hoeffding_lower95": confidence,
    }}


def custody():
    frozen = ["p18_m01_safety/artifacts/CONFIRMATION_RESULT_M01.json",
              "p18_m01_safety/artifacts/CONFIRMATION_FREEZE_M01.json", "p18_m1a/artifacts/DEVELOPMENT_RECEIPT.json"]
    result = {}
    for p in frozen:
        blob = subprocess.check_output(["git", "show", f"{BASE}:{p}"])
        local = Path(p).read_bytes()
        assert blob == local, p
        result[p] = sha256(blob).hexdigest()
    status = subprocess.check_output(["git", "diff", "--name-status", BASE], text=True).splitlines()
    assert all(line.startswith("A\t") and ("p18_m1b/" in line or "docs/P18_M1B_" in line) for line in status)
    return {"hashes": result, "new_entries_only": True, "branch_diff": status}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    found = {"depth": depth_summary(suite(folder / "depth-v2")), "legacy": legacy_summary(suite(folder / "legacy-v2")),
             "frozen_custody": custody(), "independent_confirmation": "HOLD"}
    if (folder / "integration-v3" / "ledger.json").is_file():
        found["integration_v3"] = depth_summary(suite(folder / "integration-v3"))
    print(json.dumps(found, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
