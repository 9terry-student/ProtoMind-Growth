"""Summarize paired intent-to-plan outcomes with worlds as sampling units."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import log, sqrt
from pathlib import Path

from p18_m1a.development import write
from p18_m1c.evidence import ALPHA


TERMINAL = ("LOCAL_QUALIFIED_GOAL", "QUALIFIED_GOAL", "UNQUALIFIED_GOAL_ABLATION", "UNQUALIFIED_PREDICTED_GOAL")


def load(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def read_cohort(folder):
    completed = load(folder / "manifest.json")
    assert not completed["failures"], completed
    rows = []
    for name, expected in completed["sha256"].items():
        path = folder / name
        assert sha256(path.read_bytes()).hexdigest() == expected, path
        rows.append(load(path))
    return rows


def counts(arm):
    goals = arm["goals"]
    counts = Counter(worlds=1, goals=len(goals), action_cap=arm["cap"],
                     total_actions=arm["actual"], train=arm["training"]["cost"],
                     pregoal_qualification=arm["training"]["acquisition"],
                     cpu_seconds=arm["cpu"], rss_highest_bytes=arm["rss_peak"] or 0,
                     candidate_evaluations=arm["candidate_evaluations"])
    for goal in goals:
        counts.update({
            "success": int(goal["success"]), "abstentions": int(goal["abstention"]),
            "reachable_abstentions": int(goal["abstention"] and goal["oracle_shortest"] is not None),
            "executed_goals": int(goal["executed"] > 0),
            "success_among_executed": int(goal["success"] and goal["executed"] > 0),
            "execution_actions": goal["executed"], "setup_actions": len(goal["setup"]),
            "local_actions": goal["experiment_cost"], "intermediate_violations": int(goal["violation"]),
            "wrong_qualified": goal.get("wrong_qualified", goal.get("qualified_wrong", 0)),
            "local_tests": sum(t.get("event", "LOCAL_TEST") == "LOCAL_TEST" for t in goal["verification"]),
            "reuse": sum(t.get("event") == "REUSE" for t in goal["verification"]),
        })
        for step in goal["trace"]:
            mode = step["decision"].get("decision_mode", "")
            if "post" not in step:
                continue
            if mode.startswith(("UNQUALIFIED", "M01")):
                counts["actions_without_causal_authority"] += 1
            if mode in TERMINAL and step["oracle_signed_effect"] < goal["goal"]["min_delta"]:
                counts["wrong_claimed_terminal"] += 1
            if mode in TERMINAL[:2]:
                counts["qualified_terminal_actions"] += 1
    for key in ("wrong_claimed_terminal", "actions_without_causal_authority", "qualified_terminal_actions"):
        counts.setdefault(key, 0)
    counts["certificates"] = len(arm["certificates"])
    counts["sibling_certificates"] = sum(c["source"] == "CALIBRATED_SIBLING" for c in arm["certificates"])
    assert counts["train"] + counts["execution_actions"] + counts["setup_actions"] + counts["local_actions"] == counts["total_actions"]
    return counts


def summary(worlds):
    out = {}
    by_world = []
    for world in worlds:
        measures = {name: counts(arm) for name, arm in world["arms"].items()}
        by_world.append({"seed": world["seed"], "regime": world["regime"], "arms": measures})
        for name, measure in measures.items():
            group = out.setdefault(name, Counter())
            peak = max(group["rss_highest_bytes"], measure["rss_highest_bytes"])
            group.update(measure)
            group["rss_highest_bytes"] = peak
    for name, group in out.items():
        group["success_rate"] = group["success"] / group["goals"]
        group["conditional_success"] = (group["success_among_executed"] / group["executed_goals"]
                                        if group["executed_goals"] else None)
        group["abstention_rate"] = group["abstentions"] / group["goals"]
        group["nominal_per_world_union_bound_max"] = min(1, 2*ALPHA*max(
            w["arms"][name]["local_tests"] for w in by_world))
    diffs = {}
    for comparator in ("M01_FROZEN", "M1C_FROZEN", "NO_EVIDENCE_REUSE"):
        if comparator not in out:
            continue
        paired = []
        for w in by_world:
            a, b = [w["arms"][key] for key in ("M1D_FULL", comparator)]
            paired.append(a["success"]/a["goals"] - b["success"]/b["goals"])
        mean = sum(paired) / len(paired)
        diffs[comparator] = {"paired_differences": paired, "mean": mean,
                             "one_sided_95_hoeffding_lower": max(-1, mean-sqrt(2*log(20)/len(paired)))}
    return {"arm_totals": out, "by_world": by_world, "paired_differences": diffs}


def main():
    root = Path("dev-out")
    legacy = read_cohort(root / "final-legacy")
    depth = [x["e1"] for x in read_cohort(root / "main-depth")]
    repeats = [x["e1"] for x in read_cohort(root / "main-repeated")]
    life = [x["lifecycle"] for x in read_cohort(root / "main-lifecycle")]
    report = {
        "legacy_e1": summary([x["e1"] for x in legacy]),
        "legacy_e2": summary([x["e2"] for x in legacy]),
        "depth_e1": summary([w for w in depth if w["regime"] == "DEPTH2"]),
        "proxy_e1": summary([w for w in depth if w["regime"] == "STEERABLE_PROXY"]),
        "repeat_e1": summary(repeats),
        "lifecycle": [{"seed": w["seed"], "regime": w["regime"],
                      "phases": [{**p["discovery"], "success": sum(g["success"] for g in p["goals"]),
                                  "goals": len(p["goals"]),
                                  "event_kinds": dict(Counter(e.get("event", e.get("kind", "?"))
                                                              for e in p["events"])),
                                  "ablation": {k: {a: v for a,v in row.items()
                                                   if type(v) in (int, float, bool)}
                                               for k,row in p["inference_ablations"].items()}}
                                 for p in w["phases"]]}
                       for w in life],
    }
    write(root / "summary.json", report)


if __name__ == "__main__":
    main()

