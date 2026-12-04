"""Deterministic aggregation of FKC-003 E1 replay and pairwise retention."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from .replay import REGISTRY


def summarize(raw):
    config = json.loads(REGISTRY.read_text(encoding="utf-8"))
    runs = {}
    for world, histories in config["instances"].items():
        for history in histories:
            for seed in config["condition_seeds"]:
                key = world, history, seed
                runs[key] = json.loads((raw / f"{world}_{history}_s{seed}.json").read_text())
    by_group = {}
    primary = {"H1_reuse": [], "H2_pruning": []}
    for world, histories in config["instances"].items():
        for hist in histories:
            snapshots = []
            for seed in config["condition_seeds"]:
                row = runs[world, hist, seed]
                earlier = runs[world, "FKC2", seed]
                metrics = {"seed": seed, "memory": len(row["arms"]["FULL_M"]),
                           "rank_calibration_cpu_ns": row["rank_calibration_cpu_ns"],
                           "R_status": row["R_status"], "certified_levels": row["certified_levels"]}
                for scope, arms in row["workloads"].items():
                    full = set(arms["FULL_M"]["ids"])
                    prior = set(earlier["workloads"][scope]["FULL_M"]["ids"])
                    metrics[scope] = {"history_gained": len(full - prior), "history_lost": len(prior - full),
                                      "arms": {name: {**{k: data[k] for k in
                                                  ("decided", "median_cpu_ns", "budget")},
                                              "memory_size": len(row["arms"][name]),
                                              "lost_vs_full": len(full - set(data["ids"])),
                                              "gained_vs_full": len(set(data["ids"]) - full)}
                                               for name, data in arms.items()}}
                gaps = Counter("theory" if x["countermodel"] else "inference" if x["proved_by_egraph"]
                               else "unresolved" for x in row["frontier_gap_audit"].values())
                metrics["gaps"] = {name: gaps[name] for name in ("theory", "inference", "unresolved")}
                metrics["gaps_closed_by_full"] = dict(Counter(
                    ("theory" if x["countermodel"] else "inference" if x["proved_by_egraph"]
                     else "unresolved") for i, x in row["frontier_gap_audit"].items()
                    if int(i) in row["workloads"]["frontier"]["FULL_M"]["ids"]))
                a = metrics["frontier"]["arms"]
                full, ranked = a["FULL_M"], a["RANKED"]
                random_cover = median(a[f"RANDOM_{i}"]["decided"] for i in range(3))
                metrics["H1_reuse"] = full["decided"] - a["R"]["decided"] >= 8
                metrics["H2_pruning"] = (ranked["decided"] >= random_cover and ranked["lost_vs_full"] <= 3
                                         and full["median_cpu_ns"] > 0
                                         and ranked["median_cpu_ns"] <= 0.8 * full["median_cpu_ns"])
                snapshots.append(metrics)
            by_group[f"{world}/{hist}"] = snapshots
            if hist == config["primary_history"] and world in config["primary_instances"]:
                for hypothesis, passing in primary.items():
                    if all(row[hypothesis] for row in snapshots):
                        passing.append(world)
    return {"execution": json.loads((raw / "execution.json").read_text()), "snapshots": len(runs),
            "hypotheses": {h: {"passes": p, "support": len(p) >= 4} for h, p in primary.items()},
            "groups": by_group}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = summarize(args.raw)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "groups"}, indent=2))
