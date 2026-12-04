"""Registered aggregation for FKC-004, with seed-level decision and evidence counts."""
import argparse
import json
from pathlib import Path

from .lineage import REGISTRY, dump


def arm_summary(row):
    costs = {k: row[k] for k in ("allocated_cpu_ns", "actual_cpu_ns", "setup_cpu_ns")}
    novelty = row["novel_small_model"]
    return {
        **costs, "sizes_before": row["sizes_before"], "sizes_after": row["sizes_after"],
        "native_arity_certified": all(level["certified"] for level in row["native_level"].values()),
        "native_events": row["native_events"],
        "primitive_laws_audited": len(novelty["law_indices"]),
        "witnessed_beyond_parent": novelty["laws_with_witness"],
        "witnessed_against_ancestor_hall": len(row["hall_ancestor_violations"]),
        "unifying_laws": len(row["consolidation"]),
        "unifying_laws_with_demotions": sum(bool(x["demoted_during_continuation"])
                                            for x in row["consolidation"]),
        "strict_unseen": len(row["strict_unseen"]),
        "strict_unseen_uses_sixth": len(row["strict_unseen_uses_sixth"]),
        "scopes": {scope: {
            "bootstrap_FULL": len(row["bootstrap"]["workloads"][scope]["FULL"]),
            "final_FULL": len(row["final"]["workloads"][scope]["FULL"]),
            "final_R": len(row["final"]["workloads"][scope]["R"]),
            "lost_from_parent": len(effect["lost_from_parent"]),
            "gained_over_parent": len(effect["gained_over_parent"]),
        } for scope, effect in row["effects"].items()},
    }


def summarize(raw, assessed):
    registry = json.loads(REGISTRY.read_bytes())
    worlds = {}
    for world in registry["learning"]["worlds"]:
        rows = {}
        for seed in registry["learning"]["seed_ids"]:
            name = f"{world}_s{seed}.json"
            src = json.loads((raw / name).read_bytes())
            measured = json.loads((assessed / name).read_bytes())
            if (src["world"], src["seed_id"]) != (measured["world"], measured["seed_id"]):
                raise ValueError(f"Raw and evaluated lineage disagree for {name}")
            arms = {k: arm_summary(v) for k, v in measured["arms"].items()}
            parent_cpu = measured["parent_episode_cpu_ns"]
            if arms["REALLOCATE"]["allocated_cpu_ns"] != arms["INHERIT"]["allocated_cpu_ns"] + parent_cpu:
                raise ValueError(f"Total allocation mismatch for {name}")
            novel = arms["INHERIT"]["strict_unseen"]
            pass_delta = all(novel - arms[a]["strict_unseen"] >= 4 for a in ("ANCESTOR", "REALLOCATE"))
            rows[str(seed)] = {
                "arms": arms, "pass_development_signal": pass_delta,
                "strict_unseen_headroom": len(measured["eligible_unseen"]),
                "unseen_considers_sixth_variable": len(measured["unseen_uses_sixth"]),
                "parent_coverage": {k: len(v["FULL"]) for k, v in
                                    measured["baseline"]["parent"]["workloads"].items()},
                "hall_reference": {k: v["status"] for k, v in measured["hall_reference"].items()},
                "parent_episode_cpu_ns": parent_cpu, "evaluator_cpu_ns": measured["evaluator_cpu_ns"],
            }
        worlds[world] = {
            "seeds": rows,
            "development_signal": sum(r["pass_development_signal"] for r in rows.values()) >= 2,
        }
    return {"study_status": registry["scope"], "worlds": worlds,
            "execution": json.loads((raw / "execution.json").read_bytes())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("learner_raw", type=Path)
    parser.add_argument("assessment_raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    dump(args.out, summarize(args.learner_raw, args.assessment_raw))
