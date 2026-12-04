"""Independently verify relationship inheritance on unused bindings."""
import argparse
import json
from pathlib import Path
from time import process_time_ns

from fkc004.lineage import dump

from .continuation import REGISTRY, previous_learner
from .experiment import REGISTRY as FIRST_REGISTRY
from .readout import read_lineage


def summarize(raw, capacity):
    start = process_time_ns()
    config = json.loads(FIRST_REGISTRY.read_bytes())["learning"]
    study = json.loads(REGISTRY.read_bytes())
    results = {}
    for s in config["seed_ids"]:
        first = previous_learner(s)
        row = json.loads((raw / f"s{s}.json").read_bytes())
        if row["seed_id"] != s or row["observed_relations"] != first["observed_relations"]:
            raise ValueError("The continuation did not start from the registered observations")
        old = [f for arm in first["arms"].values() for f in arm["trials"]]
        checked = read_lineage(row, capacity, config, prior_by_arm={"CARRY": first["arms"]["FAMILY"]["trials"]},
                               excluded=old, contrast=("CARRY", "RESET"))
        a, b = (checked["arms"][name].get("confirmed", 0) for name in ("CARRY", "RESET"))
        checked["carry_confirmed_advantage"] = a-b
        checked["registered_carry_win"] = a-b >= study["paired_gain_minimum"]
        checked["common_reconstruction_cpu_ns"] = row["common_reconstruction_cpu_ns"]
        checked["parent_relation_episode_cpu_ns"] = row["parent_relation_episode_cpu_ns"]
        results[str(s)] = checked
    return {"seeds": results, "registered_signal": sum(r["registered_carry_win"] for r in results.values()) >= 2,
            "assessment_cpu_ns": process_time_ns() - start}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("capacity", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    dump(args.out, summarize(args.raw, json.loads(args.capacity.read_bytes())))
