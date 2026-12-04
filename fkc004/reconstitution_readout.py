"""Assess functional reconstitution from archived learning-only outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import process_time_ns

from fkc003.replay import Query

from .assess import replay
from .lineage import dump
from .reconstitution import REGISTRY


def readout(row, samples):
    start = process_time_ns()
    world = row["world"]
    qs = {scope: [Query(**q) for q in values] for scope, values in samples.items()}
    reference = replay(world, row["reference"], qs)
    result = {}
    for arm, trace in row["arms"].items():
        before, after = [replay(world, trace[key], qs) for key in ("bootstrap", "final")]
        result[arm] = {**{k: trace[k] for k in ("supplied_equations", "allocated_cpu_ns",
                                              "actual_cpu_ns", "setup_cpu_ns")},
                       "bootstrap": before["workloads"], "final": after["workloads"],
                       "final_native_level": trace["final"]["levels"],
                       "lost_from_reference": {scope: sorted(set(ref["FULL"]) - set(
                           after["workloads"][scope]["FULL"])) for scope, ref in
                                                reference["workloads"].items()}}
    active, all_records = (result[k] for k in ("ACTIVE_ONLY", "ALL_RECORDS"))
    all_only = {scope: sorted(set(values["FULL"]) - set(active["final"][scope]["FULL"]))
                for scope, values in all_records["final"].items()}
    active_only = {scope: sorted(set(values["FULL"]) - set(all_records["final"][scope]["FULL"]))
                   for scope, values in active["final"].items()}
    smaller = active["supplied_equations"] < all_records["supplied_equations"]
    return {"arms": result, "world": world, "seed_id": row["seed_id"],
            "reference": reference["workloads"], "active_only_decisions": active_only,
            "all_records_only_decisions": all_only,
            "old_parity_with_smaller_input": smaller and not all_only["old"],
            "evaluator_cpu_ns": process_time_ns() - start}


def run(learner, e1_learner, e1_assessment, out):
    config = json.loads(REGISTRY.read_bytes())
    groups = {w: {} for w in config["worlds"]}
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {}
        for w, rows in groups.items():
            samples = json.loads((e1_assessment / f"{w}_workload.json").read_bytes())
            for s in config["seed_ids"]:
                name = f"{w}_s{s}.json"
                job = json.loads((learner / name).read_bytes())
                original = (e1_learner / name).read_bytes()
                if job["authenticated_by_e1_sha256"] != hashlib.sha256(original).hexdigest():
                    raise ValueError(f"E1 lineage digest mismatch for {name}")
                if job["reference"] != json.loads(original)["arms"]["INHERIT"]["final"]:
                    raise ValueError(f"E2 reference mismatch for {name}")
                futures[pool.submit(readout, job, samples)] = rows, str(s)
        for f in as_completed(futures):
            rows, seed = futures[f]
            rows[seed] = f.result()
    result = {w: {"seeds": dict(sorted(rows.items())),
                  "old_parity_signal": sum(r["old_parity_with_smaller_input"]
                                           for r in rows.values()) >= 2}
              for w, rows in groups.items()}
    dump(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("learner_raw", type=Path)
    parser.add_argument("e1_learner_raw", type=Path)
    parser.add_argument("e1_assessment_raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.learner_raw, args.e1_learner_raw, args.e1_assessment_raw, args.out)
