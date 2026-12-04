"""Live recovery from stock agent states with compiled knowledge cleared."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

from fkc001.core.instances import make_prims

from .lineage import HERE, dump, run_arm


REGISTRY = HERE / "registry" / "E2_STORAGE.json"


def reconstruct(world, sid, source, config):
    raw = source.read_bytes()
    lineage = json.loads(raw)
    if (lineage["world"], lineage["seed_id"]) != (world, sid):
        raise ValueError(f"Wrong E1 lineage in {source}")
    ref = lineage["arms"]["INHERIT"]["final"]
    all_records = dict(ref, R=[], bridges=[], R_status="RUNNING", R_passive=0, R_deferred=0)
    active_only = dict(all_records, laws=[a for a in ref["laws"] if
                                        a["kind"] == "axiom" or a["origin"] == "def"])
    world_idx = config["worlds"].index(world)
    seed = config["seed"] + world_idx * 10 + sid
    inputs = [("ALL_RECORDS", all_records), ("ACTIVE_ONLY", active_only)]
    if (sid + world_idx) % 2:
        inputs.reverse()
    k, prims = make_prims(world)
    arms = {}
    for arm, init in inputs:
        arms[arm] = dict(run_arm(k, prims, init, config["arity"], seed, config["cpu_ns"]),
                         supplied_equations=len(init["laws"]))
    return {"world": world, "seed_id": sid, "seed": seed, "reference": ref, "arms": arms,
            "authenticated_by_e1_sha256": hashlib.sha256(raw).hexdigest(), "order": list(arms)}


def run(raw, out):
    config = json.loads(REGISTRY.read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        pending = {
            pool.submit(reconstruct, w, s, raw / f"{w}_s{s}.json", config): f"{w}_s{s}.json"
            for w in config["worlds"] for s in config["seed_ids"]
        }
        for f in as_completed(pending):
            dump(out / pending[f], f.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e1_learner_raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.e1_learner_raw, args.out)
