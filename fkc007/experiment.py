"""Paired tool-use experiment from the preceding authenticated lineages."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from zipfile import ZipFile

from fkc004.lineage import ROOT, dump, manifest, read_verified

from .search import episode


WORLD = "T3_000001022"
REGISTRY = Path(__file__).parent / "registry/E1_GUIDANCE.json"


def parent_record(seed_id):
    folder = ROOT / "fkc006/results"
    hashes = manifest(folder / "SHA256SUMS")
    rows = []
    for filename, name in (("e1_learner_raw.zip", f"learner/{WORLD}_s{seed_id}.json"),
                           ("e2_learner_raw.zip", f"inheritance/s{seed_id}.json")):
        read_verified(folder / filename, hashes[filename])
        with ZipFile(folder / filename) as z:
            rows.append(json.loads(z.read(name)))
    first, second = rows
    if any((r["world"], r["seed_id"]) != (WORLD, seed_id) for r in rows) or first["source"] != second["source"]:
        raise ValueError("Inconsistent archive lineage")
    confirmed = [x for r, a in ((first, "FAMILY"), (second, "CARRY"))
                 for x in r["arms"][a]["trials"] if x["confirmed"]]
    equations = [x["equation"] for x in first["observed_relations"] + confirmed]
    prefix = first["prefix"]["TOOLS"]
    historical_relations = (
        sum(prefix[k] for k in ("setup_cpu_ns", "observation_cpu_ns", "candidate_index_cpu_ns"))
        + first["arms"]["FAMILY"]["total_cpu_ns"] + second["common_reconstruction_cpu_ns"]
        + second["arms"]["CARRY"]["total_cpu_ns"]
    )
    return {"vocabulary": first["source"], "relations": equations,
            "tool_acquisition_ns": first["parent_acquisition_cpu_ns"],
            "relation_acquisition_ns": historical_relations}


def run_seed(i, cfg):
    parent = parent_record(i)
    names = cfg["arms"]
    offset = i % len(names)
    result = {}
    for name in names[offset:] + names[:offset]:
        budget = cfg["cpu_ns"]
        if name == "COLD_REINVEST":
            budget += parent["tool_acquisition_ns"] + parent["relation_acquisition_ns"]
        result[name] = episode(WORLD, parent["vocabulary"], parent["relations"], name,
                               cfg["seed"] + i, budget, cfg)
    return {"world": WORLD, "seed_id": i, "parent": parent, "arms": result}


def run(out):
    cfg = json.loads(REGISTRY.read_bytes())["learning"]
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(run_seed, i, cfg): i for i in cfg["seed_ids"]}
        for f in as_completed(jobs):
            dump(out / f"s{jobs[f]}.json", f.result())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
