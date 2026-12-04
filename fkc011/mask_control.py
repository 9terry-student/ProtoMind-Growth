"""Separate paid organization from the effect of reducing alphabet size."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
from time import process_time_ns
from zipfile import ZipFile

from fkc004.lineage import dump
from fkc006.observations import restore
from fkc007.search import Search
from fkc008.readout import checked_experience
from fkc010.source import WORLD, states

from .learner import Active, native_catalog
from .readout import Independent
from .trial import PHASE


D1 = PHASE / "registry/D1_MASK_CONTROL.json"


def test(i, snapshot, omitted, cfg):
    results = {}
    order = cfg["arms"][i:] + cfg["arms"][:i]
    seed = cfg["seed"] + i
    for arm in order:
        start = process_time_ns()
        agent = restore(WORLD, snapshot, seed, cfg)
        active = set(agent.syms())
        if arm == "SAFE":
            active, _, _ = native_catalog(agent, cfg["arity"], True)
        elif arm == "RANDOM":
            active.difference_update(Random(seed + 300).sample([c["sym"] for c in agent.concepts], omitted))
        ready = process_time_ns()
        search = Search(Active(agent, active), None, "ADAPTIVE", seed, cfg)
        search.explore(start + cfg["cpu_ns"])
        end = process_time_ns()
        results[arm] = {"active": sorted(active), "setup_cpu_ns": ready-start,
                        "actual_cpu_ns": end-start, "record": search.record()}
    return {"seed_id": i, "arms": results, "mask_cardinality_e1": omitted}


def run(source):
    cfg = json.loads(D1.read_bytes())
    data = source.read_bytes()
    if sha256(data).hexdigest() != cfg["source_sha256"]:
        raise ValueError("Wrong E1 source archive")
    with ZipFile(BytesIO(data)) as z, ProcessPoolExecutor(max_workers=3) as pool:
        jobs = []
        for i, inventory, _ in states():
            e1 = json.loads(z.read(f"learner/s{i}.json"))
            k = len(e1["arms"]["NOVEL_FULL"][0]["starting_active"])
            m = len(e1["arms"]["NOVEL_ORGANIZE"][0]["starting_active"])
            jobs.append(pool.submit(test, i, inventory["LATE"], k-m, cfg["learning"]))
        return {"rows": [j.result() for j in jobs]}


def readout(raw):
    start = process_time_ns()
    independent = Independent()
    config = json.loads(D1.read_bytes())["learning"]
    results = {}
    for i, inventory, _ in states():
        entry = raw["rows"][i]
        if entry["seed_id"] != i:
            raise ValueError("Incorrect D1 lineage")
        ops = independent.ops(inventory["LATE"])
        full = independent.space(ops, 6)
        arms = {}
        for name, row in entry["arms"].items():
            a = set(row["active"])
            recorded, _ = checked_experience(row["record"], independent.k, config["arity"], ops)
            held = independent.space(ops, 6, a)
            arms[name] = {"classes": len(recorded), "loss6": len(full-held),
                          "omitted": sorted(set(range(len(ops))) - a),
                          "setup_cpu_ns": row["setup_cpu_ns"], "actual_cpu_ns": row["actual_cpu_ns"],
                          "proposals": row["record"]["counts"]["proposals"],
                          "checkpoints": row["record"]["checkpoints"]}
        matched = len(arms["SAFE"]["omitted"]) == len(arms["RANDOM"]["omitted"]) == entry["mask_cardinality_e1"]
        results[str(i)] = {"arms": arms, "size_matched": matched,
                           "safe_paid_win": matched and not arms["SAFE"]["loss6"]
                           and 100*arms["SAFE"]["classes"] >= 105*arms["FULL"]["classes"]}
    return {"seeds": results, "paid_breadth_signal": sum(s["safe_paid_win"] for s in results.values()) >= 2,
            "assessment_cpu_ns": process_time_ns() - start}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = run(a.source)
    dump(a.raw, rows)
    dump(a.out, readout(rows))
