"""Retaining an exact organization decision and recalling names from anonymous work."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from time import process_time_ns

from fkc004.lineage import dump
from fkc006.observations import restore
from fkc007.search import Search
from fkc009.experience import collect
from fkc011.learner import Active, native_catalog

from .source import PHASE, WORLD, parents


REG = PHASE / "registry/E1_PERSISTENCE.json"


def identify(snapshot):
    return tuple((c["sym"], c["arity"], tuple(c["table"])) for c in snapshot["concepts"])


def short_index(agent, ids, arity):
    b, ev = agent.bank, agent.evaluator(arity)
    index = {}
    for s in sorted(ids):
        for args in product(range(arity), repeat=b.arity[s]):
            term = b.mk(s, args)
            index.setdefault(ev.ev(term).tobytes(), term)
    return index


def requests(snapshot, seed, cfg):
    start = process_time_ns()
    a = restore(WORLD, snapshot, seed, cfg)
    observed, _ = collect(a, seed, cfg, "COMPOSE", cfg["requests"], cfg["request_draws"])
    if len(observed) != cfg["requests"]:
        raise ValueError("Anonymous request stream did not fill")
    ev = a.evaluator(cfg["arity"])
    return {"source_terms": [a.bank.to_nested(t) for t in observed],
            "anonymous": list(dict.fromkeys(ev.ev(t).tobytes().hex() for t in observed)),
            "cpu_ns": process_time_ns() - start}


def study(i, parent, child, parent_cost, child_cost, cfg):
    seed = cfg["seed"] + 100*i
    snapshots = [parent if j < cfg["cycles"] - 1 else child for j in range(cfg["cycles"])]
    arms = {}
    names = cfg["arms"][i:] + cfg["arms"][:i]
    for name in names:
        retained, previous = None, None
        rows = []
        for j, snap in enumerate(snapshots):
            start = process_time_ns()
            a = restore(WORLD, snap, seed+j, cfg)
            available = set(a.syms())
            version = identify(snap)
            reused = name == "RETAIN" and retained is not None and version == previous
            if name != "FULL":
                if not reused:
                    retained, _, _ = native_catalog(a, cfg["arity"], True)
                available = retained
            previous = version
            prepared = process_time_ns()
            explore = Search(Active(a, available), None, "ADAPTIVE", seed+j, cfg)
            explore.explore(start + cfg["cpu_ns"])
            end = process_time_ns()
            rows.append({"active": sorted(available), "reused": reused,
                         "record": explore.record(), "cpu_ns": end-start,
                         "costs_ns": {"prepare": prepared-start, "search": end-prepared}})
        arms[name] = rows
    return {"seed_id": i, "arms": arms, "parent_cpu_ns": parent_cost, "child_cpu_ns": child_cost}


def run(cfg):
    with ProcessPoolExecutor(max_workers=3) as pool:
        entries = [pool.submit(study, i, p, c, pc, cc, cfg) for i, p, c, pc, cc in parents()]
        return {"rows": [r.result() for r in entries]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    dump(a.out, run(json.loads(REG.read_bytes())["learning"]))
