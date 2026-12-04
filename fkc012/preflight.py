"""Unscored recall and structural family opportunity pilot."""
import argparse
from itertools import product
from pathlib import Path
from time import process_time_ns

from fkc004.lineage import dump
from fkc006.observations import Observations, instance, restore, slots
from fkc011.learner import native_catalog

from .persistence import requests, short_index
from .source import WORLD, parents


CFG = {"arity": 5, "window": 640, "max_size": 7, "batch": 16, "checkpoints": [],
       "requests": 360, "request_draws": 18000}


def family_bindings(agent, shape):
    typed = [[s for s in agent.syms() if agent.bank.arity[s] == r] for r in slots(shape)]
    return [b for b in product(*typed) if len(set(b)) == len(b)]


def preflight():
    rows = []
    for i, p, c, _, _ in parents():
        seed = 12110400 + 10*i
        a = restore(WORLD, p, seed, CFG)
        start = process_time_ns()
        active, _, _ = native_catalog(a, 5, True)
        organization = process_time_ns()-start
        functions = {bytes.fromhex(f) for f in requests(p, seed+1, CFG)["anonymous"]}
        one = short_index(a, active, 5)
        all_one = short_index(a, a.syms(), 5)
        obs = Observations(a, 4, 4, 1500)
        obs.collect(5000)
        known = {}
        for f in obs.facts.values():
            known.setdefault(f["family"], set()).add(f["binding"])
        families = [(s, family_bindings(a, s)) for s in sorted(known)]
        families = [(s, b) for s,b in families if len(b) >= 4]
        qualified = 0
        repeated = 0
        # An independent development seed estimates structural opportunities only.
        for shape, b in families[:60]:
            if len(known[shape]) >= 2:
                repeated += 1
            if all(a.valid(*instance(a.bank, shape, binding)) is True for binding in b):
                qualified += 1
        rows.append({"seed_id": i, "active": sorted(active), "catalog_cpu_ns": organization,
                     "anonymous_distinct": len(functions),
                     "known_one_call": len(all_one),
                     "private_one_call": len(all_one.keys() - one.keys()),
                     "anonymous_recall_opportunity": len((functions & all_one.keys()) - one.keys()),
                     "native_relations": len(obs.facts), "family_supply": len(families),
                     "checked_families": min(60, len(families)), "with_multiple_observations": repeated,
                     "pilot_complete_families": qualified})
    return {"rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    dump(a.out, preflight())
