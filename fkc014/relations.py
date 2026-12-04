"""Construct and use finite higher-order implications without external targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import reduce
import json
from operator import and_
from pathlib import Path
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc013.properties import evaluate

from .horn import build, compose, literals
from .source import E2, WORLD, precedents


def relation_stage(i, prior, e1, cfg):
    k, prims = make_prims(WORLD)
    ops = {int(s): op for s, op in e1["ops"].items()}
    prior_used = {p for record in prior["guards"] if record["SIGNED"]
                  for _, p, _ in record["SIGNED"]}
    records = {}
    for name, props in e1["predicates"].items():
        start = process_time_ns()
        subjects, masks = literals(props, ops, evaluate(k, prims, props, ops), cfg["role_arity"])
        observed = process_time_ns()
        unary, base, trial_total = build(subjects, masks, ops, cfg["minimum"], cfg["base_limit"])
        assembled = process_time_ns()
        derived = compose(unary, base, cfg["derived_limit"], masks)
        proved = process_time_ns()
        direct = []
        for rule in derived:
            p = reduce(and_, (masks[x] for x in rule["premises"]))
            direct.append(p & ~masks[rule["consequent"]] == 0)
        checked = process_time_ns()
        if not all(direct):
            raise ValueError("Finite proof is inconsistent")
        for rule in derived:
            a, b = base[rule["binary_rule"]], unary[rule["unary_rule"]]
            atoms = {z[0] for r in (a,b) for z in (*r["premises"],r["consequent"])}
            rule["reuses_prior_guard_atom"] = bool(atoms & prior_used)
        records[name] = {"subjects": subjects, "unary": unary, "binary": base,
                         "irreducible_candidates": trial_total, "chains": derived,
                         "observed_property_cpu_ns": observed-start, "base_construction_cpu_ns": assembled-observed,
                         "proof_cpu_ns": proved-assembled, "direct_check_cpu_ns": checked-proved}
    return {"seed_id": i, "arms": records}


def run(raw, cfg):
    with ProcessPoolExecutor(max_workers=3) as pool:
        pending = [pool.submit(relation_stage, i, prior, raw["rows"][i], cfg)
                   for i, _, prior in precedents()]
        return {"rows": [r.result() for r in pending]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("e1", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    dump(a.out, run(json.loads(a.e1.read_bytes()), json.loads(E2.read_bytes())["learning"]))
