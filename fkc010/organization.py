"""Exact one-operator omission analysis without changing learner state."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops
from fkc005.headroom import primitive_ops, reach
from fkc007.readout import vector_oracle

from .source import WORLD, states


def essential_operators(k, arity, ops):
    """For each output, intersect the visible operator sets of all <=2-call programs."""
    grid = [p for p in np.indices((k,) * arity).reshape(arity, -1).astype(np.uint8)]
    prepared = [(r, np.asarray(tab, dtype=np.uint8).reshape(-1)) for r, tab in ops]
    one = []
    all_masks = {p.tobytes(): 0 for p in grid}

    def eval_op(table, args):
        if not args:
            return np.full(k ** arity, table[0], dtype=np.uint8)
        idx = args[0].astype(np.intp)
        for q in args[1:]:
            idx = idx * k + q
        return table[idx]

    def record(vector, mask):
        key = vector.tobytes()
        all_masks[key] = all_masks.get(key, mask) & mask

    for sym, (r, tab) in enumerate(prepared):
        values = [eval_op(tab, args) for args in product(grid, repeat=r)]
        for output in values:
            record(output, 1 << sym)
        one.append(values)
    for sym, (r, table) in enumerate(prepared):
        for pos in range(r):
            for args in product(grid, repeat=r-1):
                for inner, values in enumerate(one):
                    mask = (1 << sym) | (1 << inner)
                    for value in values:
                        record(eval_op(table, (*args[:pos], value, *args[pos:])), mask)
    return all_masks


def audit(i, late, raw):
    t0 = process_time_ns()
    k, prims = make_prims(WORLD)
    primitives = primitive_ops(prims)
    ops = primitives + learned_ops(late, len(primitives))
    spaces = {n: essential_operators(k, n, ops) for n in (5, 6)}
    verify = vector_oracle(k, 5, ops)
    trace = json.loads((raw / f"s{i}.json").read_bytes())["stages"]["LATE"]
    demand = {c: {verify(t).tobytes() for f in x["future"] for t in f["terms"]}
              for c, x in trace["cohorts"].items()}
    for arity, space in spaces.items():
        base, _, _ = reach(k, arity, ops, 2)
        if not base.keys() == space.keys():
            raise ValueError("Full repertoire failed independent enumeration")
    removed = []
    for c in late["concepts"]:
        sym = c["sym"]
        lost = {arity: {f for f, mask in space.items() if mask & (1 << sym)}
                for arity, space in spaces.items()}
        keep = ops[:sym] + ops[sym+1:]
        check_arities = (5, 6) if sym == late["concepts"][0]["sym"] else (5,)
        for arity in check_arities:
            retained, _, _ = reach(k, arity, keep, 2)
            if retained.keys() != spaces[arity].keys() - lost[arity]:
                raise ValueError("Masked repertoire failed an independent enumeration")
        removed.append({"sym": sym, "name": c["name"], "body": c["body"], "table_cells": k ** c["arity"],
                        "lost5": len(lost[5]), "lost6": len(lost[6]),
                        "lost_future": {mode: len(d & lost[5]) for mode, d in demand.items()},
                        "lost_future_union": len(set().union(*demand.values()) & lost[5])})
    return {"seed_id": i, "results": removed, "cpu_ns": process_time_ns() - t0,
            "context_demand": {m: {"all": len(t), "short": len(t & spaces[5].keys())}
                               for m, t in demand.items()},
            "full5": len(spaces[5]), "full6": len(spaces[6])}


def run(raw):
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(audit, i, s["LATE"], raw) for i, s, _ in states()]
        return {"rows": [j.result() for j in jobs]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experience", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    dump(a.out, run(a.experience))
