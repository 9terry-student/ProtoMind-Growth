"""Exact bounded construction on independent, frozen semantic function spaces."""
import argparse
from itertools import product
from pathlib import Path
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc004.lineage import dump


def partitions(total, n):
    if n == 0:
        if total == 0:
            yield ()
        return
    for first in range(total + 1):
        for rest in partitions(total - first, n - 1):
            yield (first, *rest)


def reach(k, arity, ops, bound):
    """One witness and exact minimum operator count per semantic function."""
    assignments = np.array(list(product(range(k), repeat=arity)), dtype=np.uint8)
    layers = [{} for _ in range(bound + 1)]
    seen = {}
    for i in range(arity):
        layers[0][assignments[:, i].tobytes()] = i
    seen.update({table: (0, term) for table, term in layers[0].items()})
    prepared = [(r, np.asarray(table, dtype=np.uint8).reshape(-1)) for r, table in ops]
    evaluations = 0
    for cost in range(1, bound + 1):
        for sym, (r, table) in enumerate(prepared):
            for split in partitions(cost - 1, r):
                for args in product(*(layers[c].items() for c in split)):
                    if r == 0:
                        output = bytes([int(table[0])]) * len(assignments)
                    else:
                        index = np.zeros(len(assignments), dtype=np.intp)
                        for vector, _ in args:
                            index = index * k + np.frombuffer(vector, dtype=np.uint8)
                        output = table[index].tobytes()
                    evaluations += 1
                    if output not in seen:
                        term = [sym, *(t for _, t in args)]
                        seen[output] = (cost, term)
                        layers[cost][output] = term
    return seen, [len(x) for x in layers], evaluations


def primitive_ops(prims):
    return [(arity, table) for _, arity, table in prims]


def preflight(worlds, arities, cheap, extended):
    rows = {}
    for world in worlds:
        k, prims = make_prims(world)
        rows[world] = {}
        for arity in arities:
            _, layers, evaluations = reach(k, arity, primitive_ops(prims), extended)
            rows[world][str(arity)] = {"min_cost_counts": layers, "table_applications": evaluations,
                                     "primitive_cheap": sum(layers[:cheap + 1]),
                                     "headroom": sum(layers[cheap + 1:])}
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worlds", nargs="+", required=True)
    parser.add_argument("--arities", nargs="+", type=int, required=True)
    parser.add_argument("--cheap", type=int, required=True)
    parser.add_argument("--extended", type=int, required=True)
    args = parser.parse_args()
    start = process_time_ns()
    rows = preflight(args.worlds, args.arities, args.cheap, args.extended)
    dump(args.out, {"status": "independent preflight before E2 thresholds",
                    "cheap": args.cheap, "extended": args.extended,
                    "worlds": rows, "cpu_ns": process_time_ns() - start})
