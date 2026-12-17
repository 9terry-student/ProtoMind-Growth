"""Design data (exploratory, no decision role): the Core's state at the fork (end of period 2,
before period 3 starts) on non-confirmatory hier seeds, summarised for choosing the split of
parent atoms (PGC-005) and for the lineage-unit feasibility check (PGC-006, `acquired_meta` and
`candidates_built_on_acquired`).

Usage: python -m pgc.design_split --seeds 9601-9610,9351,9352 --out pgc/results/pgc005_design
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

from .core import Core, CoreConfig
from .evaluate import parent_links, tree_depth
from .world import World, WorldInterface

FORK = 2


def ancestors(core, a, memo):
    if a not in memo:
        memo[a] = set()
        for b in core.atom_meta[a].get("first_parents", []):
            memo[a] |= {b} | ancestors(core, b, memo)
    return memo[a]


def fork_state(core, world):
    links = parent_links(world, core)
    parents = sorted(set().union(*links.values()))
    bit = {a: 1 << core.atom_bit[a] for a in parents}
    expl = {e for e in core.expl if e is not None}
    acquired = [a for a in core.library if core.atom_meta[a]["source"] == "explanation"]
    bit.update({a: 1 << core.atom_bit[a] for a in acquired})
    rows, rows_acquired = [], []
    for e in sorted({e for c in core.cands for e in c} - expl):
        shape = [e, core.size_now[e], tree_depth(core.tree(e))]
        used = [a for a in parents if core.built_on(e, {a}, bit[a])]
        if used:
            rows.append(shape + [used])
        used = [a for a in acquired if core.built_on(e, {a}, bit[a])]
        if used:
            rows_acquired.append(shape + [used])
    memo = {}
    return {
        "links": {str(p): sorted(s) for p, s in links.items()},
        "parents": {str(a): {"size": core.atom_meta[a]["size_at_promotion"], "pids": core.atom_meta[a]["pids"],
                             "ancestors": sorted(ancestors(core, a, memo))} for a in parents},
        "acquired": {str(a): sorted(ancestors(core, a, memo)) for a in acquired},
        "candidates_built_on_parents": rows,
        "acquired_meta": {str(a): {"size": core.atom_meta[a]["size_at_promotion"],
                                   "first_parents": core.atom_meta[a].get("first_parents", [])} for a in acquired},
        "candidates_built_on_acquired": rows_acquired,
        "n_candidates": len({e for c in core.cands for e in c}),
        "library": len(core.library),
        "phenomena": [{"pid": p.pid, "arity": p.arity, "level": p.level, "depth": p.depth,
                       "parents": [q.pid for q in p.parents], "established": core.status[p.pid] == "established"}
                      for p in world.phenomena],
    }


def one(seed, out):
    world = World(seed, family="hier")
    core = Core(WorldInterface(world), CoreConfig(seed=seed, periods=FORK))
    rec = core.run()
    doc = {"seed": seed, "fork_period": FORK, "cpu_sec": rec["period_logs"][-1]["cpu_sec"], **fork_state(core, world)}
    with open(os.path.join(out, f"{seed}.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    seeds = []
    for part in args.seeds.split(","):
        a, _, b = part.partition("-")
        seeds += list(range(int(a), int(b or a) + 1))
    os.makedirs(args.out, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for s in ex.map(one, seeds, [args.out] * len(seeds)):
            print("done", s, flush=True)


if __name__ == "__main__":
    main()
