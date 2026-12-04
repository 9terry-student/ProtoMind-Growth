"""E5 lifetimes: knowledge carried to a new world as law shapes (operation symbols
abstracted).  Library of seed s = shapes of the retained non-definition axioms (not
necessarily certified independent) of the E1 FKC2 final
snapshots of AND, Z3, SQUAG and RPS (seed s).  Test worlds: MIN3 (same equational
theory as AND, other carrier size), Z3P and SQUAGP (isomorphic relabelled copies of
lifetimes' worlds), R3_21 and MURSKII (unrelated).  Conditions: COLD (no library),
LIB (own library), LIB_RAND (randomised knowledge: same number of shapes with the same
symbol arities, side sizes and variable counts, random structure).  60 s each."""
import time

import numpy as np

from fkc002.core.agent import Agent as Agent2
from fkc002.experiments.common import THREE, develop, make_prims, relabel
from fkc002.experiments.exp_e3 import e1_snapshot

SOURCES = ["AND", "T3_012120201", "T3_021210102", "T3_010112022"]
TESTS = {"MIN3": THREE["MIN3"], "Z3P": relabel(THREE["Z3"]), "SQUAGP": relabel(THREE["SQUAG"]),
         "R3_21": "R3_21", "MURSKII": THREE["MURSKII"]}
CONDS = ["COLD", "LIB", "LIB_RAND"]
BUDGET = 60.0


def library(s):
    out = []
    for w in SOURCES:
        k, prims = make_prims(w)
        ag = Agent2.from_snapshot(k, prims, e1_snapshot(w, "FKC2", s), seed=0)
        for sh in ag.library_shapes():
            if sh not in out:
                out.append(sh)
    return out


def _size(n):
    return 1 if n[0] == "v" else 1 + sum(_size(x) for x in n[2:])


def _vars(n, acc):
    if n[0] == "v":
        acc.add(n[1])
    else:
        for x in n[2:]:
            _vars(x, acc)
    return acc


def _rand(rng, size, ops, nv):
    """Random shape tree with exactly `size` nodes over placeholder ops [(idx, arity)]."""
    if size == 1 or not [o for o in ops if o[1] > 0 and o[1] < size]:
        return ("v", int(rng.integers(nv)))
    cand = [o for o in ops if 0 < o[1] < size]
    idx, ar = cand[int(rng.integers(len(cand)))]
    rest = size - 1
    cuts = sorted(rng.choice(np.arange(1, rest), size=ar - 1, replace=False).tolist()) if ar > 1 else []
    parts = [b - a for a, b in zip([0] + cuts, cuts + [rest])]
    if any(p < 1 for p in parts):
        return ("v", int(rng.integers(nv)))
    return (idx, ar) + tuple(_rand(rng, p, ops, nv) for p in parts)


def random_library(lib, seed):
    """Matched randomised knowledge: per shape, a random pair with the same placeholder
    arities, side sizes and number of variables."""
    rng = np.random.default_rng(seed)
    out = []
    for sh in lib:
        ops = {}

        def go(n):
            if n[0] != "v":
                ops[n[0]] = n[1]
                for x in n[2:]:
                    go(x)

        go(sh[0])
        go(sh[1])
        nv = max(len(_vars(sh[0], set()) | _vars(sh[1], set())), 1)
        opl = sorted(ops.items())
        out.append(_renumber((_rand(rng, _size(sh[0]), opl, nv), _rand(rng, _size(sh[1]), opl, nv))))
    return out


def _renumber(sh):
    """Placeholder indices 0..n-1 in order of first appearance (the shape format)."""
    mp = {}

    def go(n):
        if n[0] == "v":
            return n
        if n[0] not in mp:
            mp[n[0]] = len(mp)
        return (mp[n[0]], n[1]) + tuple(go(x) for x in n[2:])

    return (go(sh[0]), go(sh[1]))


def jobs():
    out = []
    for s in range(3):
        for j, (name, w) in enumerate(TESTS.items()):
            for cond in CONDS:
                out.append(dict(id=f"e5_{name}_{cond}_s{s}", test=name, world=w, cond=cond, e1_seed_idx=s,
                                seed=1104650 + 10 * j + s, lib_seed=1104700 + s, budget=BUDGET, cost=BUDGET))
    return out


def run(job):
    lib = None
    t0 = time.process_time()
    if job["cond"] != "COLD":
        lib = library(job["e1_seed_idx"])
        if job["cond"] == "LIB_RAND":
            lib = random_library(lib, job["lib_seed"])
    lib_cpu = time.process_time() - t0
    res = develop(job["world"], "FKC2", job["seed"], job["budget"], cfg=dict(library=lib))
    res["library_size"] = len(lib) if lib else 0
    res["library_build_cpu"] = round(lib_cpu, 3)
    return res
