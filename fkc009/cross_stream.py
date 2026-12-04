"""Frozen cross-stream diagnostic with a shared executable parent."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops
from fkc005.headroom import primitive_ops, reach
from fkc006.observations import restore
from fkc007.abstraction import fragments, native_candidate
from fkc007.abstraction_readout import variables
from fkc007.readout import calls, symbols, vector_oracle

from .trial import PHASE, WORLD, parents


DIAG = PHASE / "registry/D1_CROSS_STREAM.json"


def replay(directory, i, parent, names, slots, index):
    begin = process_time_ns()
    entry = json.loads((directory / f"s{i}.json").read_bytes())
    arity = 5
    agent = restore(WORLD, parent, 0, {"arity": arity, "window": 640})
    bank = agent.bank
    k, prims = make_prims(WORLD)
    base = primitive_ops(prims)
    ops = base + learned_ops(parent, len(base))
    parent_fast, _, _ = reach(k, arity, ops, 2)
    exact = vector_oracle(k, arity, ops)
    cycle = {name: entry["arms"][name][index] for name in names}

    suffixes = {name: {exact(t).tobytes() for t in row["inputs"]["suffix"]}
                for name, row in cycle.items()}
    shortcuts = {}
    evidence = {}
    for name, row in cycle.items():
        raw = row["inputs"]["prefix"]
        prior = {exact(t).tobytes() for t in raw}
        support = fragments(agent, [bank.from_nested(t) for t in raw])
        rank = sorted((p for p in support if support[p] >= 2),
                      key=lambda p: (-support[p], bank.key[p]))[:slots]
        shortcuts[name] = rank
        evidence[name] = {arm: seen - prior - parent_fast.keys() for arm, seen in suffixes.items()}
        if len(evidence[name][name]) != row["admission"]["endogenous_opportunities"]:
            raise ValueError("Original learner opportunities do not reproduce")

    targets = set().union(*(t for by_stream in evidence.values() for t in by_stream.values()))
    available = set().union(*shortcuts.values())
    trials = {p: native_candidate(agent, p, arity, targets) for p in sorted(available, key=lambda p: bank.key[p])}
    generation_cpu = process_time_ns() - begin
    # A separate vector oracle checks every hypothetical short program.
    for p, trial in trials.items():
        if "hits" not in trial:
            continue
        term = trial["body"]
        n = len(variables(term))
        tab = vector_oracle(k, n, ops)(term)
        extra = (0, tab[:1]) if len(set(tab)) == 1 else (n, tab)
        oracle = vector_oracle(k, arity, ops + [extra])
        for v, short in trial["hits"].items():
            if (calls(short) > 2 or len(ops) not in symbols(short)
                    or oracle(short).tobytes().hex() != v):
                raise ValueError("Invalid hypothetical short program")

    outcomes = {}
    for name, row in cycle.items():
        cells = {a: {"eligible": len(evidence[name][a]), "positive": 0, "best": None} for a in names}
        proposals = []
        original = row["admission"]["candidates"]
        for rank, p in enumerate(shortcuts[name], 1):
            trial = trials[p]
            result = {"rank": rank, "body": bank.to_nested(p), "scores": {}}
            if "hits" in trial:
                for src, cell in cells.items():
                    h = {key: t for key, t in trial["hits"].items()
                         if bytes.fromhex(key) in evidence[name][src]}
                    score = len(h) - bank.size[p]
                    result["scores"][src] = score
                    if src == name and rank <= len(original) and h != original[rank-1].get("hits"):
                        raise ValueError("Original candidate evidence changed")
                    cell["positive"] += score > 0
                    if cell["best"] is None or score > cell["best"]:
                        cell["best"] = score
            else:
                result["rejection"] = trial["rejection"]
                if rank <= len(original) and result["rejection"] != original[rank-1].get("rejection"):
                    raise ValueError("Original candidate rejection changed")
            if rank <= len(original) and result["body"] != original[rank-1]["body"]:
                raise ValueError("Original shortlist ordering changed")
            proposals.append(result)
        outcomes[name] = {"cells": cells, "proposals": proposals,
                          "stable_two_stream": sum(sum(v > 0 for v in r["scores"].values()) >= 2
                                                   for r in proposals)}
    return {"seed_id": i, "matrix": outcomes, "unique_candidates": len(available),
            "replay_cpu_ns": generation_cpu, "assessment_cpu_ns": process_time_ns() - begin - generation_cpu}


def readout(directory):
    cfg = json.loads(DIAG.read_bytes())
    s = list(parents())
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(replay, directory, i, warm, cfg["arm_order"], cfg["slots"], cfg["cycle"]-1)
                for i, warm, _ in s]
        return {"rows": [job.result() for job in jobs]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    dump(a.out, readout(a.raw))
