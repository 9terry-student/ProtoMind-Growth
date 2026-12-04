"""Update old conditions with authenticated later learner evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc013.properties import evaluate, features, learn

from .source import E1, WORLD, evidence, precedents


def repr_update(k, prims, ops, old):
    prior = {s for s, d in ops.items() if d["stage"] != "DOWNSTREAM"}
    original = evaluate(k, prims, old, ops)
    latest = features(k, prims, ops)
    seen = {(f["arity"], tuple(sorted(s))) for f, s in zip(old, original)}
    old_index = {(f["arity"], tuple(f["training_true"])): i for i, f in enumerate(old)}
    additions, witness = [], []
    for f in latest:
        new = (f["arity"], tuple(f["training_true"]))
        if new in seen:
            continue
        old_signature = tuple(s for s in f["training_true"] if s in prior)
        old_key = (f["arity"], old_signature)
        representative = old_index.get(old_key)
        source = "SPLIT" if representative is not None else "FORMER_CONSTANT"
        if representative is None:
            known = [s for s in prior if ops[s]["arity"] == f["arity"]]
            if old_signature and set(old_signature) != set(known):
                raise ValueError("A former nonconstant class is not represented")
        additions.append(f)
        witness.append({"type": source, "old_index": representative, "old_truth": old_signature,
                        "new_index": len(old) + len(additions)-1})
        seen.add(new)
    updated = [dict(f, training_true=sorted(s)) for f, s in zip(old, original)]
    return updated, updated + additions, witness


def stage(i, raw, cfg):
    start = process_time_ns()
    ops, histories = evidence(raw)
    k, prims = make_prims(WORLD)
    restored = process_time_ns()
    old = raw["predicates"]
    old_truth = evaluate(k, prims, old, ops)
    thin = [dict(f, training_true=sorted(s)) for f, s in zip(old, old_truth)]
    def fitted(vocabulary):
        return [learn(x["arities"], x["bindings"], vocabulary, ops, cfg["minimum_support"])["SIGNED"]
                for x in histories]
    fit_start = process_time_ns()
    old_probe_cpu = fit_start-restored
    thin_rules = fitted(thin)
    refit_cpu = process_time_ns() - fit_start
    split_start = process_time_ns()
    _, enlarged, splits = repr_update(k, prims, ops, old)
    recovery_cpu = process_time_ns() - split_start
    fit_start = process_time_ns()
    expanded_rules = fitted(enlarged)
    return {"seed_id": i, "ops": ops, "histories": histories,
            "predicates": {"REFIT": thin, "RECOVER": enlarged},
            "guards": {"FROZEN": [x["SIGNED"] for x in raw["guards"]],
                       "REFIT": thin_rules, "RECOVER": expanded_rules},
            "distinctions": splits, "prepare_cpu_ns": restored-start,
            "old_probe_cpu_ns": old_probe_cpu,
            "refit_cpu_ns": refit_cpu, "recover_cpu_ns": recovery_cpu,
            "recover_fit_cpu_ns": process_time_ns()-fit_start}


def run(cfg):
    with ProcessPoolExecutor(max_workers=3) as pool:
        return {"rows": [f.result() for f in [pool.submit(stage, i, raw, cfg)
                         for i, _, raw in precedents()]]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    dump(a.out, run(json.loads(E1.read_bytes())["learning"]))
