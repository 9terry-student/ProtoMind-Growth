"""Independently check prospective estimates of utility from multiple cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc005.concepts import stock_scores
from fkc005.construction_readout import learned_ops
from fkc005.headroom import primitive_ops, reach
from fkc006.observations import restore
from fkc007.abstraction import fragments, native_candidate
from fkc007.abstraction_readout import variables
from fkc007.readout import calls, symbols, tuple_key, vector_oracle

from .refactor import measure, refactoring
from .source import CONTEXTS, REGISTRY, STAGES, WORLD, states


def fingerprint_set(oracle, row):
    return {oracle(t).tobytes() for t in row["terms"]}


def by_shortest_program(oracle, row):
    reps = {}
    for term in map(tuple_key, row["terms"]):
        value = oracle(term).tobytes()
        if value not in reps or calls(term) < calls(reps[value]):
            reps[value] = term
    return reps


def trials_for(stage, snapshot, cfg, carried):
    start = process_time_ns()
    k, prims = make_prims(WORLD)
    primitives = primitive_ops(prims)
    ops = primitives + learned_ops(snapshot, len(primitives))
    a = restore(WORLD, snapshot, 0, cfg)
    arity = cfg["arity"]
    native, b = a.evaluator(arity), a.bank
    exact = vector_oracle(k, arity, ops)
    parent, _, _ = reach(k, arity, ops, 2)
    prefixes, evidence, future = {}, {}, {}
    for mode in CONTEXTS:
        c = stage["cohorts"][mode]
        repeat = [fingerprint_set(exact, x) for x in c["REPEAT"]]
        if (c["SINGLE"]["metrics"]["proposals"] != cfg["draws"]
                or sum(x["metrics"]["proposals"] for x in c["REPEAT"]) != cfg["draws"]
                or len(c["future"]) != cfg["future_rounds"]
                or any(x["metrics"]["proposals"] != cfg["draws"] for x in c["future"])):
            raise ValueError("Unequal cohort draw allocation")
        evidence[mode] = {"SINGLE": fingerprint_set(exact, c["SINGLE"]), "REPEAT": set().union(*repeat),
                          "part": repeat}
        future[mode] = [by_shortest_program(exact, row) for row in c["future"]]
    mix = set().union(*(evidence[m]["part"][i] for i, m in enumerate(CONTEXTS)))
    eligible = {}
    for mode, row in stage["prefixes"].items():
        corpus = [b.from_nested(t) for t in row["terms"]]
        support = fragments(a, corpus)
        rank = sorted((t for t in support if support[t] >= 2),
                      key=lambda t: (-support[t], b.key[t]))[:cfg["slots"]]
        prior = {native.ev(t).tobytes() for t in corpus}
        if prior != fingerprint_set(exact, row):
            raise ValueError("Native and independent prefix execution disagree")
        cutoff = a.cfg["mdl_tau"]
        a.cfg["mdl_tau"] = -float("inf")
        try:
            stock = {t: score for score, _, t in stock_scores(a, corpus)[0]}
        finally:
            a.cfg["mdl_tau"] = cutoff
        prefixes[mode] = {p: {"SUPPORT": support[p], "MDL": stock.get(p)} for p in rank}
        eligible[mode] = {}
        for context in CONTEXTS:
            candidates = {"SINGLE": evidence[context]["SINGLE"], "REPEAT": evidence[context]["REPEAT"],
                          "MIX": mix, **{f"F{i}": r.keys() for i, r in enumerate(future[context])}}
            eligible[mode][context] = {n: values - prior - parent.keys() for n, values in candidates.items()}
    neutral = {mode: [r.keys() - parent.keys() for r in rows] for mode, rows in future.items()}
    union = set().union(*(v for p in eligible.values() for c in p.values() for v in c.values()),
                        *(s for rows in neutral.values() for s in rows))
    previous = {b.from_nested(c) for c in carried}
    ids = set().union(previous, *(set(m) for m in prefixes.values()))
    setup_cpu = process_time_ns() - start
    scored = []
    score_cpu = check_cpu = 0
    for p in sorted(ids, key=lambda t: b.key[t]):
        began = process_time_ns()
        report = native_candidate(a, p, arity, union)
        score_cpu += process_time_ns() - began
        begin_check = process_time_ns()
        body = b.to_nested(p)
        trial = {"body": body, "transported": p in previous}
        if "rejection" in report:
            trial["rejection"] = report["rejection"]
            if report["rejection"] == "duplicate":
                n = len(variables(body))
                table = vector_oracle(k, n, ops)(body)
                if len(set(table)) == 1:
                    duplicate = any(r == 0 and int(np.asarray(t).flat[0]) == table[0] for r, t in ops)
                else:
                    shape = (k,) * n
                    duplicate = any(r == n and any(np.array_equal(
                        np.asarray(t).reshape(shape).transpose(q).ravel(), table)
                        for q in permutations(range(n))) for r, t in ops)
                if not duplicate:
                    raise ValueError("Invalid duplicate classification")
        else:
            n = len(variables(body))
            table = vector_oracle(k, n, ops)(body)
            is_constant = len(set(table)) == 1
            extended = vector_oracle(k, arity, ops + [(0, table[:1]) if is_constant else (n, table)])
            hit = {bytes.fromhex(key): v for key, v in report["hits"].items()}
            for value, witness in hit.items():
                if (value not in union or calls(witness) > 2 or len(ops) not in symbols(witness)
                        or extended(witness).tobytes() != value):
                    raise ValueError("An independently checked future witness failed")
            charge = calls(body)
            shortened = refactoring(body, len(ops), is_constant)
            refactor = {context: [measure(r, shortened, extended, charge) for r in rows]
                        for context, rows in future.items()}
            scores = {mode: {"prior_scores": pmap[p], "contexts": {
                c: {name: len(hit.keys() & functions) - charge
                    for name, functions in ts.items()} for c, ts in eligible[mode].items()}}
                for mode, pmap in prefixes.items() if p in pmap}
            trial.update(prefix_scores=scores, refactor=refactor, short_witness_count=len(hit),
                         neutral={c: [len(hit.keys() & values) - charge for values in sets]
                                  for c, sets in neutral.items()})
        check_cpu += process_time_ns() - begin_check
        scored.append(trial)

    g = stage["cohorts"]
    generation = {c: {"single_ns": row["SINGLE"]["cpu_ns"],
                      "repeat_ns": [x["cpu_ns"] for x in row["REPEAT"]],
                      "future_ns": [r["cpu_ns"] for r in row["future"]]} for c, row in g.items()}
    return {"trials": scored, "setup_cpu_ns": setup_cpu, "candidate_cpu_ns": score_cpu,
            "independent_cpu_ns": check_cpu, "restoration_cpu_ns": stage["restore_cpu_ns"],
            "generation_cpu_ns": generation,
            "prefix_cpu_ns": {mode: row["cpu_ns"] for mode, row in stage["prefixes"].items()},
            "future_overlap": {c: len(s[0].keys() & s[1].keys()) for c, s in future.items()},
            "eligible_counts": {p: {c: {role: len(x) for role, x in z.items()} for c, z in by_c.items()}
                                for p, by_c in eligible.items()}}


def score(i, snapshots, paid, config, directory):
    row = json.loads((directory / f"s{i}.json").read_bytes())
    if row["seed_id"] != i or row["acquisition_cpu_ns"] != paid:
        raise ValueError("Invalid experience lineage")
    results = {}
    transport = []
    for stage in STAGES:
        checked = trials_for(row["stages"][stage], snapshots[stage], config, transport)
        results[stage] = checked
        transport = [t["body"] for t in checked["trials"] if "rejection" not in t]
    return {"seed_id": i, "acquisition_cpu_ns": paid, "stages": results}


def run(directory):
    cfg = json.loads(REGISTRY.read_bytes())["learning"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(score, i, snapshots, paid, cfg, directory)
                for i, snapshots, paid in states()]
        return {"rows": [r.result() for r in jobs]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experience", type=Path)
    p.add_argument("out", type=Path)
    n = p.parse_args()
    dump(n.out, run(n.experience))
