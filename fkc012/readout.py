"""Independent checks of operational retention and transfer of relational structure."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc001.evaluator.gt import IndependentSemantics
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops
from fkc005.headroom import primitive_ops
from fkc006.observations import restore
from fkc007.readout import symbols, vector_oracle
from fkc008.readout import checked_experience
from fkc011.readout import Independent

from .direction import REG as E2
from .persistence import REG as E1, identify
from .source import WORLD, parents


def persistence(raw):
    start = process_time_ns()
    cfg = json.loads(E1.read_bytes())["learning"]
    audit = Independent()
    results = {}
    for i, p, c, pc, cc in parents():
        row = raw["rows"][i]
        if row["seed_id"] != i or row["parent_cpu_ns"] != pc or row["child_cpu_ns"] != cc:
            raise ValueError("Incorrect E1 history")
        snapshots = [p] * (cfg["cycles"]-1) + [c]
        arms = {}
        for mode, cycles in row["arms"].items():
            union = set()
            transitions = []
            for j, (r, state) in enumerate(zip(cycles, snapshots, strict=True)):
                ops = audit.ops(state)
                full = set(range(len(ops)))
                visible = set(r["active"])
                if (mode == "FULL" and visible != full) or not visible <= full:
                    raise ValueError("Incorrect mask for active vocabulary")
                if mode == "RETAIN":
                    expected = j > 0 and identify(state) == identify(snapshots[j-1])
                    if r["reused"] != expected:
                        raise ValueError("Certificate lifetime and vocabulary disagree")
                elif r["reused"]:
                    raise ValueError("Rebuild or full arm reused a certificate")
                loss = {str(m): len(audit.space(ops, m) - audit.space(ops, m, visible)) for m in (5, 6)}
                if loss["5"]:
                    raise ValueError("Native organization lost the protected capacity")
                found, _ = checked_experience(r["record"], audit.k, cfg["arity"], ops)
                if any(not symbols(t) <= visible for t in r["record"]["by_class"].values()):
                    raise ValueError("Inactive operation was used by exploration")
                if sum(r["costs_ns"].values()) != r["cpu_ns"]:
                    raise ValueError("Invalid paid cost breakdown")
                union.update(found)
                transitions.append({"fresh": len(found), "cumulative": len(union), "lost": loss,
                                    "inactive": sorted(full-visible), "reused": r["reused"],
                                    "costs_ns": r["costs_ns"], "checkpoints": r["record"]["checkpoints"]})
            arms[mode] = {"cycles": transitions, "final_union": len(union)}
        results[str(i)] = {"arms": arms,
                           "paid_gain": (100*arms["RETAIN"]["final_union"] >= 105*arms["FULL"]["final_union"]
                                         and not any(c["lost"]["6"] for c in arms["RETAIN"]["cycles"])),
                           "historical_cpu_ns": cc}
    return {"seeds": results, "signal": sum(s["paid_gain"] for s in results.values()) >= 2,
            "assessment_cpu_ns": process_time_ns()-start}


def roles(shape):
    arities = {}
    def visit(t):
        if t[0] == 1:
            arities[t[1]] = t[2]
            for r in t[3:]:
                visit(r)
    for t in shape:
        visit(t)
    return [arities[i] for i in range(len(arities))]


def from_shape(shape, binding):
    def form(t):
        return t[1] if t[0] == 0 else [binding[t[1]], *(form(r) for r in t[3:])]
    return [form(t) for t in shape]


def challenges(snapshot, seed, cfg):
    world = restore(WORLD, snapshot, seed, cfg)
    k, prims = make_prims(WORLD)
    base = primitive_ops(prims)
    ops = base + learned_ops(snapshot, len(base))
    chosen = []
    for arity in sorted({a for a, _ in ops if a > 0}):
        oracle = vector_oracle(k, arity, ops)
        known = set()
        perm = list(permutations(range(arity)))
        def aliases(tab):
            shaped = np.asarray(tab, dtype=np.uint8).reshape((k,)*arity)
            return {np.transpose(shaped, q).tobytes() for q in perm}
        for a, tab in ops:
            if a == arity:
                known.update(aliases(tab))
        witnesses = []
        for _ in range(3500):
            t = world.random_term(int(world.rng.integers(1, 6)), arity)
            body = world.bank.to_nested(t)
            values = oracle(body)
            v = values.reshape((k,)*arity)
            if values.tobytes() in known or any(
                    np.all(v == np.take(v, [0], axis=j)) for j in range(arity)):
                continue
            known.update(aliases(values))
            witnesses.append({"sym": len(ops)+len(chosen)+len(witnesses), "arity": arity,
                              "body": body, "table": values.tolist()})
            if len(witnesses) == 6:
                break
        chosen.extend(witnesses)
    scalar = IndependentSemantics(k, prims, snapshot["concepts"] + chosen)
    if not all(scalar.concept_table_ok(c) for c in chosen):
        raise ValueError("An independent challenge definition was incorrect")
    return k, ops, chosen


def challenge_family(shape, old, new, arity, k, oracle):
    combined = old + new
    groups = [[i for i, (a, _) in enumerate(combined) if a == r] for r in roles(shape)]
    total = positive = 0
    counterexample = None
    for bs in product(*groups):
        if len(set(bs)) != len(bs) or all(x < len(old) for x in bs):
            continue
        l, r = from_shape(shape, bs)
        a, b = oracle(l), oracle(r)
        total += 1
        if np.array_equal(a, b):
            positive += 1
        elif counterexample is None:
            idx = int(np.flatnonzero(a != b)[0])
            counterexample = {"binding": bs, "input": [int(v) for v in np.unravel_index(idx, (k,)*arity)],
                              "outputs": [int(a[idx]), int(b[idx])], "equation": [l, r]}
    return {"checks": total, "valid": positive, "counterexample": counterexample}


def direction_row(i, p, paid, row, cfg):
    start = process_time_ns()
    if row["seed_id"] != i or row["inherited_cpu_ns"] != paid:
        raise ValueError("Incorrect E2 source")
    k, ops, held = challenges(p, cfg["seed"] + 91000+i, cfg)
    arity = cfg["arity"]
    extra = [(c["arity"], c["table"]) for c in held]
    native_vocab = vector_oracle(k, arity, ops)
    extended_vocab = vector_oracle(k, arity, ops+extra)
    validated = {}

    def holds(pair):
        l, r = pair
        return np.array_equal(native_vocab(l), native_vocab(r))

    arms = {}
    for mode, a in row["arms"].items():
        observations = set()
        for f in a["observations"]:
            if not holds(f["observed"]) or not holds(f["equation"]):
                raise ValueError("An observed relation does not hold")
            observations.add((json.dumps(f["family"]), tuple(f["binding"])))
        trials = set()
        for z in a["trials"]:
            if from_shape(z["family"], z["binding"]) != z["equation"]:
                raise ValueError("Incorrect operator-binding test")
            truth = holds(z["equation"])
            if z["result"] is not None and truth != z["result"]:
                raise ValueError("A tested relationship has an invalid verdict")
            if z["result"] is True:
                trials.add((json.dumps(z["family"]), tuple(z["binding"])))
        learned = []
        for law in a["closed"]:
            shape = law["family"]
            key = json.dumps(shape)
            pool = [[i for i, (a, _) in enumerate(ops) if a == r] for r in roles(shape)]
            universe = {b for b in product(*pool) if len(set(b)) == len(b)}
            binding = set(map(tuple, law["observed"]+law["tested"]))
            if universe != binding or len(universe) < cfg["min_bindings"]:
                raise ValueError("Incomplete stock verification")
            if any((key, tuple(b)) not in observations for b in law["observed"]) or any(
                    (key, tuple(b)) not in trials for b in law["tested"]):
                raise ValueError("A closed schema lacks exact live provenance")
            if key not in validated:
                if not all(holds(from_shape(shape, b)) for b in universe):
                    raise ValueError("False closed family")
                validated[key] = challenge_family(shape, ops, extra, arity, k, extended_vocab)
            learned.append({"family": shape, "stock_bindings": len(universe), **validated[key]})
        arms[mode] = {"closed": len(learned), "transfer_all": sum(x["checks"] > 0 and
                       x["checks"] == x["valid"] for x in learned),
                       "transfer_none": sum(x["checks"] > 0 and x["valid"] == 0 for x in learned),
                       "transfer_tests": sum(x["checks"] for x in learned),
                       "transfer_valid": sum(x["valid"] for x in learned),
                       "families": learned, "blocks": a["blocks"],
                       "actual_cpu_ns": a["actual_cpu_ns"], "startup_cpu_ns": a["startup_cpu_ns"],
                       "confirmed_trials": sum(t["result"] is True for t in a["trials"]),
                       "trials": len(a["trials"]), "counts": a["counts"]}
    best_fixed = max(a["closed"] for mode, a in arms.items() if mode != "ADAPT")
    count = arms["ADAPT"]["closed"]
    return {"arms": arms, "challenge_operators": held, "historical_cpu_ns": paid,
            "adaptive_gain": count > best_fixed and 100 * count >= 110 * best_fixed,
            "assessment_cpu_ns": process_time_ns() - start}


def direction(raw, registry=E2):
    cfg = json.loads(registry.read_bytes())["learning"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {str(i): pool.submit(direction_row, i, p, cost, raw["rows"][i], cfg)
                for i, p, _, cost, _ in parents()}
        result = {i: j.result() for i, j in jobs.items()}
    return {"seeds": result, "signal": sum(s["adaptive_gain"] for s in result.values()) >= 2}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("E1", "E2"))
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--registry", type=Path, default=E2)
    a = p.parse_args()
    source = json.loads(a.raw.read_bytes())
    dump(a.out, persistence(source) if a.study == "E1" else direction(source, a.registry))
