"""Independently score observed functions and held-out construction ability."""
import argparse
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc001.evaluator.gt import IndependentSemantics
from fkc002.evaluator.assess import soundness
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops, symbols
from fkc005.headroom import primitive_ops, reach

from .experiment import REGISTRY, WORLD, parent_record


def vector_oracle(k, arity, ops):
    grid = np.indices((k,) * arity).reshape(arity, -1).astype(np.uint8)
    tables = [np.asarray(t, dtype=np.uint8).reshape((k,) * a) if a
              else np.asarray(t, dtype=np.uint8).reshape(-1)[0] for a, t in ops]
    memo = {}

    def evaluate(term):
        if isinstance(term, int):
            return grid[term]
        key = tuple_key(term)
        if key not in memo:
            table = tables[term[0]]
            out = table[tuple(evaluate(t) for t in term[1:])] if len(term) > 1 else np.full(
                grid.shape[1], table, dtype=np.uint8)
            memo[key] = out
        return memo[key]

    return evaluate


def tuple_key(term):
    return term if isinstance(term, int) else tuple(map(tuple_key, term))


def calls(term):
    return 0 if isinstance(term, int) else 1 + sum(map(calls, term[1:]))


def audit_arm(arm, k, prims, live_ref, held_ref, headroom, parent_symbols, arity, heldout):
    final = arm["final"]
    checked = soundness(final, k, prims)
    if checked["false"] or checked["concept_tables_false"]:
        raise ValueError("A learned equation or tool table is false")
    n = len(prims)
    ops = primitive_ops(prims) + learned_ops(final, n)
    oracle = vector_oracle(k, arity, ops)
    data = arm["record"]
    if len(data["by_class"]) != data["counts"]["classes"]:
        raise ValueError("Archived semantic-class count disagrees with the representatives")
    for value, term in data["by_class"].items():
        if oracle(term).tobytes().hex() != value:
            raise ValueError("Independently evaluated representative disagrees with its class")
    for sample in data["skips"]:
        if any(oracle(sample[key]).tobytes().hex() != sample["function"] for key in ("prior", "term", "key")):
            raise ValueError("A relational skip lost a distinct semantic experience")
    sem = IndependentSemantics(k, prims, final["concepts"])
    if not all(sem.holds(l, r) for l, r in arm["rule_list"]):
        raise ValueError("An inherited relation failed independent verification")
    live_utility = set()
    for value, term in data["two_call_with_tool"].items():
        fp = bytes.fromhex(value)
        if (oracle(term).tobytes() != fp or calls(term) > 2
                or all(s < n for s in symbols(term))):
            raise ValueError("Invalid efficient live tool trace")
        if fp in live_ref and live_ref[fp][0] > 2:
            live_utility.add(value)
    held, _, _ = reach(k, heldout, ops, 2)
    gains = sorted(headroom & held.keys())
    held_oracle = vector_oracle(k, heldout, ops)
    witnesses = []
    for key in gains[:6]:
        cost, t = held[key]
        if held_oracle(t).tobytes() != key:
            raise ValueError("Held-out program witness disagrees with independent evaluation")
        witnesses.append({"function": key.hex(), "cost": cost, "term": t, "primitive": held_ref[key]})
    new = [
        {"sym": c["sym"], "body": c["body"],
         "inherited_dependencies": sorted(symbols(c["body"]) & parent_symbols),
         "live_class_additions": data["new_tool_classes"].get(str(c["sym"]), 0)}
        for c in final["concepts"] if c["sym"] not in parent_symbols
    ]
    return {"class_evidence": data["counts"], "checkpoints": data["checkpoints"],
            "actions": data["actions"], "abstraction": data["abstraction"],
            "recorded_rule_count": len(arm["rule_list"]), "validated_skip_samples": len(data["skips"]),
            "efficient_live_classes": len(live_utility), "new_tools": new,
            "heldout_gains": len(gains), "heldout_witnesses": witnesses,
            "costs": arm["costs"], "actual_cpu_ns": arm["actual_cpu_ns"],
            "allocation_ns": arm["allocation_ns"]}


def readout(learner, preflight):
    start = process_time_ns()
    config = json.loads(REGISTRY.read_bytes())["learning"]
    k, prims = make_prims(WORLD)
    ops = primitive_ops(prims)
    live_ref, _, _ = reach(k, config["arity"], ops, 4)
    heldout = preflight["heldout_arity"]
    held_ref, held_counts, _ = reach(k, heldout, ops, 4)
    if held_counts != preflight["primitive_reference_counts"]:
        raise ValueError("The preregistered construction space no longer reproduces")
    rows = {}
    for i in config["seed_ids"]:
        r = json.loads((learner / f"s{i}.json").read_bytes())
        parent = parent_record(i)
        if r["parent"] != parent or r["seed_id"] != i:
            raise ValueError("Incorrect source lineage")
        concepts = parent["vocabulary"]["concepts"]
        before, _, _ = reach(k, heldout, ops + learned_ops(parent["vocabulary"], len(ops)), 2)
        headroom = held_ref.keys() - before.keys()
        if len(headroom) != preflight["parent_relative_headroom"][i]:
            raise ValueError("Incorrect parent-relative opportunity count")
        arms = {}
        for name, arm in r["arms"].items():
            cold = name.startswith("COLD")
            symbols_inherited = set() if cold else {c["sym"] for c in concepts}
            if not cold and arm["final"]["concepts"][:len(concepts)] != concepts:
                raise ValueError("Unexpected change to inherited tools")
            row = audit_arm(arm, k, prims, live_ref, held_ref, headroom, symbols_inherited,
                            config["arity"], heldout)
            parent_cost = 0 if cold else parent["tool_acquisition_ns"]
            if name == "RELATIONAL":
                parent_cost += parent["relation_acquisition_ns"]
            row["charged_historical_cpu_ns"] = parent_cost
            row["all_in_cpu_ns"] = parent_cost + row["actual_cpu_ns"]
            arms[name] = row
        cls = {a: row["class_evidence"]["classes"] for a, row in arms.items()}
        rows[str(i)] = {"arms": arms, "headroom": len(headroom),
                        "adaptation_win": 100*cls["ADAPTIVE"] >= 105*cls["UNIFORM"],
                        "relational_win": 100*cls["RELATIONAL"] >= 105*cls["ADAPTIVE"],
                        "cost_matched_cold_difference": cls["RELATIONAL"] - cls["COLD_REINVEST"]}
    return {"seeds": rows, "adaptation_signal": sum(s["adaptation_win"] for s in rows.values()) >= 2,
            "relational_signal": sum(s["relational_win"] for s in rows.values()) >= 2,
            "assessment_cpu_ns": process_time_ns() - start}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("preflight", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    dump(args.out, readout(args.raw, json.loads(args.preflight.read_bytes())))
