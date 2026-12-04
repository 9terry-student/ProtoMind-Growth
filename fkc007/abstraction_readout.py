"""Independently audit the abstraction probe without providing training targets."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

import numpy as np

from fkc001.core.instances import make_prims
from fkc001.evaluator.gt import IndependentSemantics
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops, symbols
from fkc005.headroom import primitive_ops, reach

from .abstraction import E2
from .experiment import WORLD, parent_record
from .readout import audit_arm, calls, vector_oracle


def variables(term):
    if isinstance(term, int):
        return {term}
    return set().union(*(variables(child) for child in term[1:]))


def audit_admission(result, corpus, parent_ops, parent_live, k, config):
    admission = result["admission"]
    arity = config["arity"]
    oracle = vector_oracle(k, arity, parent_ops)
    split = config["prefix"]
    early = {oracle(t).tobytes() for t in corpus[:split]}
    later = {oracle(t).tobytes() for t in corpus[split:]}
    possible = later - early - parent_live.keys()
    if len(possible) != admission["endogenous_opportunities"]:
        raise ValueError("Internal discovery opportunity does not independently reproduce")
    checked = duplicates = 0
    for candidate in admission["candidates"]:
        body = candidate["body"]
        ar = len(variables(body))
        tab = vector_oracle(k, ar, parent_ops)(body)
        if candidate.get("rejection") == "duplicate":
            constant = len(set(tab)) == 1
            if constant:
                duplicate = any(n == 0 and list(t)[0] == tab[0] for n, t in parent_ops)
            else:
                shape = (k,) * ar
                duplicate = any(
                    n == ar and any(np.array_equal(np.asarray(t).reshape(shape).transpose(p).ravel(), tab)
                                    for p in permutations(range(ar)))
                    for n, t in parent_ops)
            if not duplicate:
                raise ValueError("Rejected duplicate is absent from the parent vocabulary")
            duplicates += 1
        if "hits" not in candidate:
            continue
        op = (0, tab[:1]) if len(set(tab)) == 1 else (ar, tab)
        extended = vector_oracle(k, arity, parent_ops + [op])
        hits = candidate["hits"]
        if len(hits) - calls(body) != candidate["score"]:
            raise ValueError("Incorrect operation-accounting score")
        for value, term in hits.items():
            fp = bytes.fromhex(value)
            if (fp not in possible or len(parent_ops) not in symbols(term)
                    or calls(term) > 2 or extended(term).tobytes() != fp):
                raise ValueError("Invalid internal future-use claim")
            checked += 1
    chosen = admission["admitted"]
    if chosen is not None and "stock" not in admission:
        ranked = [c for c in admission["candidates"] if c.get("score", 0) > 0]
        if not ranked or max(ranked, key=lambda c: c["score"])["body"] != chosen["body"]:
            raise ValueError("Installed tool did not win its endogenous admission test")
    return checked, duplicates


def readout(source, raw, registry=E2):
    start = process_time_ns()
    config = json.loads(registry.read_bytes())["learning"]
    k, prims = make_prims(WORLD)
    prim_ops = primitive_ops(prims)
    live_arity = config["arity"]
    held_arity = 6
    live, _, _ = reach(k, live_arity, prim_ops, 4)
    held, _, _ = reach(k, held_arity, prim_ops, 4)
    rows = {}
    with ZipFile(source) as z:
        for i in config["seed_ids"]:
            source_row = json.loads(z.read(f"learner/s{i}.json"))
            parent = parent_record(i)
            if source_row["parent"] != parent:
                raise ValueError("Probe source does not match the verified lineage")
            vocabulary = parent["vocabulary"]
            parents = {c["sym"] for c in vocabulary["concepts"]}
            parent_ops = prim_ops + learned_ops(vocabulary, len(prim_ops))
            parent_live, _, _ = reach(k, live_arity, parent_ops, 2)
            parent_held, _, _ = reach(k, held_arity, parent_ops, 2)
            headroom = held.keys() - parent_held.keys()
            data = json.loads((raw / f"s{i}.json").read_bytes())
            corpus = source_row["arms"]["ADAPTIVE"]["record"]["corpus"]
            outcomes = {}
            for arm, r in data["arms"].items():
                if r["final"]["concepts"][:len(parents)] != vocabulary["concepts"]:
                    raise ValueError("Inherited tools changed")
                knowledge = r["contributing_relations"]
                expected = source_row["arms"]["RELATIONAL"]["rule_list"] if arm == "RELATIONS" else []
                sem = IndependentSemantics(k, prims, vocabulary["concepts"])
                if knowledge != expected or not all(sem.holds(a, b) for a, b in knowledge):
                    raise ValueError("Invalid relationship provenance")
                checked, duplicates = audit_admission(r, corpus, parent_ops, parent_live, k, config)
                cpu = r["admission_cpu_ns"] + r["search_cpu_ns"]
                shaped = dict(r, rule_list=[], actual_cpu_ns=cpu, allocation_ns=config["cpu_ns"],
                              costs={"restore_and_admission_ns": r["admission_cpu_ns"],
                                     "successor_search_ns": r["search_cpu_ns"]})
                run = audit_arm(shaped, k, prims, live, held, headroom, parents, live_arity, held_arity)
                trained = r["final"]["concepts"][len(parents):]
                ready = r["admission"]["admitted"]
                if trained != ([] if ready is None else [ready]):
                    raise ValueError("Admission report disagrees with installed vocabulary")
                if trained:
                    sym = trained[0]["sym"]
                    run["successor_uses"] = sum(sym in symbols(t) for t in r["record"]["by_class"].values())
                    run["successor_two_call_gains"] = sum(
                        sym in symbols(t) and bytes.fromhex(value) not in parent_live
                        for value, t in r["record"]["two_call_with_tool"].items())
                    ops = prim_ops + learned_ops(r["final"], len(prim_ops))
                    extended, _, _ = reach(k, held_arity, ops, 2)
                    run["unrestricted_heldout_gains"] = len(extended.keys() - parent_held.keys())
                else:
                    run["successor_uses"] = run["successor_two_call_gains"] = 0
                    run["unrestricted_heldout_gains"] = 0
                run["shortlisted_hit_checks"] = checked
                run["verified_duplicate_rejections"] = duplicates
                run["admission"] = r["admission"]
                run["charged_upstream_cpu_ns"] = (parent["tool_acquisition_ns"]
                    + source_row["arms"]["ADAPTIVE"]["actual_cpu_ns"]
                    + (parent["relation_acquisition_ns"] + source_row["arms"]["RELATIONAL"]["costs"]["restore_and_verify_ns"]
                       if arm == "RELATIONS" else 0))
                run["all_in_cpu_ns"] = cpu + run["charged_upstream_cpu_ns"]
                outcomes[arm] = run
            relational, raw_only = outcomes["RELATIONS"], outcomes["RAW"]
            raw_bodies = {json.dumps(c["body"]) for c in raw_only["admission"]["candidates"]}
            additional = [c for c in relational["admission"]["candidates"]
                          if c["relation_support"] >= 2 and json.dumps(c["body"]) not in raw_bodies]
            rows[str(i)] = {"arms": outcomes, "relationship_only_evaluated": len(additional),
                            "relational_win": (
                relational["heldout_gains"] > raw_only["heldout_gains"] and relational["successor_uses"] > 0)}
    signal = sum(r["relational_win"] for r in rows.values()) >= 2
    if config.get("early_relation_slots"):
        signal = signal and sum(r["relationship_only_evaluated"] >= 3 for r in rows.values()) >= 2
    return {"seeds": rows, "relationship_signal": signal,
            "assessment_cpu_ns": process_time_ns() - start}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--registry", type=Path, default=E2)
    args = parser.parse_args()
    dump(args.out, readout(args.source, args.raw, args.registry))
