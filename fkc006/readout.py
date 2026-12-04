"""Independent truth, provenance, and bounded-construction verification."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc001.evaluator.gt import IndependentSemantics
from fkc002.evaluator.assess import soundness
from fkc003.live import novel_model_witnesses
from fkc003.replay import build
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops, symbols
from fkc005.headroom import primitive_ops, reach

from .experiment import REGISTRY, source


def nested_instance(shape, binding):
    def decode(expr):
        return expr[1] if expr[0] == 0 else [binding[expr[1]], *(decode(x) for x in expr[3:])]

    return [decode(x) for x in shape]


def shape_id(trial):
    return json.dumps(trial["family"], separators=(",", ":"))


def has_nonconstant_output(sem, l, r):
    width = max(sem.nvars(l) | sem.nvars(r), default=-1) + 1
    return len({sem.val(l, env) for env in product(range(sem.k), repeat=width)}) > 1


def read_lineage(row, capacity, spec, *, prior_by_arm=None, excluded=(), contrast=("FAMILY", "FLAT")):
    world = row["world"]
    parent = row["source"]
    if parent != source(world, row["seed_id"]):
        raise ValueError("Recorded parent does not match its archived provenance")
    k, prims = make_prims(world)
    initial_sem = IndependentSemantics(k, prims, parent["concepts"])
    nprimitive = len(prims)
    inherited = {c["sym"] for c in parent["concepts"]}
    kb = build(world, parent, range(len(parent["bridges"])))
    bank = kb.bank
    learned = defaultdict(set)
    original_ids = set()
    diagnostic = Counter()
    for law in row["observed_relations"]:
        left, right = law["equation"]
        a, b = law["observed"]
        if law["equation"] != nested_instance(law["family"], law["binding"]):
            raise ValueError("Stored surface relationship disagrees with its observation template")
        if not initial_sem.holds(left, right) or not initial_sem.holds(a, b):
            raise ValueError("Observation equality fails independent execution")
        if not has_nonconstant_output(initial_sem, left, right):
            raise ValueError("A constant collision entered the active relationship record")
        learned[shape_id(law)].add(tuple(law["binding"]))
        l, r = bank.from_nested(left), bank.from_nested(right)
        if bank.canonical_law(l, r) != bank.canonical_law(bank.from_nested(a), bank.from_nested(b)):
            raise ValueError("The template differs from its original observation")
        original_ids.add(bank.canonical_law(l, r)[:2])
        expanded = kb.expand(l), kb.expand(r)
        if expanded[0] == expanded[1]:
            raise ValueError("The record contains a definitional alias")
        diagnostic["observed"] += 1
        diagnostic["cross_tool"] += len((symbols(left) | symbols(right)) & inherited) >= 2
        diagnostic["no_tool_after_unfolding"] += not (
            (symbols(bank.to_nested(expanded[0])) | symbols(bank.to_nested(expanded[1]))) & inherited)
        diagnostic["joined_by_frozen_source_normalizer"] += kb.nf(l) == kb.nf(r)
    ops = primitive_ops(prims)
    arity, cheap = capacity["arity"], capacity["cheap"]
    full, counts, _ = reach(k, arity, ops, capacity["reference"])
    inherited_reach, _, _ = reach(k, arity, ops + learned_ops(parent, nprimitive), cheap)
    headroom = full.keys() - inherited_reach.keys()
    expected = capacity["worlds"][world]
    if counts != expected["reference_counts"] or len(headroom) != expected["eligible_by_seed"][row["seed_id"]]:
        raise ValueError("Registered construction headroom did not reproduce")
    results = {}
    prohibited = {bank.canonical_law(*(bank.from_nested(x) for x in fact["equation"]))[:2]
                  for fact in excluded}
    for name, arm in row["arms"].items():
        working = {f: set(binds) for f, binds in learned.items()}
        for past in (prior_by_arm or {}).get(name, ()):
            if past["confirmed"]:
                working[shape_id(past)].add(tuple(past["binding"]))
        starting_support = {f: len(binds) for f, binds in working.items()}
        seen = original_ids | prohibited
        confirms = Counter()
        confirmed_families = set()
        multibase_families = set()
        news = []
        total_trials = min(row["prefix"]["TOOLS"]["candidates"],
                           spec["windows"] * spec["window_trials"])
        if len(arm["trials"]) != total_trials or len(arm["abstraction"]) != spec["windows"]:
            raise ValueError("An arm did not receive its registered opportunities")
        for fact in arm["trials"]:
            left, right = fact["equation"]
            if fact["equation"] != nested_instance(fact["family"], fact["binding"]):
                raise ValueError("The trial is inconsistent with its reported binding")
            f, binding = shape_id(fact), tuple(fact["binding"])
            l, r = bank.from_nested(left), bank.from_nested(right)
            sig = bank.canonical_law(l, r)[:2]
            if f not in working or binding in working[f] or sig in seen:
                raise ValueError("A proposed relationship was already observed or tested")
            seen.add(sig)
            if fact["support_at_proposal"] != len(working[f]) or fact["initial_support"] != starting_support[f]:
                raise ValueError("The chronological family support trace is inconsistent")
            equal = initial_sem.holds(left, right)
            eligible = equal and has_nonconstant_output(initial_sem, left, right) and kb.expand(l) != kb.expand(r)
            if equal != fact["target_equal"] or eligible != fact["confirmed"]:
                raise ValueError("Independent execution disagrees with a live trial")
            if fact["cross_tool"] != (len((symbols(left) | symbols(right)) & inherited) >= 2):
                raise ValueError("Incorrect attribution to inherited tools")
            if not eligible:
                confirms["equal_but_degenerate"] += equal
                confirms["refuted"] += not equal
                continue
            working[f].add(binding)
            confirmed_families.add(f)
            if starting_support[f] >= 2:
                multibase_families.add(f)
            confirms["confirmed"] += 1
            confirms["cross_tool"] += fact["cross_tool"]
            confirms["from_multibase"] += starting_support[f] >= 2
            confirms["priority_changed"] += fact["priority_changed_by_trials"]
            confirms["prior_transfer_in_support"] += fact["depends_on_newly_confirmed_binding"]
            confirms["already_joined_by_source"] += kb.nf(l) == kb.nf(r)
            if fact["cross_tool"] and len(news) < 12:
                news.append({"lhs": left, "rhs": right})
        novelty = novel_model_witnesses(world, parent, news) if news else None
        final = arm["final"]
        audit = soundness(final, k, prims)
        if audit["false"] or audit["concept_tables_false"] or final["concepts"][:len(inherited)] != parent["concepts"]:
            raise ValueError("The learner's resulting vocabulary failed independent verification")
        final_sem = IndependentSemantics(k, prims, final["concepts"])
        for sym, examples in arm["tool_examples"].items():
            for event in examples:
                if int(sym) not in symbols(event["term"]):
                    raise ValueError("A live construction omitted its credited operator")
                vector = bytes(final_sem.val(event["term"], env)
                               for env in product(range(k), repeat=spec["arity"]))
                if vector.hex() != event["function"]:
                    raise ValueError("Pointwise verification rejected a tool use")
        extended, _, _ = reach(k, arity, ops + learned_ops(final, nprimitive), cheap)
        gains = sorted(headroom & extended.keys())
        bodies = []
        parent_ops = ops + learned_ops(parent, nprimitive)
        admissions = {x["installed"]: x for x in arm["abstraction"] if x["installed"] is not None}
        for c in final["concepts"][len(inherited):]:
            sym = c["sym"]
            parents = sorted(symbols(c["body"]) & inherited)
            live_classes = arm["tool_classes"].get(str(sym), 0)
            solo, _, _ = reach(k, arity, [*parent_ops, (c["arity"], c["table"])], cheap)
            incremental = len(headroom & solo.keys())
            bodies.append({"sym": sym, "body": c["body"], "uses_parent": parents,
                           "live_class_additions": live_classes, "incremental_headroom": incremental,
                           "would_pass_raw_scores": admissions[sym]["passes_raw_scoring_without_routes"],
                           "qualifies": bool(parents and live_classes and incremental)})
        use_by_sym = {str(c["sym"]): c for c in final["concepts"]}
        examples = []
        for key in gains[:4]:
            _, term = extended[key]
            reconstructed = bytes(final_sem.val(term, env) for env in product(range(k), repeat=arity))
            if reconstructed != key:
                raise ValueError("Held-out capability witness failed independent execution")
            examples.append({"function": key.hex(), "program": term,
                             "new_tools_used": sorted(str(s) for s in symbols(term)
                                                      if str(s) in use_by_sym and s not in inherited)})
        results[name] = {**dict(confirms), "trials": total_trials,
                         "distinct_families_extended": len(confirmed_families),
                         "multibase_families_extended": len(multibase_families), "small_model": novelty,
                         "new_tools": bodies, "parent_relative_gains": len(gains), "examples": examples,
                         "qualifying_tools": sum(x["qualifies"] for x in bodies),
                         "costs": arm["costs"], "total_branch_cpu_ns": arm["total_cpu_ns"]}
    a, b = (results[m] for m in contrast)
    signal = a.get("confirmed", 0) - b.get("confirmed", 0) >= 4 and a["multibase_families_extended"] >= 3
    return {"prefix": row["prefix"], "observed_relationships": dict(diagnostic), "headroom": len(headroom),
            "family_signal": signal, "arms": results, "parent_acquisition_cpu_ns": row["parent_acquisition_cpu_ns"]}


def assess(raw, headroom):
    start = process_time_ns()
    config = json.loads(REGISTRY.read_bytes())["learning"]
    worlds = {}
    for w in config["worlds"]:
        rows = {}
        for s in config["seed_ids"]:
            data = json.loads((raw / f"{w}_s{s}.json").read_bytes())
            if (data["world"], data["seed_id"]) != (w, s):
                raise ValueError("Incorrect lineage identity")
            rows[str(s)] = read_lineage(data, headroom, config)
        worlds[w] = {"seeds": rows, "registered_signal": sum(x["family_signal"] for x in rows.values()) >= 2}
    return {"worlds": worlds, "assessment_cpu_ns": process_time_ns() - start}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("headroom", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    dump(args.out, assess(args.raw, json.loads(args.headroom.read_bytes())))
