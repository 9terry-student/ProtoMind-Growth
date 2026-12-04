"""Audit executable tools, live use, and independently available bounded functions."""
import argparse
from collections import Counter
import json
from itertools import product
from pathlib import Path
from time import process_time_ns

from fkc001.core.instances import make_prims
from fkc001.evaluator.gt import IndependentSemantics
from fkc002.evaluator.assess import soundness
from fkc004.lineage import dump

from .construction import REGISTRY
from .headroom import primitive_ops, reach


def symbols(term):
    if isinstance(term, int):
        return set()
    return {term[0]}.union(*(symbols(t) for t in term[1:]))


def evidence(k, arity, primitive_sem, extended_sem, base, result, gained):
    for key in sorted(gained)[:4]:
        new_cost, tool_term = result[key]
        old = base.get(key)
        assignments = list(product(range(k), repeat=arity))
        if bytes(extended_sem.val(tool_term, a) for a in assignments) != key:
            raise ValueError("Independent evaluation rejected a bounded-construction witness")
        if old is not None and bytes(primitive_sem.val(old[1], a) for a in assignments) != key:
            raise ValueError("Independent evaluation rejected a primitive witness")
        yield {"function": key.hex(), "tool_cost": new_cost, "tool_term": tool_term,
               "primitive_reference": old}


def learned_ops(snapshot, n):
    ops = []
    for c in snapshot["concepts"]:
        if c["sym"] != n + len(ops) or any(s >= c["sym"] for s in symbols(c["body"])):
            raise ValueError("A learned definition has an invalid dependency")
        ops.append((c["arity"], c["table"]))
    return ops


def difference(reachable, base, cheap):
    gains = set(reachable) - {key for key, (cost, _) in base.items() if cost <= cheap}
    return gains & base.keys(), gains - base.keys()


def assess_arm(k, prims, row, bases, config):
    snap = row["final"]
    audit = soundness(snap, k, prims)
    if audit["false"] or audit["concept_tables_false"]:
        raise ValueError("Independent execution rejected a stored equation or learned table")
    concepts = snap["concepts"]
    count_primitives = len(prims)
    learned = learned_ops(snap, count_primitives)
    base_ops = primitive_ops(prims)
    primitive_sem = IndependentSemantics(k, prims, [])
    extended_sem = IndependentSemantics(k, prims, concepts)
    cheap = config["cheap_operator_budget"]
    unseen = config["unseen_arity"]
    scope = {}
    for arity, base in bases.items():
        reachable, _, apps = reach(k, arity, base_ops + learned, cheap)
        cheapened, beyond = difference(reachable, base, cheap)
        scope[str(arity)] = {"eligible": sum(cost > cheap for cost, _ in base.values()),
                             "gained_in_headroom": len(cheapened), "beyond_reference": len(beyond),
                             "gained_ids": [g.hex() for g in sorted(cheapened)],
                             "primitive_savings": sum(base[g][0] - reachable[g][0] for g in cheapened),
                             "operator_applications": apps,
                             "examples": list(evidence(k, arity, primitive_sem, extended_sem,
                                                       base, reachable, cheapened | beyond))}
    base = bases[unseen]
    nr = len(prims)
    tools = {}
    for c in concepts:
        sym = c["sym"]
        used = row["tool_use"].get(str(sym), {})
        examples = row["tool_examples"].get(str(sym), [])
        for event in examples:
            if sym not in symbols(event["term"]):
                raise ValueError("Tool trace does not contain the claimed symbol")
            semantic = bytes(extended_sem.val(event["term"], assignment)
                             for assignment in product(range(k), repeat=event["arity"]))
            if semantic.hex() != event["function"]:
                raise ValueError("Independent execution rejected the live construction trace")
        tool_sem = IndependentSemantics(k, [*prims, (c["name"], c["arity"], c["table"])], [])
        reach_one, _, _ = reach(k, unseen, base_ops + [learned[sym - nr]], cheap)
        headroom, outside = difference(reach_one, base, cheap)
        live_class = any(used.get(f"{mode}_new_classes", 0) for mode in ("sample", "closure"))
        if live_class and not examples:
            raise ValueError("A credited live class lacks archived examples")
        tools[str(sym)] = {"body": c["body"], "arity": c["arity"],
                           "uses_earlier_tools": sorted(s for s in symbols(c["body"]) if s >= nr),
                           "unseen_headroom_gains_alone": len(headroom),
                           "unseen_beyond_reference_alone": len(outside),
                           "alone_examples": list(evidence(k, unseen, primitive_sem, tool_sem,
                                                           base, reach_one, headroom | outside)),
                           "live": used, "live_examples": examples,
                           "qualifies": live_class and bool(headroom)}
    visits = row["abstraction_audit"]
    reasons = Counter()
    for visit in visits:
        reasons.update(visit.get("semantic_rejects", {}))
    law_links = [i for i, law in enumerate(snap["laws"]) if law["origin"] != "def"
                 and any(s >= count_primitives for s in symbols(law["lhs"]) | symbols(law["rhs"]))]
    return {
        "concepts": len(concepts), "qualifying_tools": sum(t["qualifies"] for t in tools.values()),
        "tools": tools, "scope": scope, "independent_soundness": audit, "law_links": law_links,
        "schema_facts": sum(l["origin"] == "schema" for l in snap["laws"]),
        "native_terms": sum(level["terms"] for level in snap["levels"].values()),
        "abstraction_calls": len(visits),
        "calls_with_mdl_candidates": sum(v.get("selected_corpus", {}).get("above_threshold", 0) > 0
                                         for v in visits),
        "calls_with_admissible_candidate": sum("admissible" in v for v in visits),
        "same_state_raw_only_admissible": sum("admissible" in v and not v["same_state_canonical"]["admissible"]
                                               for v in visits if "same_state_canonical" in v),
        "semantic_rejects": dict(reasons), "actual_cpu_ns": row["actual_cpu_ns"],
    }


def readout(raw, preflight):
    start = process_time_ns()
    cfg = json.loads(REGISTRY.read_bytes())
    conf = cfg["assessment"]
    qualification = json.loads(preflight.read_bytes())
    worlds = {}
    for world in cfg["worlds"]:
        k, prims = make_prims(world)
        bases = {}
        for arity in conf["arities"]:
            base, layers, apps = reach(k, arity, primitive_ops(prims), conf["primitive_reference_budget"])
            counts = qualification["worlds"][world][str(arity)]
            if layers != counts["min_cost_counts"] or apps != counts["table_applications"]:
                raise ValueError("The registered preflight no longer reproduces")
            if arity == conf["unseen_arity"] and counts["headroom"] < 25:
                raise ValueError("No qualified held-out opportunity set")
            bases[arity] = base
        results = {}
        for s in cfg["seed_ids"]:
            run = json.loads((raw / f"{world}_s{s}.json").read_bytes())
            arms = {arm: assess_arm(k, prims, row, bases, conf) for arm, row in run["arms"].items()}
            results[str(s)] = {"arms": arms, "experience_only": bool(
                arms["EXPERIENCE"]["qualifying_tools"] and not arms["CANONICAL"]["qualifying_tools"])}
        worlds[world] = {"seeds": results,
                         "experience_effect": sum(r["experience_only"] for r in results.values()) >= 2}
    return {"worlds": worlds, "assessment_cpu_ns": process_time_ns() - start}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("preflight", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    dump(args.out, readout(args.raw, args.preflight))
