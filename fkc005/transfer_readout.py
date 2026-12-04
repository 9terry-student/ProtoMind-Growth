"""Evaluate parent-relative tool capacity with an opportunity check before learning."""
import argparse
import json
from pathlib import Path
from time import process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump

from .construction_readout import assess_arm, learned_ops
from .headroom import primitive_ops, reach
from .transfer import REGISTRY, SOURCE, WORLD, source_lineage


def preflight(arity, cheap, extended):
    k, p = make_prims(WORLD)
    primitives = primitive_ops(p)
    ref, base_counts, _ = reach(k, arity, primitives, extended)
    rows = {}
    with ZipFile(SOURCE) as archive:
        for s in range(3):
            snap, sha = source_lineage(archive, s)
            library = learned_ops(snap, len(primitives))
            reachable, _, _ = reach(k, arity, primitives + library, cheap)
            rows[str(s)] = {"source_sha256": sha, "tools": len(library),
                            "parent_reference_coverage": len(ref.keys() & reachable.keys()),
                            "headroom_relative_to_parent": len(ref.keys() - reachable.keys())}
    return {"world": WORLD, "arity": arity, "cheap": cheap, "extended": extended,
            "reference_min_cost_counts": base_counts, "seeds": rows}


def summarize(raw, qualification):
    t0 = process_time_ns()
    conf = json.loads(REGISTRY.read_bytes())
    if qualification != preflight(conf["unseen_arity"], conf["cheap"], conf["extended"]):
        raise ValueError("The registered opportunity check no longer reproduces")
    k, p = make_prims(WORLD)
    primitives = primitive_ops(p)
    arity = conf["unseen_arity"]
    cheap = conf["cheap"]
    ref, _, _ = reach(k, arity, primitives, conf["extended"])
    rows = {}
    for s in conf["seed_ids"]:
        job = json.loads((raw / f"s{s}.json").read_bytes())
        if job["source_sha256"] != qualification["seeds"][str(s)]["source_sha256"]:
            raise ValueError("Mismatched preflight source")
        parent = {"concepts": job["source_concepts"]}
        parent_reach, _, _ = reach(k, arity, primitives + learned_ops(parent, len(primitives)), cheap)
        eligible = ref.keys() - parent_reach.keys()
        if len(eligible) < 25:
            raise ValueError("Insufficient headroom for a generalization readout")
        arms = {}
        for arm, trace in job["arms"].items():
            config = {"cheap_operator_budget": cheap, "unseen_arity": arity}
            details = assess_arm(k, p, trace, {arity: ref}, config)
            reachable, _, _ = reach(k, arity, primitives + learned_ops(trace["final"], len(primitives)), cheap)
            new = eligible & reachable.keys()
            first_new = len(primitives) + trace["inherited_tools"]
            dependent = [sym for sym, t in details["tools"].items() if int(sym) >= first_new
                         and any(d < first_new for d in t["uses_earlier_tools"])]
            arms[arm] = dict(details, inherited=trace["inherited_tools"],
                             new_concepts=details["concepts"] - trace["inherited_tools"],
                             parent_relative_gains=len(new), dependent_tools=dependent)
        rows[str(s)] = {"headroom": len(eligible), "arms": arms,
                        "parent_relative_gain_advantage": (arms["TOOLS"]["parent_relative_gains"]
                                                           > arms["PRIMITIVES"]["parent_relative_gains"])}
    return {"seeds": rows, "generalization_signal": sum(
        r["parent_relative_gain_advantage"] for r in rows.values()) >= 2,
            "assessment_cpu_ns": process_time_ns() - t0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gate = sub.add_parser("preflight")
    gate.add_argument("out", type=Path)
    gate.add_argument("arity", type=int)
    gate.add_argument("cheap", type=int)
    gate.add_argument("extended", type=int)
    score = sub.add_parser("summarize")
    score.add_argument("raw", type=Path)
    score.add_argument("preflight", type=Path)
    score.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "preflight":
        result = preflight(args.arity, args.cheap, args.extended)
    else:
        result = summarize(args.raw, json.loads(args.preflight.read_bytes()))
    dump(args.out, result)
