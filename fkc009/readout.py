"""Verify experience, carried definitions, independently executable gains and realized reuse."""
import argparse
import json
from pathlib import Path
from time import process_time_ns

from fkc002.evaluator.assess import soundness
from fkc004.lineage import dump
from fkc005.construction_readout import symbols
from fkc007.abstraction_readout import audit_admission
from fkc008.readout import Assessment, checked_experience, depth

from .trial import PHASE, REGISTRY, parents


def audit(model, parent, frozen, row):
    cfg = model.cfg
    arity = cfg["arity"]
    current = row["final"]
    admitted = row["admission"]["admitted"]
    concepts = current["concepts"]
    if concepts != parent["concepts"] + ([admitted] if admitted else []):
        raise ValueError("Vocabulary did not preserve its source")
    checked = soundness(current, model.k, model.prims)
    if checked["false"] or checked["concept_tables_false"]:
        raise ValueError("Invalid equation or learned tool table")
    before, base_ops = model.repertoire(parent, arity)
    start_live, _ = model.repertoire(frozen, arity)
    after_live, _ = model.repertoire(current, arity)
    before_wide, _ = model.repertoire(parent, 6)
    initial_wide, _ = model.repertoire(frozen, 6)
    current_wide, ops = model.repertoire(current, 6)
    before_keys, current_keys = before_wide.keys(), current_wide.keys()
    if not before_keys <= current_keys:
        raise ValueError("Exact parent capacity was lost")
    corpus = row["inputs"]["prefix"] + row["inputs"]["suffix"]
    if (len(row["inputs"]["prefix"]) != cfg["prefix"] or len(row["inputs"]["suffix"]) != cfg["suffix"]
            or any(row["generation"][role]["proposals"] != cfg[f"{role}_draws"]
                   for role in ("prefix", "suffix"))):
        raise ValueError("Experience allocation deviated")
    hits, duplicates = audit_admission(row, corpus, base_ops, before, model.k, cfg)
    live, short = checked_experience(row["fresh"], model.k, arity, ops)
    phase_ids = {c["sym"] for c in concepts[len(frozen["concepts"]):]}
    phase_uses = {fp for fp, ids in short.items() if not ids.isdisjoint(phase_ids)}
    own = set()
    deps = []
    if admitted:
        sid = admitted["sym"]
        own = {fp for fp, ids in short.items() if sid in ids}
        deps = sorted(symbols(admitted["body"]) & (phase_ids - {sid}))
    beyond = own - before.keys()
    gain = current_keys - before_keys
    overall_gain = current_keys - initial_wide.keys()
    if sum(row["costs_ns"].values()) != row["actual_cpu_ns"]:
        raise ValueError("Unaccounted phase CPU")
    raw = row["admission"]["candidates"]
    result = {
        "admitted": admitted, "phase_dependencies": deps,
        "qualified": len(gain) > 0 and len(beyond) >= 5 and admitted is not None,
        "unrestricted_gain6": len(gain), "reference_gain6": len(gain & model.reference.keys()),
        "unrestricted_gain5": len(after_live.keys() - before.keys()),
        "unrestricted_cumulative_gain6": len(overall_gain),
        "reference_cumulative_gain6": len(overall_gain & model.reference.keys()),
        "preserved_two_call_functions6": len(before_keys),
        "fresh_classes": len(live), "fresh_tool_short_uses": len(own),
        "fresh_qualified_short_uses": len(beyond),
        "fresh_short_uses_beyond_frozen_with_phase_tools": len(phase_uses - start_live.keys()),
        "candidate_trials": len(raw), "candidate_recurrence": row["admission"]["raw_recurring"],
        "eligible_suffix_classes": row["admission"]["endogenous_opportunities"],
        "cutoff": row["admission"]["deadline_reached"],
        "best_score": max((x["score"] for x in raw if "score" in x), default=None),
        "internal_witness_checks": hits, "verified_duplicate_rejections": duplicates,
        "max_dependency_depth": max(depth(concepts).values(), default=0),
        "stored_table_cells": sum(model.k ** c["arity"] for c in concepts),
        "costs_ns": row["costs_ns"], "actual_cpu_ns": row["actual_cpu_ns"],
        "generation": row["generation"],
    }
    return result, live


def readout(path):
    started = process_time_ns()
    cfg = json.loads(REGISTRY.read_bytes())["learning"]
    ref = json.loads((PHASE.parent / "fkc008/results/development_preflight.json").read_bytes())
    model = Assessment(cfg, ref)
    results = {}
    for i, frozen, paid in parents():
        raw = json.loads((path / f"s{i}.json").read_bytes())
        if raw["seed_id"] != i or raw["parent_cpu_ns"] != paid:
            raise ValueError("Invalid lineage identities or historical CPU")
        arms = {}
        for name in cfg["arms"]:
            parent = frozen
            steps, coverage = [], set()
            if len(raw["arms"][name]) != cfg["cycles"]:
                raise ValueError("Incomplete trajectory")
            for step in raw["arms"][name]:
                checked, classes = audit(model, parent, frozen, step)
                checked["fresh_class_additions"] = len(classes - coverage)
                coverage.update(classes)
                steps.append(checked)
                parent = step["final"]
            cpu = sum(s["actual_cpu_ns"] for s in steps)
            passes = sum(s["qualified"] for s in steps)
            arms[name] = {"cycles": steps, "qualified_cycles": passes, "fresh_union": len(coverage),
                          "recursive_trajectory": passes >= 2 and any(
                              s["qualified"] and s["phase_dependencies"] for s in steps),
                          "successor_cpu_ns": cpu, "all_in_cpu_ns": cpu + paid}
        results[str(i)] = {"arms": arms, "parent_cpu_ns": paid}
    contrasts = {}
    for a, b in (("COMPOSE", "BASE"), ("GUIDED", "BASE"), ("GUIDED", "COMPOSE")):
        wins = sum(result["arms"][a]["qualified_cycles"] > result["arms"][b]["qualified_cycles"]
                   for result in results.values())
        contrasts[f"{a}_over_{b}"] = {"seed_wins": wins, "signal": wins >= 2}
    return {"seeds": results, "contrasts": contrasts, "assessment_cpu_ns": process_time_ns() - started}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    dump(a.out, readout(a.raw))
