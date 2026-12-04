"""Independent soundness, lineage, expressivity and actual-use assessment."""
import argparse
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc002.evaluator.assess import soundness
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops, symbols
from fkc005.headroom import primitive_ops, reach
from fkc007.abstraction_readout import audit_admission
from fkc007.readout import calls, vector_oracle

from .trajectory import PHASE, REGISTRY, WORLD, warm_starts


def checked_experience(row, k, arity, ops):
    oracle = vector_oracle(k, arity, ops)
    reps = row["by_class"]
    if len(reps) != row["counts"]["classes"]:
        raise ValueError("Experience count disagrees with the archived classes")
    for fingerprint, term in reps.items():
        if oracle(term).tobytes().hex() != fingerprint:
            raise ValueError("Invalid executed class representative")
    short = {}
    for fingerprint, term in row["two_call_with_tool"].items():
        if calls(term) > 2 or oracle(term).tobytes().hex() != fingerprint or fingerprint not in reps:
            raise ValueError("Invalid short execution witness")
        short[bytes.fromhex(fingerprint)] = symbols(term)
    return {bytes.fromhex(key) for key in reps}, short


def depth(concepts):
    depths = {}
    for c in concepts:
        depths[c["sym"]] = 1 + max((depths.get(s, 0) for s in symbols(c["body"])), default=0)
    return depths


class Assessment:
    def __init__(self, cfg, preflight):
        self.cfg = cfg
        self.k, self.prims = make_prims(WORLD)
        self.base = primitive_ops(self.prims)
        self.reference, counts, _ = reach(self.k, 6, self.base, 4)
        if counts != preflight["heldout_reference_layers"]:
            raise ValueError("Preflight reference space changed")
        self.repertoires = {}

    def repertoire(self, snapshot, arity):
        ops = self.base + learned_ops(snapshot, len(self.base))
        key = arity, tuple((n, np.asarray(t, dtype=np.uint8).tobytes()) for n, t in ops)
        if key not in self.repertoires:
            self.repertoires[key], _, _ = reach(self.k, arity, ops, 2)
        return self.repertoires[key], ops

    def audit(self, row, parent, warm, arm):
        arity = self.cfg["arity"]
        end = row["final"]
        old = parent["concepts"]
        concepts = end["concepts"]
        admitted = row["admission"]["admitted"]
        if row["input_count"] != len(old) or concepts != old + ([admitted] if admitted else []):
            raise ValueError("Invalid cycle inheritance or admission")
        checked = soundness(end, self.k, self.prims)
        if checked["false"] or checked["concept_tables_false"]:
            raise ValueError("Independent soundness check failed")
        pre, parent_ops = self.repertoire(parent, arity)
        post, final_ops = self.repertoire(end, 6)
        prior, _ = self.repertoire(parent, 6)
        basis, _ = self.repertoire(warm, 6)
        if not prior.keys() <= post.keys():
            raise ValueError("A verified parent capability was lost")
        exp, _ = checked_experience(row["before"], self.k, arity, parent_ops)
        succ, short = checked_experience(row["after"], self.k, arity, final_ops)
        if row["before"]["counts"]["proposals"] != self.cfg["experience_draws"]:
            raise ValueError("Fixed proposal allocation deviated")
        corpus = row["before"]["corpus"]
        admission = row["admission"]
        phase_ids = {c["sym"] for c in old[len(warm["concepts"]):]}
        if arm != "STOCK":
            witness_checks, duplicate_checks = audit_admission(row, corpus, parent_ops, pre,
                                                               self.k, self.cfg)
        else:
            witness_checks = duplicate_checks = 0
        newer_used = {f for f, used in short.items() if not used.isdisjoint(phase_ids)}
        current_uses = {f for f, used in short.items() if admitted and admitted["sym"] in used}
        current_gains = current_uses - pre.keys()
        ref_gains = (post.keys() - prior.keys()) & self.reference.keys()
        available_gains = (post.keys() - basis.keys()) & self.reference.keys()
        dependencies = sorted(symbols(admitted["body"]) & phase_ids) if admitted else []
        scores = [c for c in admission.get("candidates", []) if "score" in c]
        selected = next((c for c in scores if admitted and c["body"] == admitted["body"]), None)
        if row["actual_cpu_ns"] != sum(row["costs_ns"].values()):
            raise ValueError("Unaccounted paid phase")
        result = {
            "tool_count": len(concepts), "admitted": admitted,
            "stored_tool_table_cells": sum(self.k ** c["arity"] for c in concepts),
            "max_depth": max(depth(concepts).values(), default=0),
            "phase_dependencies": dependencies, "new_exact_reference": len(ref_gains),
            "reference_gain_over_warm": len(available_gains),
            "new_exact_unrestricted": len(post.keys() - prior.keys()),
            "reference_headroom_remaining": len(self.reference.keys() - post.keys()),
            "parent_capabilities_preserved": len(prior),
            "pre_classes": len(exp), "post_classes": len(succ),
            "before_after_union": len(exp | succ), "post_two_call_using_phase_parent": len(newer_used),
            "post_new_tool_uses": len(current_uses), "post_new_tool_parent_relative": len(current_gains),
            "eligible_internal_classes": admission.get("endogenous_opportunities"),
            "candidates_tried": len(admission.get("candidates", [])),
            "with_phase_parent_tried": sum(not symbols(c["body"]).isdisjoint(phase_ids)
                                          for c in admission.get("candidates", [])),
            "nonredundant_tried": len(scores), "admission_cutoff": admission.get("deadline_reached", False),
            "selected_stock_score": selected.get("stock_bits") if selected else None,
            "stock": admission.get("stock"),
            "internal_witness_checks": witness_checks, "duplicate_checks": duplicate_checks,
            "positive": bool(ref_gains and current_gains and admitted),
            "costs_ns": row["costs_ns"], "actual_cpu_ns": row["actual_cpu_ns"],
        }
        return result, exp, succ


def readout(archive, registry=REGISTRY):
    start = process_time_ns()
    cfg = json.loads(registry.read_bytes())["learning"]
    preflight = json.loads((PHASE / "results/development_preflight.json").read_bytes())
    assessment = Assessment(cfg, preflight)
    records = {}
    for i, warm, paid in warm_starts():
        results = json.loads((archive / f"s{i}.json").read_bytes())
        if results["seed_id"] != i or results["inherited_cpu_ns"] != paid:
            raise ValueError("Invalid lineage or historical budget")
        warm_space, _ = assessment.repertoire(warm, 6)
        if len(assessment.reference.keys() - warm_space.keys()) != preflight["rows"][str(i)]["reference_headroom"]:
            raise ValueError("Warm headroom does not agree with the preflight")
        arms = {}
        for arm in cfg["arms"]:
            parent, coverage = warm, set()
            cycles = []
            if len(results["arms"][arm]) != cfg["cycles"]:
                raise ValueError("Incomplete developmental trajectory")
            for row in results["arms"][arm]:
                checked, exp, succ = assessment.audit(row, parent, warm, arm)
                checked["new_global_coverage"] = len((exp | succ) - coverage)
                coverage.update(exp | succ)
                checked["cumulative_coverage"] = len(coverage)
                cycles.append(checked)
                if arm != "RESET":
                    parent = row["final"]
            new_cpu = sum(c["actual_cpu_ns"] for c in cycles)
            arms[arm] = {"cycles": cycles, "successor_cpu_ns": new_cpu,
                         "all_in_cpu_ns": paid + new_cpu, "coverage": len(coverage)}
        carried = arms["CARRY"]["cycles"]
        sustained = (sum(c["positive"] for c in carried) >= 2
                     and any(c["positive"] and c["phase_dependencies"] for c in carried[2:]))
        records[str(i)] = {"arms": arms, "inherited_cpu_ns": paid, "sustained": sustained,
                           "carry_minus_reset_final_reference": carried[-1]["reference_gain_over_warm"]
                           - arms["RESET"]["cycles"][-1]["reference_gain_over_warm"]}
    return {"seeds": records, "sustained_signal": sum(r["sustained"] for r in records.values()) >= 2,
            "assessment_cpu_ns": process_time_ns() - start}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--registry", type=Path, default=REGISTRY)
    args = p.parse_args()
    dump(args.out, readout(args.raw, args.registry))
