"""Independent assessment of exact preservation, actual reuse and paid development."""
import argparse
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc002.evaluator.assess import soundness
from fkc004.lineage import dump
from fkc005.construction_readout import learned_ops
from fkc005.headroom import primitive_ops, reach
from fkc007.abstraction_readout import variables
from fkc007.readout import calls, symbols, vector_oracle
from fkc008.readout import checked_experience
from fkc010.source import WORLD, states

from .trial import REG


class Independent:
    def __init__(self):
        self.k, self.prims = make_prims(WORLD)
        self.primitives = primitive_ops(self.prims)
        self.spaces = {}
        self.reference, _, _ = reach(self.k, 6, self.primitives, 4)

    def ops(self, state):
        return self.primitives + learned_ops(state, len(self.primitives))

    def space(self, ops, arity, active=None):
        reduced = ops if active is None else [ops[s] for s in sorted(active)]
        key = arity, tuple((n, np.asarray(t, dtype=np.uint8).tobytes()) for n, t in reduced)
        if key not in self.spaces:
            self.spaces[key] = reach(self.k, arity, reduced, 2)[0]
        return self.spaces[key].keys()

    def candidates(self, row, ops, active, short, cfg):
        arity = cfg["arity"]
        exact = vector_oracle(self.k, arity, ops)
        earlier = {exact(t).tobytes() for t in row["prefix"]}
        later = {exact(t).tobytes() for t in row["validation"]} - short
        audit = row["admission"]
        novel = audit["scope"] == "NOVEL"
        targets = later - earlier if novel else later
        if (len(targets) != audit["target_count"] or len(later & earlier) != audit["repeated_count"]
                or len(row["prefix"]) != cfg["prefix"] or len(row["validation"]) != cfg["validation"]
                or any(row["generation"][k]["proposals"] != cfg[f"{k}_draws"]
                       for k in ("prefix", "validation"))):
            raise ValueError("Incorrect independent opportunity or cohort count")
        symbol = len(ops)
        scored = []
        checks = 0
        for trial in audit["tests"]:
            if "score" not in trial:
                continue
            body = trial["body"]
            nvars = len(variables(body))
            table = vector_oracle(self.k, nvars, ops)(body)
            new = (0, table[:1]) if len(set(table)) == 1 else (nvars, table)
            oracle = vector_oracle(self.k, arity, ops+[new])
            reused = 0
            for value, term in trial["witness"].items():
                fp = bytes.fromhex(value)
                if (fp not in targets or calls(term) > 2 or symbol not in symbols(term)
                        or not symbols(term) <= active | {symbol} or oracle(term).tobytes() != fp):
                    raise ValueError("Invalid scoped admission witness")
                reused += fp in earlier
                checks += 1
            if trial["score"] != len(trial["witness"]) - calls(body) or reused != trial["repeated_hits"]:
                raise ValueError("Incorrect cost or reused hits")
            scored.append(trial)
        winners = [t for t in scored if t["score"] > 0]
        best = max(winners, key=lambda r: r["score"], default=None)
        installed = audit["installed"]
        if (best is None) != (installed is None) or (best and best["body"] != installed["body"]):
            raise ValueError("Installation disagrees with the scoped criterion")
        return checks, best

    def work(self, row, raw, full, active, arity):
        oracle = vector_oracle(self.k, arity, full)
        recalled = set()
        regions = {}
        for mode, corpus in raw.items():
            result = row["work"]["regions"][mode]
            if len(corpus) != len(result["refactored"]) or len(corpus) != len(result["function"]):
                raise ValueError("Incomplete matched work execution")
            count = saved = 0
            for t, u, value in zip(corpus, result["refactored"], result["function"]):
                if oracle(t).tobytes().hex() != value or oracle(u).tobytes().hex() != value:
                    raise ValueError("Live workload changed its semantics")
                recalled.update(symbols(u) - active)
                delta = calls(t) - calls(u)
                count += delta > 0
                saved += delta
            if count != result["shortened"] or saved != result["calls_saved"]:
                raise ValueError("Incorrect live factoring measure")
            regions[mode] = {"calls_saved": saved, "shortened": count, "requests": len(corpus),
                             "execution_cpu_ns": result["execution_cpu_ns"]}
        observed = {int(s) for s in row["work"]["loaned_symbols"]}
        if recalled != observed or row["work"]["cells_loaned"] != sum(self.k**full[s][0] for s in observed):
            raise ValueError("Misreported retrieval of dormant knowledge")
        return regions, sorted(recalled)

    def cycle(self, row, parent, initial, blind, cfg, name):
        arity = cfg["arity"]
        old, full = self.ops(parent), self.ops(row["final"])
        checked = soundness(row["final"], self.k, self.prims)
        if checked["false"] or checked["concept_tables_false"]:
            raise ValueError("An installed native law or table failed validation")
        installed = row["admission"]["installed"]
        if row["final"]["concepts"] != parent["concepts"] + ([installed] if installed else []):
            raise ValueError("A stored knowledge definition changed")
        active = set(row["starting_active"])
        after = set(row["final_active"])
        if row["admission"]["scope"] != name.split("_")[0]:
            raise ValueError("Admission scope deviated")
        if name.endswith("_FULL") and active != set(range(len(old))):
            raise ValueError("Full control changed its active vocabulary")
        if active != set(range(len(old))) - {p["symbol"] for p in row["organization"] if p["omitted"]}:
            raise ValueError("Active vocabulary disagrees with native decisions")
        if after != active | ({installed["sym"]} if installed else set()):
            raise ValueError("Final active vocabulary differs from the admission")
        original = self.space(old, arity)
        short = self.space(old, arity, active)
        if short != original:
            raise ValueError("Native organization lost its guaranteed arity-five repertoire")
        old6 = self.space(old, 6, active)
        full6 = self.space(old, 6)
        current6 = self.space(full, 6, after)
        start6 = self.space(initial, 6)
        gain = current6 - old6
        checks, winner = self.candidates(row, old, active, short, cfg)
        work, retrieved = self.work(row, blind, full, after, arity)
        classes, short_uses = checked_experience(row["fresh"], self.k, arity, full)
        if any(not symbols(t) <= after for t in row["fresh"]["by_class"].values()) or any(
                not ids <= after for ids in short_uses.values()):
            raise ValueError("Uncued search used dormant operations")
        live = {v for v, ids in short_uses.items() if installed and installed["sym"] in ids} - short
        earlier = {c["sym"] for c in parent["concepts"] if c["sym"] >= len(initial)}
        uses_phase = {v for v, ids in short_uses.items() if ids & (after - set(range(len(initial))))}
        known_phase = self.space(initial, arity)
        if sum(row["costs_ns"].values()) != row["actual_cpu_ns"]:
            raise ValueError("Incorrect process CPU intervals")
        return {"admitted": installed, "gain6": len(gain), "gain6_reference": len(gain & self.reference.keys()),
                "cumulative_gain6": len(current6-start6), "masked_loss6": len(full6-old6),
                "starting_capacity_lost6": len(start6-current6), "live_parent_relative": len(live),
                "live_phase_relative": len(uses_phase-known_phase),
                "phase_dependencies": sorted(symbols(installed["body"]) & earlier) if installed else [],
                "active": sorted(after), "active_cells": sum(self.k**full[s][0] for s in after),
                "stored_cells": sum(self.k**n for n, _ in full), "retrieved": retrieved,
                "work": work, "fresh_classes": len(classes), "work_setup_ns": row["work"]["setup_cpu_ns"],
                "actual_cpu_ns": row["actual_cpu_ns"], "costs_ns": row["costs_ns"],
                "candidate_count": len(row["admission"]["tests"]),
                "available_candidates": row["admission"]["total_recurring"],
                "opportunities": row["admission"]["target_count"],
                "repeat_opportunities": row["admission"]["repeated_count"], "witness_checks": checks,
                "winning_repeated_hits": winner["repeated_hits"] if winner else None,
                "qualified": bool(installed and gain and len(live) >= 5)}, classes


def readout(raw):
    start = process_time_ns()
    cfg = json.loads(REG.read_bytes())["learning"]
    check = Independent()
    results = {}
    for i, states_i, cost in states():
        frozen = states_i["LATE"]
        initial = check.ops(frozen)
        r = json.loads((raw / f"s{i}.json").read_bytes())
        if r["seed_id"] != i or r["inherited_cpu_ns"] != cost["LATE"]:
            raise ValueError("Invalid lineage or historical CPU")
        common_cpu = sum(w["cpu_ns"] for w in r["blind_work"])
        arms = {}
        for name in cfg["arms"]:
            parent = frozen
            union, cycles = set(), []
            if len(r["arms"][name]) != cfg["cycles"]:
                raise ValueError("Incomplete two-cycle lineage")
            for row, common in zip(r["arms"][name], r["blind_work"], strict=True):
                s, new = check.cycle(row, parent, initial, common["terms"], cfg, name)
                s["fresh_additions_over_previous_cycle"] = len(new-union)
                union.update(new)
                cycles.append(s)
                parent = row["final"]
            learn_cpu = sum(s["actual_cpu_ns"] for s in cycles)
            arms[name] = {"cycles": cycles, "fresh_union": len(union), "cycle_cpu_ns": learn_cpu,
                          "all_in_cpu_ns": learn_cpu + common_cpu + cost["LATE"],
                          "qualified_cycles": sum(c["qualified"] for c in cycles)}
        results[str(i)] = {"arms": arms, "inherited_cpu_ns": cost["LATE"], "work_origin_cpu_ns": common_cpu}
    reuse = {m: sum(r["arms"][f"REUSE_{m}"]["qualified_cycles"] >
                    r["arms"][f"NOVEL_{m}"]["qualified_cycles"] for r in results.values())
             for m in ("FULL", "ORGANIZE")}
    organized = {}
    for scope in ("NOVEL", "REUSE"):
        organized[scope] = 0
        for r in results.values():
            a, b = (r["arms"][f"{scope}_{m}"] for m in ("ORGANIZE", "FULL"))
            if (all(not c["starting_capacity_lost6"] and not c["masked_loss6"] for c in a["cycles"])
                    and 100 * a["fresh_union"] >= 105 * b["fresh_union"]):
                organized[scope] += 1
    return {"seeds": results, "reuse_wins": reuse, "organization_wins": organized,
            "reuse_signal": {k: n >= 2 for k, n in reuse.items()},
            "organization_signal": {k: n >= 2 for k, n in organized.items()},
            "assessment_cpu_ns": process_time_ns() - start}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    dump(a.out, readout(a.raw))
