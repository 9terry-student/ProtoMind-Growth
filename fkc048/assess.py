"""Replay native proofs and test independent reconstruction channels on sealed records."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

from fkc045 import verify as V
from fkc046 import verify as H
from fkc046.run import blob, elapsed
from fkc047.observe import digest
from fkc047.run import load
from fkc047.verify import AC, independent_trajectory
from protomind_core.core import (PersistentEndoState, _embed_entail_steps, _strip_wall_clock,
                                build_entailment_index, check_equational_entailment)
from protomind_core.verifier import VerifyStatus, verify_open_equiv_db

from .run import ARMS, plan_for


def key(pair):
    return H.canonical(*map(V.T, pair))


def inventory(strings):
    return {H.canonical(*V.parse_key(row)) for row in strings}


def partitions(record, boundary):
    expected = set(record["calls"])
    H.require(set(record["frames"]) == expected, "missing observation frame")
    cp = record["final_checkpoint"]
    all_edges = {tuple(r) for r in cp["app_cache"] if r[2] is not None}
    previous, following = set(), set()
    for p, frame in sorted(record["frames"].items(), key=lambda item: int(item[0])):
        rows = {tuple(e) for e in frame["new_edges"]}
        H.require(len(rows) == len(frame["new_edges"]) and rows <= all_edges
                  and not rows & (previous | following), "invalid first-seen edge partition")
        (previous if int(p) <= boundary else following).update(rows)
        H.require(len(previous) + len(following) == frame["total_edges"], "edge total differs")
    H.require(previous | following == all_edges, "checkpoint application rows differ")
    H.require(len({r[:2] for r in all_edges}) == len(all_edges), "conflicting application rows")
    return previous, following


def check_boundary(record, prefix, plan):
    keys = ("variant", "seed", "cohort", "plan_digest")
    H.require(all(prefix[k] == record[k] for k in keys), "boundary identity differs")
    cp = prefix["final_checkpoint"]
    period = plan["retirement_period"]
    H.require(cp["completed_periods"] == period
              and digest(_strip_wall_clock(cp)) == prefix["state_digest"], "invalid boundary checkpoint")
    for name in ("frames", "calls", "audit", "sizes"):
        first = {p: v for p, v in record[name].items() if int(p) <= period}
        H.require(first == prefix[name], f"divergent recorded prefix {name}")
    previous, new = partitions(prefix, period)
    H.require(not new and previous == partitions(record, period)[0], "boundary edge identity differs")
    state = cp["online_theory"]
    cycle = prefix["audit"][str(period)]["cycle"]
    for fields, name in ((("active_red", "active_bal"), "active_out_keys"),
                         (("dormant_red", "dormant_bal"), "dormant_out_keys")):
        rows = [H.raw_key(r["lhs"], r["rhs"]) for field in fields for r in state[field]]
        H.require(sorted(rows) == cycle[name], f"boundary {name} differs")
    return previous


def cold_extract(checkpoint, tools, rows):
    # This object has no Core, law inventory, original extractor, prior proof cache or query.
    view = SimpleNamespace(promoted_tool_eids=tuple(tools), exec_allocs=0, theory_allocs=0,
                           unique_eval_calls=0,
                           cfg=SimpleNamespace(charge_theory_to_budget=checkpoint["config"]["charge_theory_to_budget"]),
                           app_cache={(f, a): e for f, a, e in sorted(rows)},
                           export_minimal_dag=lambda ids: H.make_dag(checkpoint, ids))
    cfg = checkpoint["config"]
    opts = ("max_tree_leaves", "max_pat_size", "min_shared_support", "min_erase_support",
            "lgg_bucket_cap", "min_lgg_support", "max_lift_vars", "subsumption_max_steps")
    extractor = PersistentEndoState(**{k: cfg["endo_" + k] for k in opts},
                                    compact_storage=True, propagate_old_edges=True)
    result = extractor.update(view, verify_direct_mult_all=False, verify_ground_sample_count=0,
                              classify_weak=False, accumulate_ledger=False, measure_state_bytes=True)
    H.require(extractor.seen_edges == rows, "cold extraction consumed different observations")
    materialized = {key((r["lhs"], r["rhs"])) for name in ("tier2a_reducing_min", "tier2b_balanced_min")
                    for r in result[name]}
    candidates = {}
    for l, r, nv, source, support, witnesses in extractor.proved.values():
        candidates[key((l, r))] = {"law": [l, r], "source": source, "witnesses": witnesses,
                                  "nvars": nv, "support": support}
    H.require(materialized <= set(candidates), "cold minimal law was not proved")
    return {"materialized": sorted(materialized), "proved": candidates, "edges": len(rows),
            "edges_sha256": digest(sorted(rows)), "ledger": result["cost_ledger"],
            "ground_support": {key(pair) for pair in extractor.active_tier1_sorted()}}


def verify_equation(pair, db):
    status, reason = verify_open_equiv_db(*pair, db, **V.BUDGETS["law_reproof"])
    H.require(status == VerifyStatus.PROVED, f"law reproof failed: {reason}")


def check_steps(pair, result, red, bal):
    l, r = map(V.T, pair)
    maps = [{V.key(*x): x for x in rows} for rows in (red, bal)]
    left, wl = V.replay(l, result["left_steps"], *maps, forbid=V.key(l, r))
    right, wr = V.replay(r, result["right_steps"], *maps, forbid=V.key(l, r))
    H.require(left is not None and left == right == V.T(result["meeting_term"]),
              f"final-pool proof does not replay: {wl}, {wr}")


def final_proofs(targets, cycle, db):
    base = set(cycle["base_keys"])
    active = sorted((V.parse_key(r) for r in cycle["active_out_keys"]),
                    key=lambda pair: V.sort_key(*pair, base))
    pure = [[p for p in active if (V.size(p[0]) > V.size(p[1])) == reducing]
            for reducing in (True, False)]
    serialized = [[tuple(map(V.J, p)) for p in rows] for rows in pure]
    index = build_entailment_index(*serialized)
    for target in targets:
        pair = [target["event"]["orig_lhs"], target["event"]["orig_rhs"]]
        result = check_equational_entailment(
            *pair, *serialized, lemma_db=db, max_nodes=AC["max_nodes"],
            max_term_size=AC["max_term_size"], fwd_rewrite_steps=AC["rw_steps"],
            enable_countermodel=False, index=index)
        if result["status"] == "ENTAILED_VERIFIED":
            for name in ("left_steps", "right_steps"):
                result[name] = _embed_entail_steps(result[name], sum(serialized, []))
            check_steps(pair, result, *pure)
        else:
            H.require(result["status"] == "UNESTABLISHED_WITHIN_BUDGET", "unexpected proof classification")
        target["retained_active_proof"] = result


def targets_at(record, boundary):
    bundle = record["audit"][str(boundary)]
    cycle = bundle["cycle"]
    absent_from = inventory(cycle["active_out_keys"] + cycle["dormant_out_keys"])
    targets = {}
    for i, event in enumerate(bundle["revision"]["decision_log"]):
        k = key((event["orig_lhs"], event["orig_rhs"]))
        if event["action"].startswith(("DELETE_", "MODIFY_")) and k not in absent_from:
            targets.setdefault(k, {"index": i, "event": event})
    return targets


def native_routes(record, boundary, targets):
    routes = {k: [] for k in targets}
    for p in sorted(record["audit"], key=int):
        if int(p) <= boundary:
            continue
        bundle, call = record["audit"][p], record["calls"][p]
        cycle = bundle["cycle"]
        stages = {
            "base": inventory(cycle["base_keys"]),
            "input": inventory(cycle["expansion_input_keys"]),
            "raw": {key((r["lhs"], r["rhs"])) for r in call["raw"].values()},
            "modification": {key((r["new_lhs"], r["new_rhs"])) for r in bundle["revision"]["decision_log"]
                             if r["action"].startswith("MODIFY_")},
            "active": inventory(cycle["active_out_keys"]),
            "dormant": inventory(cycle["dormant_out_keys"]),
        }
        for k in routes:
            labels = [s for s, values in stages.items() if k in values]
            if labels:
                routes[k].append({"period": int(p), "stages": labels})
    return routes


def assess_arm(record, prefix, seed, arm, plan, cohort):
    boundary = plan["retirement_period"]
    H.require(record["plan_digest"] == digest(plan) and record["cohort"] == cohort, "wrong plan")
    native, certificate_cost = elapsed(lambda: independent_trajectory(record, arm, seed, 4, plan, None))
    old = check_boundary(record, prefix, plan)
    _, new = partitions(record, boundary)
    targets = targets_at(record, boundary)
    cp = record["final_checkpoint"]
    bcycle = record["audit"][str(boundary)]["cycle"]
    tools = record["audit"][str(plan["periods"])]["cycle"]["tool_eids"]
    H.require(tools[:len(bcycle["tool_eids"])] == bcycle["tool_eids"], "tool identities changed")
    db = H.ledger_for(H.make_dag(cp, tools), tools)
    _, proof_cost = elapsed(lambda: final_proofs(targets.values(), bcycle, db[:len(bcycle["tool_eids"])]))
    cached_rounds = {}
    for label, source in (("boundary", prefix["final_checkpoint"]), ("final", cp)):
        endogenous = PersistentEndoState.from_dict(source["online_endo_state"])
        cached_rounds[label] = {key((l, r)): {"law": [l, r], "source": s, "support": n, "witnesses": w}
                                for l, r, _, s, n, w in endogenous.proved.values()}
    for k, target in targets.items():
        pair = [target["event"]["orig_lhs"], target["event"]["orig_rhs"]]
        verify_equation(pair, db)
        target["cold"] = {}
        target["cached_endogenous"] = {label: records[k] for label, records in cached_rounds.items()
                                       if k in records}
    channels = {}
    for channel, rows in (("old", old), ("new", new), ("all", old | new), ("empty", set())):
        cold, timing = elapsed(lambda: cold_extract(cp, tools, rows))
        if channel == "empty":
            H.require(not cold["proved"], "empty extraction invented observed support")
        # Reprove the complete minimized outputs and any recovered subsumed target.
        materialized = set(cold["materialized"])
        verify_cpu, verify_wall = process_time(), perf_counter()
        for k in materialized | (cold["proved"].keys() & targets.keys()):
            verify_equation(cold["proved"][k]["law"], db)
        for k in cold["proved"].keys() & targets.keys():
            for pair in cold["proved"][k]["witnesses"]:
                H.require(key(pair) in cold["ground_support"], "cold witness is absent from this observation stream")
                verify_equation(pair, db)
        for k, target in targets.items():
            if k in cold["proved"]:
                target["cold"][channel] = {**cold["proved"][k], "materialized": k in materialized}
        channels[channel] = {k: v for k, v in cold.items() if k not in ("proved", "materialized", "ground_support")}
        channels[channel].update(timing=timing, verification={"cpu_s": process_time() - verify_cpu,
                                                               "wall_s": perf_counter() - verify_wall},
                                 proved_count=len(cold["proved"]),
                                 minimal_count=len(materialized))
    for k, route in native_routes(record, boundary, targets).items():
        targets[k]["native"] = route
    return {"seed": seed, "arm": arm, "targets": targets, "cold_channels": channels, "native": native,
            "sizes": record["sizes"], "native_verification": certificate_cost, "proof_cost": proof_cost,
            "boundary_deactivation": sum(a["action"].startswith("DEACTIVATE_") for a in
                record["audit"][str(boundary)]["revision"]["decision_log"])}


def summary(arms):
    c = Counter()
    for t in arms["targets"].values():
        event, reads = t["event"], t["cold"]
        c["eligible"] += 1
        c[event["action"]] += 1
        c["final_pool_proof"] += t["retained_active_proof"]["status"] == "ENTAILED_VERIFIED"
        for group in ("old", "new", "all"):
            c[group + "_proved"] += group in reads
            c[group + "_materialized"] += bool(reads.get(group, {}).get("materialized"))
        c["old_not_new"] += "old" in reads and "new" not in reads
        c["new_not_old"] += "new" in reads and "old" not in reads
        c["old_materialized_new_unresolved"] += bool(reads.get("old", {}).get("materialized")) and "new" not in reads
        c["old_not_all"] += "old" in reads and "all" not in reads
        c["cached_at_retirement"] += "boundary" in t["cached_endogenous"]
        c["all_only"] += "all" in reads and not ({"old", "new"} & reads.keys())
        c["return_active"] += any("active" in k["stages"] for k in t["native"])
        c["return_base"] += any("base" in k["stages"] for k in t["native"])
        c["short_lost_proof"] += (event["action"] == "DELETE_ENTAILED_SHORT"
                                  and t["retained_active_proof"]["status"] != "ENTAILED_VERIFIED")
    return dict(c)


def verdicts(jobs, minimum_lineages):
    minimum = minimum_lineages
    old = sorted({row["seed"] for row in jobs
                  if row["summary"]["old_materialized_new_unresolved"]})
    eligible = [row for row in jobs if row["summary"].get("DELETE_ENTAILED_SHORT", 0)]
    short_seeds = sorted({row["seed"] for row in eligible})
    shortcomings = sum(row["summary"]["short_lost_proof"] for row in eligible)
    registered = {
        "H1_observation_stream": {"seeds": old, "verdict":
                                  "SUPPORTED" if len(old) >= minimum else "NOT_SUPPORTED"},
        "H2_short_deletion": {"seeds": short_seeds, "unresolved": shortcomings,
                              "cases": sum(row["summary"]["DELETE_ENTAILED_SHORT"] for row in eligible),
                              "verdict": ("INSUFFICIENT_OPPORTUNITY" if len(short_seeds) < minimum
                                          else "NOT_SUPPORTED" if shortcomings else "SUPPORTED")},
    }
    return registered


def assess(cohort, raw, out):
    plan = plan_for(cohort)
    jobs = []
    cpu, wall = process_time(), perf_counter()
    for seed in plan["seeds"]:
        for arm in ARMS:
            p = raw / str(seed)
            record = load(p / f"{arm}.json.gz")
            prefix = load(p / f"{arm}-boundary.json.gz")
            row = assess_arm(record, prefix, seed, arm, plan, cohort)
            row["summary"] = summary(row)
            jobs.append(row)
            print(seed, arm, row["summary"], flush=True)
    registered = verdicts(jobs, plan["minimum_lineages"]) if cohort == "confirmatory" else {}
    with out.open("xb") as f:
        f.write(blob({"cohort": cohort, "integrity": "PASSED", "arms": jobs,
                     "registered": registered, "timing": {"cpu_s": process_time()-cpu,
                     "wall_s": perf_counter()-wall}}) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("pilot", "confirmatory"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assess(args.cohort, args.raw, args.out)


if __name__ == "__main__":
    main()
