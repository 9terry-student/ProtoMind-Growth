"""Independent proof replay and verification of matched extraction and reconsideration scopes."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter, process_time

from fkc045 import verify as V
from fkc046 import verify as H
from fkc046.run import blob
from fkc047.observe import digest
from fkc047.provenance import replay
from fkc047.run import load
from fkc047.verify import AC, finite_key, merge_proof_stats
from fkc048.assess import final_proofs, verify_equation
from protomind_core.core import _strip_wall_clock

from .run import ARMS, plan_for

INPUTS = ("input_sr", "input_bal", "input_dorm_sr", "input_dorm_bal")
OUTPUTS = ("output_sr_keys", "output_bal_keys", "output_dorm_sr_keys", "output_dorm_bal_keys")


def require(flag, why):
    H.require(flag, why)


def rule_key(r):
    return H.raw_key(r["lhs"], r["rhs"])


def groups(pools):
    return [sorted(map(rule_key, rules)) for rules in pools]


def audit_groups(rev, inputs):
    return ([sorted(H.raw_key(*p) for p in rev[field]) for field in INPUTS]
            if inputs else [sorted(rev[k]) for k in OUTPUTS])


def state_ok(record, plan, seed, arm, begin, end):
    cp = record["final_checkpoint"]
    ticks = {str(p) for p in range(begin, end+1, 4)}
    require(record["arm"] == arm and record["seed"] == seed
            and record["cohort"] == plan["cohort"] and record["plan_digest"] == digest(plan)
            and cp["core_version"] == "1.9.0" and cp["config"]["seed"] == seed
            and cp["config"]["coherent_retention"] == "experience"
            and cp["config"]["allocs_per_period"] == plan["allocs_per_period"]
            and cp["completed_periods"] == end, "incorrect run identity")
    require(set(record["audit"]) == set(record["calls"]) == set(record["scopes"]) ==
            set(record["sizes"]) == ticks, "missing refresh records")
    require(record["state_digest"] == digest(_strip_wall_clock(cp)), "state digest mismatch")
    require(cp["dangling_or_cyclic_errors"] == 0, "invalid Core execution")
    sizes = record["sizes"][str(end)]
    require(sizes["bytes"] == len(blob(cp)) and sizes["parts"] == {k: len(blob(v)) for k, v in cp.items()},
            "whole checkpoint accounting differs")


def setup_ok(record, prefix, arm):
    cp = prefix["final_checkpoint"]
    setup = record["setup"]
    require(record["begin"] == prefix["state_digest"] and setup["pre"] == digest(cp),
            "wrong matched pre-intervention checkpoint")
    delta = setup["delta"]
    if arm == "native":
        require(not delta, "native state changed")
        return
    require(set(delta) == {"online_endo_state"}, "setup changed unrelated operational fields")
    reset = delta["online_endo_state"]
    require(reset["params"] == cp["online_endo_state"]["params"] and reset["update_count"] == 0
            and reset["verified_threshold_count"] == 0
            and all(not v for k, v in reset.items() if k not in {"params", "v"}),
            "extractor reset retained historical data")


def exposure_ok(record, prefix, cutoff):
    cache = record["final_checkpoint"]["app_cache"]
    old = [] if prefix is None else prefix["final_checkpoint"]["app_cache"]
    require(cache[:len(old)] == old, "execution cache prefix changed")
    require(len({tuple(r[:2]) for r in cache}) == len(cache), "duplicate cache keys")
    old_seen = set()
    if prefix is not None and cutoff is None:
        old_seen = {tuple(r) for r in old if r[2] is not None}
    projected = cutoff is not None
    cut = cutoff or 0
    require(set(record["exposure"]) == (set(record["scopes"]) if projected else set()), "wrong projection schedule")
    result, highwater = {}, len(old)
    for p, s in sorted(record["scopes"].items(), key=lambda x: int(x[0])):
        require(highwater <= s["application_count"] <= len(cache), "invalid application checkpoint count")
        highwater = s["application_count"]
        current = cache[:highwater]
        require(digest(current) == s["cache_order_sha256"], "cache order/prefix differs")
        selected = {tuple(r) for r in current[cut:] if r[2] is not None}
        require(len(selected) == s["state_edges"] and digest(sorted(selected)) == s["state_edges_sha256"],
                "extractor state includes a missing or out-of-scope edge")
        if projected:
            e = record["exposure"][p]
            require(e["cut"] == cut and e["visible_count"] == len(selected) and e["full_rows"] == len(current)
                    and e["visible_sha256"] == digest(sorted(selected))
                    and e["ingested"] == len(selected-old_seen), "processed observation exposure differs")
        result[p] = {"included": len(selected), "excluded_successes": sum(r[2] is not None for r in current[:cut]),
                     "actual_cached_rows": len(current), "ground": s["ground"], "proved": s["proved"]}
        old_seen = selected
    cp = record["final_checkpoint"]["online_endo_state"]
    require(highwater == len(cache) and old_seen == set(map(tuple, cp["seen_edges"])),
            "terminal extractor differs from exposure")
    supporting = {tuple(e[:3]) for e in cp["edge_to_gk"]}
    require(supporting <= old_seen, "terminal ground evidence uses an excluded row")
    active = {H.raw_key(*cp["gk_pair"][e[-1]]) for e in cp["edge_to_gk"]}
    final = record["audit"][str(record["final_checkpoint"]["completed_periods"])]["cycle"]
    require(active == {H.raw_key(*pair) for pair in final["experience"]},
            "terminal ground evidence differs from revision experience")
    return result


def evidence_context(cycle, scopes, db, max_cands):
    return {"acc": AC, "base": set(cycle["base_keys"]), "arm": {"phase2": True, "order": "largest_first"},
            "experience": [tuple(map(V.T, r)) for r in cycle["experience"]], "ldb": db,
            "teids": cycle["tool_eids"], "hit_free": False, "max_cands": max_cands}


def validate_revision(rev, cycle, scopes, db, max_cands):
    require(rev["tool_eids"] == cycle["tool_eids"] and rev["revision_base_keys"] == cycle["base_keys"],
            "revision used wrong base or tool environment")
    for d in rev["decision_log"]:
        key = H.raw_key(d["orig_lhs"], d["orig_rhs"])
        if d["action"] == "REACTIVATE_OBSERVED_SHORTCUT":
            require(d["trigger_term"] in scopes["observed_terms"], "observed shortcut lacked its trigger")
        if "online_hit_count" in d:
            require(d["online_hit_count"] == scopes["law_hits"].get(key, 0), "wrong operational hit evidence")
    check = V.replay_revision(rev, evidence_context(cycle, scopes, db, max_cands))
    require(check["exact"] and not check["failures"] and not check["leaked"] and check["action_counts_match"]
            and check["deleted_match"] and not check["mods"]["dag_fail"],
            f"revision replay failed: {check['failures'][:3]}")
    return check["log_counts"]


def context_sha(pools, evidence):
    ignored = {"examined_keys", "phase2_max_cands", "dormant_sr", "dormant_bal"}
    return digest([pools, {k: v for k, v in evidence.items() if k not in ignored}])


def linked_chain(data, rev, cycle, scopes, db, budget, last, counts):
    evidence = data["context_evidence"]
    observed = scopes["observed_terms"]
    require(evidence["experience"] == cycle["experience"] and evidence["tool_eids"] == cycle["tool_eids"]
            and evidence["hit_counts"] == scopes["law_hits"] and evidence["observed_terms"] == observed
            and sorted("==".join(a) for a in evidence["base_keys"]) == cycle["base_keys"]
            and evidence["examined_keys"] == [] and evidence["phase2_max_cands"] is None
            and evidence["max_rw_steps"] == AC["rw_steps"] and not evidence["phase2_exclude_base"]
            and evidence["enable_phase2"] and evidence["phase2_max_nodes"] == AC["max_nodes"]
            and evidence["phase2_max_term_size"] == AC["max_term_size"]
            and evidence["short_entail_steps"] == AC["short_steps"] and not evidence["phase2_enable_cm"],
            "collective review decision context differs")
    require(last == data["incoming_certificate"] and data["first_output"] == rev
            and audit_groups(rev, True) == groups(data["first_input"])
            and audit_groups(rev, False) == groups(data["first_pool_output"]),
            "collective review first pass mismatch")
    state = data["first_pool_output"]
    seen, spent = set(), 0
    for row in data["passes"]:
        expected = context_sha(state, evidence)
        visits = max(1, sum(map(len, state)))
        require(row["input"] == state and row["context"] == expected and expected not in seen
                and expected != last and row["slots"] == visits and spent + visits <= budget,
                "collective pass repeated, reused, exceeded bound, or broke chronological scope")
        seen.add(expected)
        spent += visits
        other = row["audit"]
        require(groups(state) == audit_groups(other, True) and groups(row["output"]) == audit_groups(other, False)
                and not other["examined_keys_in"] and other["summary_counts"]["phase2_deferred_budget"] == 0,
                "invalid independent collective pass")
        counts.update(validate_revision(other, cycle, scopes, db, visits))
        state = row["output"]
        end = context_sha(state, evidence)
        require(row["output_context"] == end, "incorrect collective output fingerprint")
        if expected == end:
            last = end
    end = context_sha(state, evidence)
    if end == last:
        stop = "STABLE" if data["passes"] else "REUSED"
    elif end in seen:
        stop, last = "REPEATED_CONTEXT", None
    else:
        require(spent + max(1, sum(map(len, state))) > budget, "collective review stopped before budget or repetition")
        stop, last = "DEFERRED_BUDGET", None
    require(data["stop"] == stop and data["stop_context"] == end and data["outgoing_certificate"] == last
            and data["spent"] == spent, "false collective completion certificate")
    return groups(state), last


def scopes(record, plan, seed, arm, prefix=None):
    b, h = plan["boundary"], plan["periods"]
    state_ok(record, plan, seed, arm, b+4 if prefix else 4, h if prefix else b)
    if prefix:
        setup_ok(record, prefix, arm)
    cutoff = len(prefix["final_checkpoint"]["app_cache"]) if arm in {"cut", "linked"} else (
        0 if arm == "full" else None)
    observation = exposure_ok(record, prefix, cutoff)
    expected_linked = set(record["calls"]) if arm == "linked" else set()
    require(set(record["linked"]) == expected_linked, "wrong collective schedule")
    previous = prefix["final_checkpoint"]["online_theory"] if prefix else None
    processed = set(previous["processed_keys"]) if previous else set()
    dormant = (groups([previous[k] for k in ("dormant_red","dormant_bal")]) if previous else [[],[]])
    proofs, decisions, extra = Counter(), Counter(), Counter()
    cp, cert = record["final_checkpoint"], None
    shapes, checked_laws = {}, set()
    for p in sorted(record["calls"], key=int):
        cycle, rev = (record["audit"][p][k] for k in ("cycle", "revision"))
        call, scope = record["calls"][p], record["scopes"][p]
        kwargs = call["context"]["kwargs"]
        env = kwargs["admission_gate_cfg"]
        teids = cycle["tool_eids"]
        db = H.ledger_for(H.make_dag(cp, teids), teids)
        require(call["context"]["tools"] == teids and env["experience"] == cycle["experience"]
                and all(env[k] == AC[k] for k in ("rw_steps", "max_nodes", "max_term_size", "short_steps")),
                "constructor environment differs")
        direct = [r for r in cycle["experience"] if isinstance(r[0], list)
                  and all(type(v) is int for v in [*r[0],r[1]])]
        require(kwargs["ground_eqs"] == direct and audit_groups(rev, True)[2:] == dormant,
                "unavailable ground equation or dormant premise")
        require(set("==".join(k) for k in kwargs["delta_processed_keys"]) == processed
                and sorted("==".join(x) for x in env["base_keys"]) == cycle["base_keys"]
                and sorted(H.raw_key(*p) for p in call["context"]["red"] + call["context"]["bal"]) ==
                    cycle["expansion_input_keys"], "construction premise history differs")
        merge_proof_stats(proofs, replay(call, f"{seed}/{arm}/{p}/return", db))
        require(sorted(rule_key(x) for x in cycle["expansion"]["new_min"]) == sorted(call["minimal"])
                and sorted(audit_groups(rev,True)[0]+audit_groups(rev,True)[1]) == cycle["revision_input_keys"],
                "expansion and revision inputs differ")
        decisions.update(validate_revision(rev, cycle, scope, db, AC["max_cands"]))
        out = audit_groups(rev, False)
        for l,r in call["context"]["red"] + call["context"]["bal"] + rev["input_dorm_sr"] + rev["input_dorm_bal"]:
            k = H.raw_key(l,r)
            if k not in checked_laws:
                verify_equation((l,r),db)
                checked_laws.add(k)
        if arm == "linked":
            out, cert = linked_chain(record["linked"][p], rev, cycle, scope, db, plan["closure_slots"], cert, extra)
        require(sorted(out[0]+out[1]) == cycle["active_out_keys"]
                and sorted(out[2]+out[3]) == cycle["dormant_out_keys"], "revision output not adopted by Core")
        dormant = out[2:]
        processed = set(cycle["processed_keys_out"])
        identities = [cp["id_key"][i] for i in teids]
        translate = lambda x: finite_key(x, identities)
        inv = lambda rows: set(translate(tuple(V.J(x) for x in V.parse_key(k))) for k in rows)
        raw = {translate((r["lhs"],r["rhs"])): r for r in call["raw"].values()}
        shapes[p] = {"active": inv(cycle["active_out_keys"]), "dormant": inv(cycle["dormant_out_keys"]),
                     "base": inv(cycle["base_keys"]), "premises": inv(cycle["expansion_input_keys"]), "raw": raw}
    terminal = cp["online_theory"]
    require(out == groups([terminal[k] for k in ("active_red","active_bal","dormant_red","dormant_bal")])
            and set(terminal["processed_keys"]) == processed, "terminal theory differs from verified output")
    return {"proofs": proofs, "decisions": decisions, "extra_decisions": extra, "observations": observation,
            "premise_reproofs": len(checked_laws),
            "periods": shapes}


def histories(shape):
    return set().union(*(set(rows["raw"]) | rows["active"] | rows["dormant"] | rows["base"] | rows["premises"]
                        for rows in shape.values()))


def kept_constructions(data, period, seen):
    frame = data[period]
    return (set(frame["raw"]) & frame["active"]) - frame["base"] - frame["premises"] - seen


def differences(left, right, prior):
    cases = {}
    lp, rp = left["periods"], right["periods"]
    for period in sorted(lp, key=int):
        cases[period] = {}
        for this, other, key in ((lp,rp,"left"),(rp,lp,"right")):
            before = {p: r for p, r in this.items() if int(p) < int(period)}
            cand = kept_constructions(this, period, prior | histories(before))
            other_known = histories({p:r for p,r in other.items() if int(p)<=int(period)})
            cases[period][key] = {k:this[period]["raw"][k] for k in sorted(cand-other_known)}
        cases[period]["active_diff"] = [len(lp[period]["active"]-rp[period]["active"]),
                                         len(rp[period]["active"]-lp[period]["active"])]
    return cases


def linked_ancestry(record, cut, linked):
    made, paths = {}, []
    cp = record["final_checkpoint"]
    for p in sorted(record["linked"], key=int):
        ids = [cp["id_key"][t] for t in record["calls"][p]["context"]["tools"]]
        snapshot = linked["periods"][p]
        for k, r in snapshot["raw"].items():
            if k in snapshot["active"]:
                for pair in r["parent_laws"]:
                    parent = finite_key(pair, ids)
                    if parent in made:
                        paths.append({"period": int(p), "child": r, "parent": pair,
                                      "prior": made[parent], "present_in_cut": k in cut["periods"][p]["active"]})
        difference = snapshot["active"] - cut["periods"][p]["active"]
        for row in record["linked"][p]["passes"]:
            for e in row["audit"]["decision_log"]:
                if e["action"].startswith("MODIFY_"):
                    key = finite_key((e["new_lhs"], e["new_rhs"]), ids)
                    if key in difference:
                        made.setdefault(key, {"period": int(p), "event": e})
    return paths


def assess_seed(raw, plan, seed):
    path = raw / str(seed)
    prefix = load(path / "prefix.json.gz")
    checked = {"prefix": scopes(prefix, plan, seed, "prefix")}
    records, administration = {}, {}
    for arm in ARMS:
        records[arm] = record = load(path / f"{arm}.json.gz")
        checked[arm] = scopes(record, plan, seed, arm, prefix)
        administration[arm] = {"sizes": record["sizes"], "total": record["total"], "step_times": record["step_times"],
                               "closure": {p: {"stop": a["stop"], "spent": a["spent"], "passes": len(a["passes"]),
                                               "timing": [v["timing"] for v in a["passes"]],
                                               "effective_passes": [i+1 for i,v in enumerate(a["passes"])
                                                   if groups(v["input"]) != groups(v["output"])
                                                   and any(e["action"].startswith(("DELETE_","DORMANT_DELETE_","MODIFY_"))
                                                           for e in v["audit"]["decision_log"])]}
                                           for p, a in record["linked"].items()}}
    bnext = str(plan["boundary"]+4)
    first = [records[a]["scopes"][bnext]["cache_order_sha256"] for a in ARMS]
    require(len(set(first)) == 1, "pre-refresh exploration differs before intervention enters construction")
    prior = histories(checked["prefix"]["periods"])
    diffs = {f"{a}:{b}": differences(checked[a],checked[b],prior)
             for a,b in (("native","full"),("full","cut"),("cut","linked"))}
    bounded = {}
    for source, other, side in (("full","cut","left"),("cut","full","right")):
        ds = diffs["full:cut"][bnext][side]
        cycle = records[other]["audit"][bnext]["cycle"]
        require(records[source]["audit"][bnext]["cycle"]["tool_eids"] == cycle["tool_eids"],
                "first contrast tool environments differ")
        teids = cycle["tool_eids"]
        cp = records[other]["final_checkpoint"]
        db = H.ledger_for(H.make_dag(cp, teids), teids)
        proof_tasks = {k:{"event":{"orig_lhs":law["lhs"],"orig_rhs":law["rhs"]}} for k,law in ds.items()}
        final_proofs(proof_tasks.values(), cycle, db)
        bounded[source] = proof_tasks
    parents = linked_ancestry(records["linked"],checked["cut"],checked["linked"])
    summaries = {a: {k:v for k,v in r.items() if k!="periods"} for a,r in checked.items()}
    return {"seed": seed, "contrasts": diffs, "linked_parent_use": parents,
            "proofs_and_scope": summaries, "administration": administration, "paired_p16_proofs": bounded}


def verdicts(outputs, plan):
    first = str(plan["boundary"]+4)
    evidence = sorted(r["seed"] for r in outputs if any(r["contrasts"]["full:cut"][first][arm]
                                                       for arm in ("left","right")))
    linked = sorted(r["seed"] for r in outputs if any(p["stop"] == "STABLE" and p["effective_passes"]
                     for p in r["administration"]["linked"]["closure"].values()))
    minimum = plan["minimum_lineages"]
    return {k: {"seeds": seeds, "verdict": "SUPPORTED" if len(seeds)>=minimum else "NOT_SUPPORTED"}
            for k,seeds in (("H1_observation_effect",evidence),("H2_collective_revision",linked))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("pilot","confirmatory"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    plan = plan_for(a.cohort)
    rows = []
    cpu, wall = process_time(), perf_counter()
    for seed in plan["seeds"]:
        row = assess_seed(a.raw, plan, seed)
        rows.append(row)
        print(seed, {k:{p:[len(r["left"]),len(r["right"]),r["active_diff"]] for p,r in v.items()}
                     for k,v in row["contrasts"].items()}, len(row["linked_parent_use"]), flush=True)
    payload = {"cohort": a.cohort, "integrity": "PASSED", "lineages": rows,
               "registered": verdicts(rows,plan) if a.cohort=="confirmatory" else {},
               "timing": {"cpu_s": process_time()-cpu,"wall_s": perf_counter()-wall}}
    with a.output.open("xb") as file:
        file.write(blob(payload)+b"\n")


if __name__ == "__main__":
    main()
