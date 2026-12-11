"""Independent relationship, scope, and proof replay for the FKC-050 cohort."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import process_time, perf_counter

from fkc045 import verify as V
from fkc046 import verify as H
from fkc046.run import blob
from fkc047.observe import digest
from fkc047.provenance import replay
from fkc047.run import load
from fkc047.verify import AC, finite_key, merge_proof_stats, identical_outputs
from fkc048.assess import verify_equation
from fkc049.verify import (audit_groups, differences, exposure_ok, groups, histories,
                           state_ok, validate_revision)

from .run import ARMS, plan_for


def need(ok, msg):
    H.require(ok,msg)


def key(law):
    return H.raw_key(law["lhs"],law["rhs"])


def witness_rows(law):
    if law.get("revision_parents"):
        return "revision",law["revision_parents"]
    return "construction",law.get("parent_laws",[])


def collection(pools):
    pairs = {}
    for i, group in enumerate(pools):
        for law in group:
            pairs.setdefault(key(law),(i,law))
    return pairs


def substitution(a,b):
    first, second = (tuple(map(V.T,p)) for p in (a,b))
    for rev, candidate in enumerate((second,second[::-1])):
        values = {}
        if V.match(first[0],candidate[0],values) and V.match(first[1],candidate[1],values):
            return [rev,[[k,V.J(v)] for k,v in sorted(values.items())]]
    return None


def independent_links(pools):
    result = {}
    for k, (_,law) in collection(pools).items():
        kind, parents = witness_rows(law)
        current = [law["lhs"],law["rhs"]]
        links = []
        for parent in parents:
            other = H.raw_key(*parent)
            if other == k:
                continue
            links.append([kind,other,k,None])
            a,b = substitution(parent,current),substitution(current,parent)
            if a is not None and b is None:
                links.append(["specialization",other,k,a])
            if b is not None and a is None:
                links.append(["specialization",k,other,b])
        if links:
            result[k] = sorted(links,key=blob)
    return result


def trigger(before,after):
    def rows(pools):
        return {k:[i,witness_rows(law)] for k,(i,law) in collection(pools).items()}
    a,b = rows(before),rows(after)
    return {k for k in set(a)|set(b) if a.get(k)!=b.get(k)}


def closure(before,after,changes,live):
    adj = defaultdict(set)
    for rows in (*before.values(),*after.values()):
        for _, a,b,_ in rows:
            adj[a].add(b)
            adj[b].add(a)
    seen = set(changes)
    stack = list(changes)
    while stack:
        endpoints = adj[stack.pop()] - seen
        seen |= endpoints
        stack.extend(endpoints)
    return (seen-changes)&set(live)


def fingerprint(pools,kw):
    scope = {k:v for k,v in kw.items()
             if k not in ("examined_keys","phase2_max_cands","dormant_sr","dormant_bal")}
    return digest([pools,scope])


def protocol_context(kwargs,cycle,scope,first):
    need(kwargs["experience"]==cycle["experience"] and kwargs["tool_eids"]==cycle["tool_eids"]
         and kwargs["hit_counts"]==scope["law_hits"] and kwargs["observed_terms"]==scope["observed_terms"]
         and sorted("==".join(x) for x in kwargs["base_keys"])==cycle["base_keys"]
         and kwargs["examined_keys"]==first["examined_keys_in"]
         and kwargs["max_rw_steps"]==AC["rw_steps"] and kwargs["phase2_max_cands"]==AC["max_cands"]
         and kwargs["phase2_max_nodes"]==AC["max_nodes"] and kwargs["phase2_max_term_size"]==AC["max_term_size"]
         and kwargs["short_entail_steps"]==AC["short_steps"] and kwargs["phase2_order"]=="largest_first"
         and kwargs["enable_phase2"] and not kwargs["phase2_enable_cm"] and not kwargs["phase2_exclude_base"],
         "supplemental decision context changed")


def candidate_scope(arm,prev,state):
    changes = trigger(prev,state) if arm!="whole" else set()
    linkset = [independent_links(prev),independent_links(state)] if changes else []
    live = collection(state)
    active = {k for k,(idx,_) in live.items() if idx<2}
    found = closure(*linkset,changes,live) if changes else set()
    priority = found&active
    skip = active-priority if priority and priority!=active else set()
    return changes,linkset,found,skip


def completed(data, arm, first, cycle, scope, db, budget, before_prior):
    kw = data["context"]
    protocol_context(kw,cycle,scope,first)
    need(data["first"]==first and groups(data["first_input"])==audit_groups(first,True)
         and groups(data["first_output"])==audit_groups(first,False)
         and data["proactive_prior"]==before_prior,"unbound first pass or preceding relationship context")
    prev,state = data["first_input"],data["first_output"]
    used, prior_hit, assessed = 0, [], []
    pass_stats, seen = [], set()
    for p in data["passes"]:
        changed, links, focus, skip = candidate_scope(arm,prev,state)
        mode = "FOCUSED" if skip else "FULL"
        count = max(1,sum(map(len,state)))
        sig = fingerprint(state,kw)
        stamp = (sig,tuple(sorted(skip)))
        need(stamp not in seen and p["input"]==state and p["in"]==sig
             and p["relation_input"]==links and p["focus"]==sorted(focus) and p["scope"]==sorted(skip)
             and p["fired"]==sorted(changed) and p["mode"]==mode and p["slots"]==count
             and used+count<=budget,"incorrect relationship scope, chronology, or budget")
        seen.add(stamp)
        used += count
        a = p["audit"]
        need(audit_groups(a,True)==groups(state) and audit_groups(a,False)==groups(p["output"])
             and a["examined_keys_in"]==sorted(skip),"decision scope not connected to the actual pass")
        validate_revision(a,cycle,scope,db,count)
        resolved = defaultdict(list)
        for e in a["decision_log"]:
            k = H.raw_key(e["orig_lhs"],e["orig_rhs"])
            label = e["action"]
            if e.get("entailment_status","").startswith("UNESTABLISHED") or label == "MAINTAIN_NOT_PROVED_ENTAILED_2VAL":
                label = "UNRESOLVED_BOUNDED"
            resolved[k].append(label)
        assessed_p = {H.raw_key(e["orig_lhs"],e["orig_rhs"]) for e in a["decision_log"]
                      if e["phase"]=="phase2_entailment"} & focus
        assessed.extend(sorted(assessed_p))
        if mode=="FOCUSED" and arm=="proactive":
            match = [edge for rows in before_prior.values() for edge in rows
                     if ((edge[1] in changed and edge[2] in assessed_p)
                         or (edge[2] in changed and edge[1] in assessed_p))
                     and any(edge in group for graph in links for group in graph.values())]
            prior_hit.extend(match)
        prev,state = state,p["output"]
        end = fingerprint(state,kw)
        need(end==p["out"], "output digest mismatch")
        pass_stats.append({"mode":mode,"phase2":a["summary_counts"]["phase2_examined"],
                           "slots":count,"changes":int(groups(prev)!=groups(state)),
                           "actions":dict(Counter(x for ll in resolved.values() for x in ll)),
                           "priority_actions":dict(Counter(x for k in assessed_p for x in resolved[k]))})
        if mode=="FULL" and sig==end and a["summary_counts"]["phase2_deferred_budget"]==0:
            break
    else:
        _,_,_,skip = candidate_scope(arm,prev,state)
        sig = fingerprint(state,kw)
        if (sig,tuple(sorted(skip))) in seen:
            stop = "DEFERRED_REPEAT"
        else:
            need(used+max(1,sum(map(len,state)))>budget,"stopped without budget or repetition")
            stop = "DEFERRED_BUDGET"
    stable = bool(data["passes"] and mode=="FULL" and sig==end and
                  a["summary_counts"]["phase2_deferred_budget"]==0)
    if stable:
        stop = "STABLE_BOUNDED_PASS"
        need(len(pass_stats)==len(data["passes"]),"passes continued after full stability")
        claims = {H.raw_key(e["orig_lhs"],e["orig_rhs"]) for e in a["decision_log"]
                  if e["action"] in {"MAINTAIN_ENTAILED_SHORTCUT","MAINTAIN_EXECUTABLE_EXPERIENCE"}}
        examined = sorted(claims & set(a["examined_keys_out"]))
    else:
        examined = []
    proposed = independent_links(state) if arm=="proactive" else {}
    stored = {k:(("revision_parents" if law.get("revision_parents") else "parent_laws", witness_rows(law)[1]),proposed[k])
              for k,(_,law) in collection(state).items() if k in proposed}
    need(data["stop"]==stop and data["visit_used"]==used and data["examined_out"]==examined
         and data["end_relations"]==proposed and data["operational_relation_bytes"]==(len(blob(stored)) if arm=="proactive" else 0),
         "unsupported completion, retained decision, or relationship store")
    return state,{"stop":stop,"used":used,"assessed_related":sorted(set(assessed)),
                  "preexisting_directly_used":prior_hit,"passes":pass_stats,
                  "end_relationships":dict(Counter(e[0] for l in proposed.values() for e in l)),
                  "relationship_bytes":data["operational_relation_bytes"]}


def replay_arm(record,seed,arm,plan,prefix=None):
    b,end = plan["boundary"],plan["periods"]
    state_ok(record,plan,seed,arm,b+4 if prefix else 4,end if prefix else b)
    if prefix:
        need(record["begin"]==prefix["state_digest"] and record["setup"]["pre"]==digest(prefix["final_checkpoint"])
             and not record["setup"]["delta"],"start intervention changed Core state")
    observation = exposure_ok(record,prefix,None)
    initial_theory = prefix["final_checkpoint"]["online_theory"] if prefix else None
    processed = set(initial_theory["processed_keys"]) if prefix else set()
    groups_names = ("active_red","active_bal","dormant_red","dormant_bal")
    start_pools = tuple(initial_theory[k] for k in groups_names) if prefix else ([],[],[],[])
    dormant = groups(start_pools)[2:]
    examined = set(initial_theory["examined_keys"]) if prefix else set()
    prior_rel = independent_links(start_pools) if arm=="proactive" else {}
    proof, premises, items, statuses = Counter(),set(),{},{}
    cp = record["final_checkpoint"]
    adaptive = arm in ("whole","demand","proactive")
    need(set(record["linked"])==(set(record["calls"]) if adaptive else set()),"unexpected supplemental schedule")
    for period, call in sorted(record["calls"].items(),key=lambda item:int(item[0])):
        cycle,rev = (record["audit"][period][k] for k in ("cycle","revision"))
        teids = cycle["tool_eids"]
        db = H.ledger_for(H.make_dag(cp,teids),teids)
        ground = [p for p in cycle["experience"] if isinstance(p[0],list) and all(type(v) is int for v in [*p[0],p[1]])]
        k = call["context"]["kwargs"]
        need(call["context"]["tools"]==teids and k["ground_eqs"]==ground
             and k["admission_gate_cfg"]["experience"]==cycle["experience"]
             and sorted("==".join(x) for x in k["admission_gate_cfg"]["base_keys"])==cycle["base_keys"]
             and sorted(H.raw_key(*r) for r in call["context"]["red"]+call["context"]["bal"])==cycle["expansion_input_keys"]
             and {"==".join(e) for e in k["delta_processed_keys"]}==processed
             and set(rev["examined_keys_in"])==examined
             and audit_groups(rev,True)[2:]==dormant,"construction or revision used unrelated context")
        merge_proof_stats(proof,replay(call,f"{seed}/{arm}/{period}/return",db))
        need(sorted(audit_groups(rev,True)[0]+audit_groups(rev,True)[1])==cycle["revision_input_keys"]
             and sorted(key(x) for x in cycle["expansion"]["new_min"])==sorted(call["minimal"]),
             "minimized construction and revision differ")
        for lhs,rhs in call["context"]["red"] + call["context"]["bal"] + rev["input_dorm_sr"] + rev["input_dorm_bal"]:
            k = H.raw_key(lhs,rhs)
            if k not in premises:
                verify_equation((lhs,rhs),db)
                premises.add(k)
        scope = record["scopes"][period]
        validate_revision(rev,cycle,scope,db,AC["max_cands"])
        out = audit_groups(rev,False)
        if adaptive:
            a = record["linked"][period]
            pools,statuses[period] = completed(a,arm,rev,cycle,scope,db,plan["visit_budget"],prior_rel)
            out = groups(pools)
            prior_rel = a["end_relations"]
            kept_examined = a["examined_out"]
        else:
            kept_examined = rev["examined_keys_out"]
        need(sorted(out[0]+out[1])==cycle["active_out_keys"] and sorted(out[2]+out[3])==cycle["dormant_out_keys"]
             and set(kept_examined)-set(cycle["touched_reset_keys"])==set(cycle["examined_keys_out"]),
             "Core did not adopt replayed final output")
        dormant = out[2:]
        examined = set(cycle["examined_keys_out"])
        processed = set(cycle["processed_keys_out"])
        tool_keys = [cp["id_key"][e] for e in teids]
        inv = lambda rr: {finite_key([V.J(t) for t in V.parse_key(q)],tool_keys) for q in rr}
        items[period] = {"active":inv(cycle["active_out_keys"]),"dormant":inv(cycle["dormant_out_keys"]),
                         "premises":inv(cycle["expansion_input_keys"]),"base":inv(cycle["base_keys"]),
                         "raw":{finite_key([v["lhs"],v["rhs"]],tool_keys):v for v in call["raw"].values()}}
    final = cp["online_theory"]
    need(out==groups([final[group] for group in groups_names]) and examined==set(final["examined_keys"])
         and processed==set(final["processed_keys"]),"terminal checkpoint lost verified content")
    if arm=="proactive":
        need(prior_rel==independent_links([final[g] for g in groups_names]),"terminal relation graph detached from Core")
    return {"proofs":proof,"premise_proofs":len(premises),"observations":observation,"review":statuses,"periods":items}


def assess_seed(raw,seed,plan):
    p = raw/str(seed)
    base = load(p/"prefix.json.gz")
    prior = replay_arm(base,seed,"prefix",plan)
    results, raw_records = {},{}
    for arm in ARMS:
        record = load(p/(arm+".json.gz"))
        raw_records[arm] = record
        results[arm] = replay_arm(record,seed,arm,plan,base)
    first = str(plan["boundary"]+4)
    a = [raw_records[arm]["scopes"][first]["cache_order_sha256"] for arm in ARMS]
    need(len(set(a))==1,"matched P16 evidence differed")
    # All comparisons are about verified mathematical state, excluding performance telemetry.
    pp,dd = raw_records["proactive"],raw_records["demand"]
    schedule = lambda r: {p:[(q["mode"],q["scope"],q["fired"],q["focus"],q["audit"]["decision_log"]) for q in row["passes"]]
                          for p,row in r["linked"].items()}
    parity = (pp["state_digest"]==dd["state_digest"] and
              results["proactive"]["periods"]==results["demand"]["periods"] and
              schedule(pp)==schedule(dd) and
              all(identical_outputs(pp["calls"][p],dd["calls"][p]) for p in pp["calls"]))
    contrasts = {f"{a}:{b}":differences(results[a],results[b],histories(prior["periods"]))
                 for a,b in (("native","whole"),("whole","demand"),("demand","proactive"))}
    stats = {k:{q:v for q,v in r.items() if q!="periods"} for k,r in results.items()}
    return {"seed":seed,"demand_proactive_parity":parity,"contrasts":contrasts,"arms":stats,
            "prefix_proofs":prior["proofs"]}


def verdicts(seeds,plan):
    use = sorted(r["seed"] for r in seeds if any(v["preexisting_directly_used"] and int(period) > plan["boundary"]+4
                                                    for period,v in r["arms"]["proactive"]["review"].items()))
    parity = sorted(r["seed"] for r in seeds if r["demand_proactive_parity"])
    return {"H1_preexisting_relation_use":{"seeds":use,"verdict":
                "SUPPORTED" if len(use)>=plan["minimum_lineages"] else "NOT_SUPPORTED"},
            "H2_matched_reconstruction":{"seeds":parity,"verdict":
                "SUPPORTED" if parity==plan["seeds"] else "NOT_SUPPORTED"}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",choices=("pilot","confirmatory"))
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    plan = plan_for(a.cohort)
    results = []
    c,w = process_time(),perf_counter()
    for seed in plan["seeds"]:
        row = assess_seed(a.raw,seed,plan)
        results.append(row)
        print(seed,row["demand_proactive_parity"],[len(v["preexisting_directly_used"]) for v in
                                             row["arms"]["proactive"]["review"].values()],flush=True)
    report = {"integrity":"PASSED","cohort":a.cohort,"lineages":results,
              "registered":verdicts(results,plan) if a.cohort=="confirmatory" else {},
              "timing":{"cpu_s":process_time()-c,"wall_s":perf_counter()-w}}
    with a.out.open("xb") as f:
        f.write(blob(report)+b"\n")


if __name__=="__main__":
    main()
