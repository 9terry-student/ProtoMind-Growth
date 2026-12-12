"""Exploratory P240 example, selected after seeing which pilot class was retained.

A new critical-pair equation can require a previously carried law even when other
interesting formulae in this same review have short prior explanations.
"""
from collections import Counter
from functools import lru_cache
import json,sys
from pathlib import Path
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need,kpair,raw,equation
from fkc056.counterfactual import show,shadow,check_full
from fkc058.run import write
from fkc063.ancestry import reviews
from fkc073.ancestry_input import before
from fkc074.bank import historical_plan
from fkc074.source import member,previous
from legacy_instance_pilot import NativeQuotient,Bound

def exact_signature(k,env):
    def part(t,names):
        if not V.tvars(t):return ("C",L.norm(L.lower(t,env)))
        if V.is_var(t):return ("V",names.setdefault(t[1],len(names)))
        return ("A",part(t[0],names),part(t[1],names))
    def orient(a,b):
        scope={}
        return part(a,scope),part(b,scope)
    a,b=V.parse_key(k)
    return min(orient(a,b),orient(b,a))

def inspect(d):
    s=54001;t=240;key=str(t)
    census=json.loads((d/f"old-pilot-census-{s}.json").read_bytes())
    active,=(x for x in census["classes"] if x["active_keys"]);child,=active["active_keys"]
    q,=(x for x in census["direct_screens"] if x["child"]==child)
    need(q["ordinal"]==12 and q["prior_instance_screen"]=="NO_MATCH_IN_SCOPE","wrong postselection")
    prior=json.loads((d/f"old-pilot-shadow-{s}.json").read_bytes())["runs"]["baseline"]
    old,f,r,_=previous(historical_plan("pilot"),s)
    seen={}
    for u,rel,_,_ in reviews(before(old,s)):
        for x in rel["events"]:seen.setdefault(x["child"],[u,x["lane"],x["source"]])
    with ZipFile(f) as z:
        for u in old["blocks"]:
            tr=member(z,r,f"{s}/shared-P{u}.trace.json.gz")[0]
            for x in tr["relations"][str(u)]["events"]:
                if u<t or x["lane"]=="extract":seen.setdefault(x["child"],[u,x["lane"],x["source"]])
            if u>=t:break
        cp=member(z,r,f"{s}/shared-P{t}.checkpoint.json.gz")[0]["final_checkpoint"]
    original=tr["calls"][key];obs=tr["constructor_inputs_exact"][key];show(obs,original)
    need(digest(original["raw"])==prior["raw_digest"],"earlier exact baseline failed")
    ev=original["events"][q["ordinal"]-1]
    participants=list(map(kpair,ev["evidence"]["parent_laws"]))
    carried=set(tr["audit"][key]["cycle"]["carried_in_keys"]);processed={"==".join(x) for x in obs["kw"]["delta_processed_keys"]}
    need(ev["key"]==child and ev["source"]=="crit_pair" and len(set(participants))==2 and
         sum(k in carried for k in participants)==1,"wrong example")
    groups={raw(x):g for g in ("red","bal") for x in obs[g]}
    need(set(groups)<=seen.keys() and all(x in groups for x in participants),"unexpected input")
    env=L.tool_terms(cp,obs["tools"])
    need(all(L.opens(equation(k),env) for k in [child,*participants]),"invalid equality")
    event,=(z for z in tr["relations"][key]["events"] if z["lane"]=="extract" and z["child"]==participants[0])
    earlier=[z["key"] for z in original["events"][:ev["ordinal"]-1]]
    cap=tr["law_provenance"]["ground_support"][key]["cache_prefix_at_constructor_entry"]
    Q=NativeQuotient(obs["tools"],cp["app_cache"][:cap]);Q.cost=0;Q.cap=3000000;target=Q.form(child)
    need([V.J(g) for g in target]==q["image"] and all(V.is_app(u) and V.tvars(u) for u in target)
         and all(target[0][i]!=target[1][i] for i in (0,1)),"a proper common one-hole context might survive")
    earlier_matches=[k for k in earlier if Q.match(Q.form(k),target) is not None]
    target_sig=exact_signature(child,env)
    same_prior=[k for k in sorted(set(seen)|set(earlier)) if exact_signature(k,env)==target_sig]
    def features(k):
        u,v=V.parse_key(k)
        return V.size(u),V.size(v),len(V.tvars(u)|V.tvars(v))
    def match(g):
        options=[]
        for h in groups:
            if h in participants or groups[g]!=groups[h] or (h in carried)!=(g in carried) or (h in processed)!=(g in processed):continue
            diff=tuple(abs(a-b) for a,b in zip(features(g),features(h)))
            options.append((sum(diff),diff,abs(seen[h][0]-seen[g][0]),h))
        d,diffs,b,h=min(options)
        return {"law":h,"shape_difference":diffs,"birth_separation":b,"source":seen[h]}
    table=[];cache={}
    for g in participants:
        alt=match(g);probes=[]
        for typ,k in [("omit_premise",g),("nonparticipant_control",alt["law"])]:
            if k not in cache:
                response,meta,cpu=shadow(cp,obs,k,f"{s}/{t}/illustration/{len(cache)+1}")
                hits=[h for h in sorted(response["raw"]) if exact_signature(h,env)==target_sig]
                cache[k]={"omitted":k,"raw_count":len(response["raw"]),"exact_or_closed_equivalents":hits,
                          "omission_reconstructed":k in response["raw"],"verified":meta,
                          "full_output_sha256":digest(response["raw"]),"cpu":cpu}
            probes.append({"condition":typ,**cache[k]})
        table.append({"participant":g,"origin":seen[g],"carried":g in carried,"input_group":groups[g],
                      "processed":g in processed,"profile":features(g),"comparison":alt,"responses":probes})
    return {"scope":"RETROSPECTIVE_P240_POSTSELECTED_ILLUSTRATION_ONLY","seed":s,"review":t,"child":child,
            "actual_event":ev,"new_input_extraction":event,"pre_constructor_distinct_successful_proof_keys":len(seen),
            "tested_earlier_return_positions":len(earlier),"earlier_output_matches":earlier_matches,
            "same_normalized_closed_islands_in_history_or_earlier_returns":same_prior,"earlier_inverse_states":Q.cost,
            "no_common_immediate_sibling_under_prior_operational_islands":True,
            "already_checked_baseline_raw_sha256":prior["raw_digest"],"observed_open_normal_form":L.norm(L.lower(V.parse_key(child)[0],env)),
            "tool_interpretations":{i:[obs["tools"][i],env[i]] for i in (0,5,10,15,21)},"interventions":table}

if __name__=="__main__":
    d=Path(sys.argv[1]);out=d/"old-pilot-example-54001.json"
    if out.exists():raise ValueError("preserve original diagnostic")
    x=inspect(d);write(out,x)
    print(x["earlier_output_matches"],x["same_normalized_closed_islands_in_history_or_earlier_returns"])
    for t in x["interventions"]:print(t["participant"],t["origin"],t["comparison"],[r["exact_or_closed_equivalents"] for r in t["responses"]])
