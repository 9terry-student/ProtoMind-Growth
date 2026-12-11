"""Independent proof of new scope implications without feeding the native learner."""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
from time import process_time,perf_counter

from fkc045 import verify as V
from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import kpair,need
from fkc055.source import extend
from fkc055.verify import check,source_roles
from fkc056.counterfactual import show
from fkc057.transfer import history,meaning,tools
from fkc059.verify import VAR,check_ground,fill,lives,native_dialect,norm,replace,test
from fkc060.verify import context_reference
from .construct import construct
from .run import plan_for
from .source import histories,learned,operational


def shape(a):
    return V.size(V.T(a))


def opportunity_audit(origin,core,ids,prev,single,seen,r,p):
    ks=tools(core,ids);vals=L.tool_terms(core,ids);past=set(seen)
    actions={};provenance=defaultdict(set)
    for x in single:
        for a in x["cases"]:
            past.add(meaning(a["result"],ks))
            if a["already_observed_exact_result"]:continue
            h=a["domain_normal_form_sha256"];q=a["domain_action"];t=norm(q,vals)
            need(t is not None and lives(t) and digest(native_dialect(t))==h,"inequivalent earlier domain action")
            provenance[h].add(x["key"])
            if h not in actions or (len(blob(q)),blob(q))<(len(blob(actions[h])),blob(actions[h])):actions[h]=q
    old={};old_guard={}
    for g in prev:
        h=g["scope_sha256"];selected={}
        for e in sorted(g["outputs"],key=lambda x:(len(x["result"]),x["result"],kpair(x["unguarded_equation"]))):
            past.add(meaning(e["result"],ks))
            if e["already_observed_exact_result"]:continue
            t=e["unguarded_equation"]
            selected.setdefault(kpair(t),e)
        if selected:
            need(h in actions and norm(actions[h],vals)==norm(g["canonical_guard"],vals),"old guarded theorem scope differs")
            old[h]=list(selected.values())[:p["source_law_limit"]];old_guard[h]=g["canonical_guard"]
    contexts=context_reference(origin,core,ids,p)
    need(r["prior_scope_count"]==len(actions) and r["prior_source_scope_count"]==len(old)
         and r["bridge_contexts"]==contexts and r["target_direct_evaluations_by_constructor"]==0,
         "unexpected independent evidence scopes")
    bridge=[];bcounts=Counter()
    for t in contexts:
        n=norm([t["tool"],VAR],vals)
        if n is None:bcounts["unresolved_bridge_actions"]+=1
        elif not lives(n):bcounts["constant_bridge_actions"]+=1
        elif n==("F",0):bcounts["identity_bridge_actions"]+=1
        else:bridge.append(t)
    need(bridge==r["eligible_bridge_contexts"] and all(r[name]==bcounts[name] for name in
             ("unresolved_bridge_actions","constant_bridge_actions","identity_bridge_actions")),
         "nonfresh or constant factor bridge")
    opportunities={}
    c=Counter()
    for s in old:
        confirmed=defaultdict(list);amb=[]
        for e in bridge:
            f=replace(actions[s],[e["tool"],VAR]);nf=norm(f,vals)
            c["factor_hypotheses_tested"]+=1
            if nf is None:
                amb.append(e["tool"]);continue
            d=digest(native_dialect(nf))
            if d!=s and d in actions:
                need(norm(actions[d],vals)==nf,"invalid target action hash collision")
                confirmed[d].append(e);c["found_distinct_factors_with_role_multiplicity"]+=1
        opportunities[s]=(confirmed,amb)
        c["distinct_source_target_factors"]+=len(confirmed)
    requested=[(h,e["result"]) for h,rows in sorted(old.items()) for e in rows]
    need(requested==[(x["source_scope"],x["old_proof"]) for x in r["prospective_law_attempts"]],
         "old proof population is incomplete")
    y=set();gcount=set();found=Counter();comparators=[]
    for a in r["prospective_law_attempts"]:
        s=a["source_scope"];law=a["source_law"];proof_id=a["old_proof"];q=actions[s]
        v,=(e for e in old[s] if e["result"]==proof_id)
        st,_=test(fill(law,old_guard[s]),vals)
        need(st=="PROVED" and v["target_equation"]==fill(law,old_guard[s])
             and a["prior_proof_guard"]==old_guard[s] and v["unguarded_equation"]==law
             and a["source_roles"]==v["source_roles"] and a["source_action"]==q
             and a["old_global_counterexample"]==v["global_counterexample"],"lost earlier scoped proof")
        check_ground(law,a["old_global_counterexample"],vals)
        can,amb=opportunities[s]
        expected=[]
        for g in sorted(can):
            eq=fill(law,actions[g])
            if meaning(kpair(eq),ks) in past:c["known_target_law_excluded"]+=1
            else:expected.append(g)
        need(a["all_factored_scope_keys"]==sorted(can) and a["unresolved_factor_bridges"]==amb
             and expected==[e["target_scope"] for e in a["transfers"]],"a factor or novel consequence was omitted")
        for x in a["transfers"]:
            g=x["target_scope"];bridge_role, *other=can[g];target=actions[g]
            rep=replace(q,[bridge_role["tool"],VAR]);eq=fill(law,target)
            want_key=kpair(eq)
            need(x["factor_bridge"]==bridge_role and x["other_verified_bridges"]==[k["tool"] for k in other]
                 and x["target_action"]==target and x["factor_equation"]==[target,rep]
                 and x["target_equation"]==eq and x["target_key"]==want_key
                 and x["old_substituted_equation"]==fill(law,rep)
                 and g!=s and x["rule"]=="UNIFORM_SUBSTITUTION_THEN_GUARD_FACTOR",
                 "proof transfer is not exact substitution through the verified factor")
            need(test([target,rep],vals)[0]=="PROVED" and test(eq,vals)[0]=="PROVED",
                 "independent verification of predicted guarded law failed")
            c["transfers_proposed"]+=1;gcount.add((s,g));y.add(meaning(want_key,ks))
        control=None
        if not amb and not bcounts["unresolved_bridge_actions"] and bridge:
            others=sorted(actions,key=lambda g:(abs(shape(actions[g])-shape(q)),
                            abs(len(provenance[g])-len(provenance[s])),g))
            for g in others:
                if g==s or g in can:continue
                t=fill(law,actions[g]);kid=kpair(t)
                if meaning(kid,ks) not in past:
                    control={"scope":g,"target_action":actions[g],"target_equation":t,"target_key":kid}
                    break
        need(a["nonfactoring_comparator"]==control,"comparison selected on proof outcome or changed shape")
        if control:
            c["matched_comparators_proposed"]+=1
            verdict,_=test(control["target_equation"],vals)
            found[verdict]+=1
            witness=None
            if verdict=="REFUTED":
                for i in range(len(vals)):
                    w,(u,v)=test(fill(control["target_equation"],i),vals)
                    if w=="REFUTED":
                        witness={"tool":i,"normal_form_hashes":[digest(native_dialect(z)) for z in (u,v)]}
                        break
            comparators.append({"source_scope":s,"old_proof":proof_id,**control,"independent_verdict":verdict,
                                "closed_counterexample_if_any":witness})
    need(c==Counter(r["scope"]),"factor and comparator ledger differs")
    return {"verdict":{"exact_transferred_occurrences":c["transfers_proposed"],"exact_novel_transferred_forms":len(y),
             "distinct_source_target_links_used":len(gcount),"matched_comparators":c["matched_comparators_proposed"],
             "matched_proved":found["PROVED"],"matched_refuted":found["REFUTED"],"matched_unresolved":found["UNRESOLVED"]},
            "verified_matched_comparators":comparators}


def assess(root,p,s):
    prev,h=operational(p,s);period=p["periods"];lab=str(period)
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(p),"fkc060_checkpoint_sha256":h}
    cp,trace,_,active,_=check(root/str(s),ident,p,"shared",period,extend(prev,p),source_roles(prev))
    before=prev["final_checkpoint"];core=cp["final_checkpoint"]
    obs=trace["constructor_inputs_exact"][lab];call=trace["calls"][lab];show(obs,call)
    ids=obs["tools"];prior=before["online_theory"]["teids"]
    need(ids[:len(prior)]==prior and tools(core,prior)==tools(before,prior),"old tool meanings changed")
    ky=tools(core,ids);cy=trace["audit"][lab]["cycle"]
    native=history([*histories(p,s),trace],ky)|{meaning(k,ky) for k in
                 [*call["raw"],*cy["active_out_keys"],*cy["dormant_out_keys"],*cy["expansion_input_keys"]]}
    guards,scopes,m=learned(p,s)
    a=construct(before,core,ids,guards,scopes,native,p)
    b=opportunity_audit(before,core,ids,guards,scopes,native,a,p)
    return {"seed":s,"verified_end":period,"end_state_digest":cp["state_digest"],"initial_checkpoint_sha256":h,
            "prior_banks_sha256":m,"detached":a,"checked":b["verdict"],
            "verified_matched_comparators":b["verified_matched_comparators"],"actual_learning":active[lab]["counts"],
            "acquisition":trace["acquisition"],"maxrss_process_kib":trace["maxrss_process_kib"]}


def summary(p,rows):
    full={x["seed"] for x in rows}==set(p["seeds"])
    pos=[x["seed"] for x in rows if x["checked"]["exact_novel_transferred_forms"]]
    c=Counter()
    for x in rows:c.update(x["checked"])
    return {"status":"PASSED","cohort":p["cohort"],"complete":full,"positive_lineages":pos,"verified":c,"lineages":rows,
            "H1_status":"PILOT_ONLY" if p["cohort"]=="pilot" else "PARTIAL" if not full else
                 "SUPPORTED" if len(pos)>=p["positive_seed_min"] else "NOT_SUPPORTED"}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort")
    a.add_argument("source",type=Path);a.add_argument("output",type=Path);a.add_argument("seeds",nargs="*",type=int);n=a.parse_args()
    p=plan_for(n.cohort);c,w=process_time(),perf_counter()
    need(set(n.seeds)<=set(p["seeds"]) and len(set(n.seeds))==len(n.seeds),"unregistered seed cohort")
    rows=[]
    for s in n.seeds or p["seeds"]:
        rows.append(assess(n.source,p,s));print("independently verified",s,flush=True)
    z=summary(p,rows);z.update(verifier_cpu_s=process_time()-c,verifier_wall_s=perf_counter()-w)
    with n.output.open("xb") as out:out.write(blob(z)+b"\n")
    print({k:v for k,v in z.items() if k!="lineages"},flush=True)
