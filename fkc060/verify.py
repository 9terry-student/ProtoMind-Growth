"""Recheck actual new contexts and joint proofs through independent S/K normalization."""
import argparse,json
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
from time import process_time,perf_counter

from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need,kpair,equation
from fkc055.source import extend
from fkc055.verify import check,source_roles
from fkc056.counterfactual import show
from fkc057.transfer import history,meaning,tools
from fkc059.verify import norm,native_dialect,fill,test,check_ground
from .construct import construct
from .run import plan_for
from .source import histories,learned,operational


def context_reference(before,after,ids,p):
    n=len(before["app_cache"]);a=after["app_cache"]
    eligible=set(ids);ans=[];taken=set()
    for i in range(n,len(a)):
        row=a[i]
        if row[0] not in eligible or row[0] in taken or row[2] is None:
            continue
        ans.append({"tool":ids.index(row[0]),"app_cache_ordinal":i,"row":row})
        taken.add(row[0])
        if len(ans)==p["context_limit"]:break
    return ans


def fixedpoint(source,a,b,omitted=frozenset()):
    have={blob(a)}
    while True:
        prior=len(have)
        for k,e in source.items():
            if k in omitted:continue
            x,y=map(blob,e)
            if x in have or y in have:have.update((x,y))
        if len(have)==prior:return blob(b) in have


def expected_pairs(source):
    by=defaultdict(list)
    for k,(a,b) in source.items():
        by[blob(a)].append((b,k))
        by[blob(b)].append((a,k))
    done={}
    for m in sorted(by):
        for (a,x),(b,y) in combinations(sorted(by[m],key=lambda w:(blob(w[0]),w[1])),2):
            aa,bb=map(blob,(a,b))
            if aa==bb or x==y:continue
            key=tuple(sorted((aa,bb)))
            done.setdefault(key,(a,b,x,y))
    return done


def audit(before,after,ids,sources,seen,r,p):
    variants=defaultdict(dict);stored=set(seen)
    k=tools(after,ids);v=L.tool_terms(after,ids)
    for src in sources:
        for x in src["cases"]:
            stored.add(meaning(x["result"],k))
            if not x["already_observed_exact_result"]:
                variants[x["domain_normal_form_sha256"]].setdefault(src["key"],(src,x))
    context=context_reference(before,after,ids,p)
    need(r["fresh_contexts"]==context and r["complete_domains"]==len(variants)
         and r["scoped_inputs_sources"]==len(sources),"unexpected observation context or old proof library")
    expected={d:q for d,q in variants.items() if len(q)>1}
    need(set(expected)=={g["scope_sha256"] for g in r["group_results"]}
         and len(expected)==len(r["group_results"]),"lost a shared scope or collapsed a distinct one")
    outcomes=set();domains=set();uses=set();occ=0
    for g in r["group_results"]:
        domain=g["scope_sha256"];lib=expected[domain];q=g["canonical_guard"]
        canonical=min([z["domain_action"] for _,z in lib.values()],key=lambda a:(len(blob(a)),blob(a)))
        ln=norm(q,v)
        need(ln is not None and digest(native_dialect(ln))==domain and canonical==q
             and g["sources"]==sorted(lib),"unguarded or inauthentic scopes")
        native_edges={s:equation(s) for s in lib}
        for name,(_,previous) in lib.items():
            a=norm(previous["domain_action"],v)
            need(a==ln,"claimed common scope has a different beta/eta image")
            src=lib[name][0]
            eq=native_edges[name]
            need(test(eq,v)[0]=="REFUTED" and test(fill(eq,q),v)[0]=="PROVED"
                 and src["base_counterexample"] is not None,"old mathematical premise invalid at its source or common image")
            check_ground(eq,src["base_counterexample"],v)
        domain_trials=g["metrics"]
        pairs=expected_pairs(native_edges)
        eligible={}
        for key,(a,b,x,y) in pairs.items():
            if not fixedpoint(native_edges,a,b,{x}) and not fixedpoint(native_edges,a,b,{y}):
                if blob(a)>blob(b): a,b,x,y=b,a,y,x
                eligible[key]=(a,b,x,y)
        need(len(pairs)==domain_trials.get("two_edge_exact_join_candidates",0)
             and len(eligible)==domain_trials.get("joint_necessary_joins",0)
             and domain_trials.get("shortcut_or_alternative_graph_route",0)==len(pairs)-len(eligible),
             "mismatched constructive proof-combination graph")
        num=domain_trials.get
        need(num("new_context_trials",0)==len(eligible)*len(context)
             and num("new_context_trials",0)==sum(num(c,0) for c in
                 ("trivial_or_unresolved_context_lift","without_scope_proved","without_scope_refuted","without_scope_unresolved"))
             and num("without_scope_refuted",0)==num("unguarded_no_closed_witness",0)+len(g["outputs"]),
             "lost or changed trial accounting")
        new=0;seen_in_scope=set()
        for x in g["outputs"]:
            a,b=x["base_endpoints"];mid=x["shared_intermediate"];ends=tuple(sorted(map(blob,(a,b))))
            left,right=roles=x["source_roles"]
            need(ends in eligible and eligible[ends]==(a,b,left,right)
                 and {blob(a),blob(mid)}==set(map(blob,native_edges[left]))
                 and {blob(mid),blob(b)}==set(map(blob,native_edges[right]))
                 and fixedpoint(native_edges,a,b),
                 "reported proof is not a first valid two-premise transitivity path")
            need(x["withholding"]==[{"exact_source_removed":w,"disconnected":not fixedpoint(native_edges,a,b,{w})}
                 for w in roles] and all(w["disconnected"] for w in x["withholding"]),
                 "withdrawal does not bind the claimed explicit knowledge")
            spare=[s for s in lib if s not in roles];third=x["nonparticipant_withdrawal"]
            other=min(spare,key=lambda t:(abs(lib[t][0]["support"]-lib[left][0]["support"]),t)) if spare else None
            expected_other=None if other is None else {"law":other,"still_reached":fixedpoint(native_edges,a,b,{other})}
            need(third==expected_other and (third is None or third["still_reached"]),"nonparticipant control changed")
            t=x["context"];f=t["tool"];case_id=(ends,f)
            need(t in context and case_id not in seen_in_scope,"invented or duplicate context probe")
            seen_in_scope.add(case_id)
            outer=[[f,a],[f,b]]
            need(test([a,outer[0]],v)[0]==test([b,outer[1]],v)[0]=="REFUTED"
                 and x["unguarded_equation"]==outer and test(outer,v)[0]=="REFUTED",
                 "ungarded lift equivalent, or unproved boundary")
            check_ground(outer,x["global_counterexample"],v)
            guarded=fill(outer,q);raw=kpair(guarded);st,(l,_)=test(guarded,v)
            need(st=="PROVED" and x["target_equation"]==guarded and x["result"]==raw
                 and digest(native_dialect(l))==x["common_normal_form_sha256"],"failed guarded transitivity/congruence")
            h=meaning(raw,k)
            need(x["already_observed_exact_result"]==(h in stored),"incorrect guarded novelty")
            if h not in stored:
                new+=1;outcomes.add(h);domains.add(domain);uses.add(f)
            occ+=1
        need(new==num("previously_unobserved_guarded_output",0)
             and len(g["outputs"])-new==num("guarded_output_already_observed",0),
             "novel and known guarded counts differ")
    return {"verified_joint_lift_occurrences":occ,"verified_novel_guarded_laws_distinct":len(outcomes),
            "verified_distinct_useful_domains":len(domains),"verified_distinct_fresh_contexts_used":len(uses)}


def assess(root,p,s):
    cp,h=operational(p,s);origin=cp["final_checkpoint"];period=p["periods"];t=str(period)
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(p),"fkc059_checkpoint_sha256":h}
    native,trace,_,native_receipts,_=check(root/str(s),ident,p,"shared",period,extend(cp,p),source_roles(cp))
    core=native["final_checkpoint"];obs=trace["constructor_inputs_exact"][t];call=trace["calls"][t]
    show(obs,call)
    ids=obs["tools"];ks=tools(core,ids);old=origin["online_theory"]["teids"]
    need(ids[:len(old)]==old and ks[:len(old)]==tools(origin,old),"previously acquired tools changed or were relabeled")
    prior,ph=learned(p,s)
    cyc=trace["audit"][t]["cycle"]
    native_keys=history([*histories(p,s),trace],ks)|{meaning(k,ks) for k in
              [*call["raw"],*cyc["active_out_keys"],*cyc["dormant_out_keys"],*cyc["expansion_input_keys"]]}
    result=construct(origin,core,ids,prior,native_keys,p)
    checks=audit(origin,core,ids,prior,native_keys,result,p)
    return {"seed":s,"verified_end":period,"end_state_digest":native["state_digest"],"learned_sources_checksum":ph,
            "initial_checkpoint_sha256":h,"native_review":native_receipts[t]["counts"],"detached":result,"checked":checks,
            "acquisition":trace["acquisition"],"maxrss_process_kib":trace["maxrss_process_kib"]}


def summary(p,rows):
    full={x["seed"] for x in rows}==set(p["seeds"])
    pos=[x["seed"] for x in rows if x["checked"]["verified_novel_guarded_laws_distinct"]]
    counts=Counter()
    for x in rows:counts.update(x["checked"])
    h=("PILOT_ONLY" if p["cohort"]=="pilot" else "PARTIAL" if not full else
       "SUPPORTED" if len(pos)>=p["positive_seed_min"] else "NOT_SUPPORTED")
    return {"status":"PASSED","complete":full,"cohort":p["cohort"],"positive_lineages":pos,"verified":counts,
            "H1_status":h,"lineages":rows}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort")
    a.add_argument("source",type=Path);a.add_argument("output",type=Path);a.add_argument("seeds",nargs="*",type=int);n=a.parse_args()
    p=plan_for(n.cohort);c,w=process_time(),perf_counter();o=[]
    need(set(n.seeds)<=set(p["seeds"]) and len(set(n.seeds))==len(n.seeds),"invalid seeds")
    for s in n.seeds or p["seeds"]:
        o.append(assess(n.source,p,s));print("independently verified",s,flush=True)
    z=summary(p,o);z.update(verifier_cpu_s=process_time()-c,verifier_wall_s=perf_counter()-w)
    with n.output.open("xb") as out:out.write(blob(z)+b"\n")
    print({k:v for k,v in z.items() if k!="lineages"},flush=True)
