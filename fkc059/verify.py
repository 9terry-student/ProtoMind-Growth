"""Replay untouched acquisition and independently test exact composite-law evidence."""
import argparse,json
from collections import Counter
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
from .construct import experiment
from .run import plan_for
from .source import operational,receipts

VAR=["V",0]


def norm(t,v):
    try:
        return L.norm(L.lower(t,v))
    except RecursionError:
        return None
    except AssertionError as e:
        if str(e)!="independent lambda bound reached":
            raise
        return None


def native_dialect(t,d=0):
    if t[0]=="B":return "v",t[1]
    if t[0]=="F":return "v",t[1]+d
    if t[0]=="L":return "l",native_dialect(t[1],d+1)
    if t[0]=="A":return "a",native_dialect(t[1],d),native_dialect(t[2],d)
    raise ValueError("invalid independent proof term")


def lives(t):
    if t[0] in ("B","F"):return t[0]=="F" and t[1]==0
    return any(lives(x) for x in t[1:])


def replace(t,x):
    if type(t) is int:return t
    if t[0]=="V":
        need(t==VAR,"registered source has more than its one scope variable")
        return x
    return list(map(lambda z:replace(z,x),t))


def fill(eq,x):
    return [replace(t,x) for t in eq]


def test(eq,values):
    lhs,rhs=[norm(t,values) for t in eq]
    return ("UNRESOLVED" if lhs is None or rhs is None else "PROVED" if lhs==rhs else "REFUTED"),(lhs,rhs)


def check_ground(eq,record,values):
    n=record["tool"]
    need(type(n) is int and 0<=n<len(values),"counterexample introduced a new argument")
    st,(a,b)=test(fill(eq,n),values)
    need(st=="REFUTED" and record["normal_form_hashes"]==[digest(native_dialect(a)),digest(native_dialect(b))],
         "bad independent closed counterexample or mismatched certificates")


def audit(core,obs,seen,record,p):
    vids=obs["tools"];ks=tools(core,vids);vs=L.tool_terms(core,vids)
    original={}
    for row in obs["kw"]["refuted_cands"]:
        sides=[row["lhs"],row["rhs"]]
        l,r=map(V.T,sides)
        if (V.tvars(l)|V.tvars(r))=={0} and row["nvars"]==1 and row["support"]>=p["min_support"] and (
                V.size(l)+V.size(r)<=p["source_max_nodes"]):
            original.setdefault(kpair(sides),row)
    targets=sorted(original,key=lambda k:(-original[k]["support"],k))[:p["ref_limit"]]
    need(targets==[r["key"] for r in record["sources"]],"selected refuted source population changed")
    probes=[norm([i,VAR],vs) for i in range(len(vs))]
    first={}
    for i,h in enumerate(probes):
        if h is not None:first.setdefault(h,i)
    sc=record["scope"]
    need(sc["total_tools"]==len(vids) and sc["selected_refuted_pool"]==len(targets)
         and sc["raw_refuted_pool"]==len(obs["kw"]["refuted_cands"])
         and sc["distinct_resolved_unary_actions"]==len(first) and sc["unresolved_unary_actions"]==probes.count(None)
         and sc.get("ordered_distinct_action_pairs",0)==len(first)*max(0,len(first)-1),"open tool scope changed")
    eligible_set=set(first.values())
    b=Counter();distinct=set();new_actions=set()
    for r in record["sources"]:
        raw=original[r["key"]];eq=[raw["lhs"],raw["rhs"]]
        need(raw["support"]==r["support"] and raw.get("source","")==r["source"],"origin provenance mismatch")
        if r["base_counterexample"] is not None:
            need(test(eq,vs)[0]=="REFUTED" and r["state"]=="REFUTED","recorded source is not genuinely refuted")
            check_ground(eq,r["base_counterexample"],vs)
        else:
            need(not r["cases"],"reported result without verified source counterexample")
        by=r["counts"]
        sizes=Counter()
        used=set();local_new=set();already=set()
        for z in r["cases"]:
            f,g=z["ordered_actions"]
            need(type(f) is int and type(g) is int and f!=g and f in eligible_set and g in eligible_set
                 and (f,g) not in used and None not in probes,"duplicate/compressed role or unresolved one-tool exclusion")
            used.add((f,g))
            arg=[f,[g,VAR]]
            obj=norm(arg,vs)
            need(z["domain_action"]==arg and obj is not None and lives(obj) and obj not in set(first)|{("F",0)}
                 and z["domain_normal_form_sha256"]==digest(native_dialect(obj)),
                 "conditional domain is constant, already a one-tool action, or the proof differs")
            for i,q in zip((f,g),z["single_counterexamples"],strict=True):
                small=fill(eq,[i,VAR])
                need(test(small,vs)[0]=="REFUTED","one transformation alone already suffices")
                check_ground(small,q,vs)
            eq2=fill(eq,arg);k=kpair(eq2)
            left,right=map(V.T,eq2)
            st,(x,y)=test(eq2,vs)
            need(st=="PROVED" and eq2[0]!=eq2[1] and V.size(left)+V.size(right)<=p["composed_max_nodes"]
                 and z["result_equation"]==eq2 and z["result"]==k
                 and z["common_normal_form_sha256"]==digest(native_dialect(x)),
                 "unproved or misattributed open composite equation")
            q=meaning(k,ks)
            need(z["already_observed_exact_result"]==(q in seen),"incorrect first-seen claim")
            reversed_eq=fill(eq,[g,[f,VAR]])
            need(z["reversed_equation"]==reversed_eq,"wrong reverse expression")
            rv,_=test(reversed_eq,vs);claimed=z["reversed_verdict"]
            if claimed!="UNRESOLVED":
                need(rv==claimed,"mismatched independent reverse scope")
            sizes["reverse_"+claimed.lower()]+=1
            if z["reversed_closed_counterexample"] is not None:
                need(rv=="REFUTED","invalid reversed negativity")
                check_ground(reversed_eq,z["reversed_closed_counterexample"],vs)
                b["certified_order_specific_occurrences"]+=1
            if q not in seen:
                local_new.add(q);distinct.add(q);new_actions.add(obj)
                b["verified_new_occurrences"]+=1
            else:already.add(q)
            b["verified_positive_occurrences"]+=1
        need(len(r["cases"])+by.get("syntactically_identical",0)==by.get("composite_proved",0)
             and len(local_new)==by.get("novel_distinct",0) and len(already)==by.get("already_observed_distinct",0)
             and all(by.get(k,0)==z for k,z in sizes.items()),"recorded positive/proof tallies differ")
        if r["base_counterexample"] is not None:
            used_pairs=sum(by.get(x,0) for x in ("pair_without_two_single_counterexamples","pair_too_large",
                                               "composite_proved","composite_refuted","composite_unresolved"))
            need(used_pairs==sc.get("new_nonconstant_ordered_actions",0),"incomplete planned pair domain")
        for bad in r["sample_failed_pairs"]:
            f,g=bad["roles"];cert=fill(eq,[f,[g,VAR]])
            need(cert==bad["derived_equation"] and test(cert,vs)[0]=="REFUTED","recorded negative cannot be verified")
            b["sampled_independent_negative_pairs"]+=1
    return {**b,"distinct_novel_representations":len(distinct),"distinct_novel_constructive_actions":len(new_actions)}


def assess(folder,p,s):
    if s not in p["seeds"]:raise ValueError("unregistered seed")
    cp,h=operational(p,s);before=extend(cp,p);tape=source_roles(cp)
    period=p["periods"];t=str(period)
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(p),"fkc058_checkpoint_sha256":h}
    native,trace,_,audit_counts,_=check(folder/str(s),ident,p,"shared",period,before,tape)
    core=native["final_checkpoint"];call=trace["calls"][t];obs=trace["constructor_inputs_exact"][t]
    show(obs,call)
    ks=tools(core,obs["tools"])
    known=history([*receipts(p,s),trace],ks)|{meaning(k,ks) for k in call["raw"]}
    cy=trace["audit"][t]["cycle"]
    known|={meaning(k,ks) for k in cy["active_out_keys"]+cy["dormant_out_keys"]+cy["expansion_input_keys"]}
    result=experiment(core,obs,known,p)
    checked=audit(core,obs,known,result,p)
    return {"seed":s,"verified_end":period,"end_state_digest":native["state_digest"],"initial_checkpoint_sha256":h,
            "actual_native_verified_counts":audit_counts[t]["counts"],"acquisition":trace["acquisition"],
            "maxrss_process_kib":trace["maxrss_process_kib"],"detached_search":result,"checked":checked}


def summary(p,rows):
    ids={x["seed"] for x in rows};full=ids==set(p["seeds"])
    need(len(ids)==len(rows) and ids<=set(p["seeds"]),"invalid independently verified cohort")
    pos=[x["seed"] for x in rows if x["checked"]["distinct_novel_representations"]]
    reads=Counter()
    for x in rows:reads.update(x["checked"])
    return {"status":"PASSED","complete":full,"cohort":p["cohort"],"positive_lineages":pos,"verified":reads,
            "H1_status":"PILOT_ONLY" if p["cohort"]=="pilot" else "PARTIAL" if not full else
                        "SUPPORTED" if len(pos)>=p["positive_seed_min"] else "NOT_SUPPORTED","lineages":rows}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=("pilot","confirmatory"))
    a.add_argument("source",type=Path);a.add_argument("output",type=Path);a.add_argument("seeds",type=int,nargs="*")
    ns=a.parse_args();p=plan_for(ns.cohort);c,w=process_time(),perf_counter();rs=[]
    for s in ns.seeds or p["seeds"]:
        rs.append(assess(ns.source,p,s));print("verified",s,flush=True)
    z=summary(p,rs);z["verifier_cpu_s"]=process_time()-c;z["verifier_wall_s"]=perf_counter()-w
    with ns.output.open("xb") as f:f.write(blob(z)+b"\n")
    print({k:x for k,x in z.items() if k!="lineages"},flush=True)
