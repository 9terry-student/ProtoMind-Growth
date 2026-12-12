"""Exploratory semantic audit of P260 pilots ONLY. Does a new equality name a new open behavior?"""
import gzip,json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc058.run import write
from fkc075 import atlas
from fkc075.source import ROOT,member
from fkc075.run import plan_for


def canonical(u):
    live={}
    def go(t):
        if t[0]=="F":return ("F",live.setdefault(t[1],len(live)))
        if t[0]=="B":return t
        return (t[0],*map(go,t[1:]))
    return go(u),len(live)


def study(p,s,prior):
    need(p["cohort"]=="pilot" and s in (54001,54007) and p["periods"]==260,"exclusively disjoint pilot histories")
    receipt,=(x for x in json.loads((ROOT/"results"/"pilot_archive_receipts.json").read_bytes()) if x["seeds"]==[s])
    with ZipFile(ROOT/"results"/receipt["name"]) as z:
        state,h=member(z,receipt,f"{s}/shared-P260.checkpoint.json.gz")
        tr,w=member(z,receipt,f"{s}/shared-P260.trace.json.gz")
    obs=tr["constructor_inputs_exact"]["260"];cy=tr["audit"]["260"]["cycle"]
    values=L.tool_terms(state["final_checkpoint"],obs["tools"])
    hist=atlas.read(p,s);previous=hist["proofs"]
    need(not hist["extra_observations"],"unexpected unproved key")
    unknown=[];counts=Counter();full={};known={};prior_keys=set();examples=[];chosen=None
    enrol=prior["screen"]["chosen_ordinal"]
    @lru_cache(maxsize=None)
    def value(t):
        try:return canonical(L.norm(L.lower(t,values)))
        except (AssertionError,RecursionError):
            unknown.append(V.J(t));return None,0
    def note(t,src,top):
        if not V.tvars(t):return
        a,n=value(t)
        if n:known.setdefault(a,src)
        if n and top:full.setdefault(a,src)
        if V.is_app(t):
            note(t[0],src,False);note(t[1],src,False)
    def add(k,t):
        if k in prior_keys:return
        prior_keys.add(k)
        for u in V.parse_key(k):note(u,[t,k],True)
    for k in sorted(previous,key=lambda k:(previous[k][0],k)):add(k,previous[k][0])
    counts["earlier_proof_keys"]=len(previous);counts["earlier_nonconstant_equation_behaviors"]=len(full)
    counts["earlier_nonconstant_subterm_behaviors"]=len(known)
    novice={}
    for index in range(len(values)):
        v=index
        for depth in (1,2,3):
            v=(v,("V",depth-1));sig,arity=value(v)
            if arity:novice.setdefault(sig,[index,depth])
    m=0;carried=set(cy["carried_in_keys"]);active=set(cy["active_out_keys"])
    for ev in tr["relations"]["260"]["events"]:
        k=ev["child"]
        if ev["lane"]=="expand":
            m+=1
            t=V.parse_key(k);x,n=value(t[0])
            need(x is not None and value(t[1])==(x,n),"pilot semantic disagreement")
            flag=k not in prior_keys;ca=bool(carried&set(ev["parents"]));admitted=k in active
            case={"ordinal":m,"key":k,"parents":ev["parents"],"arity":n,"value":x,"in_previous_sides":full.get(x),
                  "in_previous_subexpressions":known.get(x),"plain_tool_application":novice.get(x),
                  "active":admitted,"first_raw_key":flag,"uses_carried":ca}
            if m==enrol:chosen=case
            if flag and ca:
                counts["first_carried_raw"]+=1
                if n:
                    counts["sensitive_normal_form"]+=1
                    if x not in full:
                        counts["first_nonconstant_equation_behavior"]+=1
                        if x not in known:
                            counts["also_not_prior_subterm"]+=1
                            if x not in novice and x!=("F",0):
                                counts["not_plain_tool_depth_1_to_3_or_projection"]+=1
                                counts["such_active"]+=admitted
                                if len(examples)<3:examples.append(case)
                else:counts["erased_or_closed"]+=1
        add(k,260)
    return {"seed":s,"source_checkpoint":h,"source_trace":w,"counts":dict(counts),"chosen":chosen,
            "unknown_terms":unknown,"first_three":examples}


if __name__=="__main__":
    p=plan_for("pilot")
    v=json.loads((ROOT/"results"/"pilot_verification.json").read_bytes())
    result={"purpose":"exploratory; not P300 or preregistered evidence","lineages":[]}
    for r in v["lineages"]:
        x=study(p,r["seed"],r["detached"]);result["lineages"].append(x)
        print(x["seed"],x["counts"],"unknown",len(x["unknown_terms"]),flush=True)
    write(ROOT/"retrospective"/"pilot_semantics.json",result)
