"""Exploratory prior-data audit: did an earlier ground spelling hide a partial instance?

Preserve each open application and variable. Collapse only closed subtrees for which
the *earlier* native snapshot already contains every successful application receipt.
Never make an unrestricted lambda-equivalence test into a novelty criterion.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import argparse,json
from fkc045 import verify as V
from fkc046.verify import canonical
from fkc047.observe import digest
from fkc047.verify import finite_key
from fkc053 import lambda_check as L
from fkc053.verify import equation,need,raw
from fkc054.run import checksum
from fkc058.run import write
from fkc065.ground import Ledger
from fkc070.bank import closed_receipt,closed_values
from fkc072.assay import replay_rewrite
from fkc073 import source as previous_source
from .bank import checked_frame,historical_plan
from .source import ROOT,member,previous


class Absent(Exception):
    pass


def parts(env):
    keys=sorted(env)
    for n in range(len(keys)):
        for s in combinations(keys,n):yield {k:env[k] for k in s}


def fill(t,env):
    if type(t) is int:return t
    if V.is_var(t):return env.get(t[1],t)
    return tuple(fill(x,env) for x in t)


def quotient(pair,available,limit,ld,closed):
    witnesses=set()
    def visit(t):
        if type(t) is int:
            if not 0<=t<len(available):raise Absent("tool not yet named")
            return available[t]
        if V.is_var(t):return t
        a,b=map(visit,t)
        if type(a) is not int or type(b) is not int:return (a,b)
        ix,q=ld.pairs.get((a,b),(-1,None))
        if not (0<=ix<limit and q is not None):raise Absent("prior exact closed application unavailable")
        need(closed_receipt(ld,ix,closed)==[ix,a,b,q],"inconsistent historical closed term")
        witnesses.add((ix,a,b,q));return q
    result=tuple(map(visit,pair))
    return result,sorted(witnesses)


def equal(a,b,count):
    one=canonical(*a)==canonical(*b)
    ids=range(count)
    two=finite_key([V.J(x) for x in a],ids)==finite_key([V.J(x) for x in b],ids)
    need(one==two,"alpha-equivalence and symmetry checks disagree")
    return one


def recover(p,s):
    c=p["cohort"];frame=checked_frame(p,s)
    if not frame["anchors"]:return {"seed":s,"counts":{},"cases":[]}
    old,f,r,state=previous(p,s);b=old["boundary"]
    path=ROOT.parent/f"fkc073/results/{c}_verification.json"
    need(checksum(path)==frame["prior_report_sha256"],"earlier score report mismatch")
    z,=(x["detached"] for x in json.loads(path.read_bytes())["lineages"] if x["seed"]==s)
    chains={x["child"]:x for x in z["primary_verified_chains"]}
    need(digest(z)==frame["prior_detached_sha256"] and len(chains)==len(frame["anchors"]),"wrong prior ledger")
    _,src,receipt,earlier=previous_source.previous(old,s)
    with ZipFile(src) as a:
        entry,h=previous_source.member(a,receipt,f"{s}/shared-P{b:02d}.checkpoint.json.gz")
    need(entry["state_digest"]==earlier,"earlier verified state mismatch")
    snapshots={b:entry["final_checkpoint"]};days={}
    with ZipFile(f) as a:
        for t in old["blocks"]:
            cp,h=member(a,r,f"{s}/shared-P{t:02d}.checkpoint.json.gz")
            snapshots[t]=cp["final_checkpoint"]
            days[t-4]=member(a,r,f"{s}/shared-P{t:02d}.trace.json.gz")[0]["law_provenance"]
    ld=Ledger(snapshots,[b,*old["blocks"]])
    closed=closed_values(ld.core);terms=L.tool_terms(ld.core,ld.tools)
    n=len(ld.core["id_key"]);counts=Counter();all_cases=[]
    for anchor in frame["anchors"]:
        k=anchor["child"];q=chains[k];pair=tuple(map(V.T,equation(k)))
        need(digest(q)==anchor["chain_sha256"] and L.opens(equation(k),terms),"bad frozen anchor")
        tested=Counter();hits=[];misses=Counter();seen=set()
        for support in q["qualified_feedback_support_roles"]:
            for _,_,row in support["linked"]:
                v=row["actual_origin_feedback"];prior=v["snapshot_period"];iv=v["exact_raw_application"]
                day=days[prior];snapshot=day["snapshots"][str(v["snapshot_index"])]
                ev,=(w for w in day["feedback"][str(v["app_period"])] if digest(w)==v["trace_sha256"])
                need(ld.cuts[prior]<=iv[0] and list(ld.rows[iv[0]])==iv[1:] and snapshot["period"]==prior
                     and snapshot==snapshots[prior]["online_law_snapshot"]
                     and tuple(v["rewrite_steps"])==replay_rewrite(ev,snapshot),"wrong actual earlier rewrite")
                ids=snapshot["tool_eids"];cut=ld.cuts[prior]
                for j,step in enumerate(ev["trace"]):
                    if (iv[0],j) in seen:continue
                    seen.add((iv[0],j))
                    rule=snapshot["laws"][step["law_idx"]];g=raw(rule)
                    need(g in anchor["producers"],"actual producer omitted")
                    law=tuple(map(V.T,equation(g)))
                    env={int(u):V.T(r) for u,r in step["subst"].items()}
                    need(set(env)==V.tvars(law[0])|V.tvars(law[1]) and not any(V.tvars(y) for y in env.values()),
                         "incomplete or nonclosed observed substitution")
                    for chosen in parts(env):
                        partial=tuple(fill(z,chosen) for z in law)
                        if len(V.tvars(pair[0])|V.tvars(pair[1]))!=len(env)-len(chosen):continue
                        tested["same_variable_count_partials"]+=1
                        try:
                            x,rx=quotient(partial,ids,cut,ld,closed)
                            y,ry=quotient(pair,ids,cut,ld,closed)
                        except Absent as e:
                            misses[str(e)]+=1;continue
                        tested["complete_earlier_closed_receipts"]+=1
                        if not equal(x,y,n):continue
                        need(L.opens([V.J(u) for u in partial],terms),"partial earlier law is not independently true")
                        hits.append({"source":g,"observed_step":j,"period":v["app_period"],"feedback_application":iv,
                                     "prior_snapshot":prior,"strict_prior_cache_cut":cut,"substitution":{str(u):V.J(z) for u,z in chosen.items()},
                                     "source_partial":[V.J(u) for u in partial],"source_closed_witnesses":rx,
                                     "child_closed_witnesses":ry,"equal_open_skeleton_on_eids":[V.J(u) for u in y]})
        status="prior_operational_spelling" if hits else "incomplete_availability" if misses else "no_match_in_scope"
        counts[status]+=1;counts["anchors"]+=1
        if anchor["terminal_pool"]=="active":counts["active_"+status]+=1
        all_cases.append({"child":k,"entry_pool":anchor["terminal_pool"],"status":status,
                          "scope":dict(tested),"unavailable":dict(misses),"matches":hits})
    return {"seed":s,"counts":dict(counts),"cases":all_cases}


def synthetic():
    class Fixture:
        pairs={(0,1):(0,2),(2,2):(1,3)}
        rows=((0,1,2),(2,2,3))
    class Val:
        def __call__(self,k):
            x,y=L.K,L.S
            if k==2:return L.norm(("A",x,y))
            if k==3:return L.norm(("A",self(2),self(2)))
            return [x,y][k]
    ld=Fixture();closed=Val();v=("V",0);w=("V",3)
    q=(((0,1),v),(0,1));r=((2,w),2);s=((v,2),2)
    conv=lambda p,cut:quotient(p,[0,1,2,3],cut,ld,closed)[0]
    need(equal(conv(q,1),conv(r,1),4) and equal(conv(q,1),conv(r[::-1],1),4)
         and not equal(conv(q,1),conv(s,1),4),"open skeleton erasure or alpha/orientation problem")
    try:conv(q,0)
    except Absent:pass
    else:raise ValueError("post-cut or circular alias admitted")
    need(list(parts({0:1,1:2}))==[{}, {0:1},{1:2}],"nonexhaustive partials")
    return "PASSED"


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=["pilot","confirmatory"])
    a.add_argument("scratch",type=Path);a.add_argument("seed",nargs="?",type=int);x=a.parse_args()
    p=historical_plan(x.cohort);check=synthetic()
    name=lambda s:x.scratch/f"alias-{x.cohort}-{s}.json"
    if x.seed is not None:
        q=recover(p,x.seed);write(name(x.seed),q);print(q["seed"],q["counts"],flush=True)
    else:
        rows=[json.loads(name(s).read_bytes()) for s in p["seeds"]];counts=Counter()
        for z in rows:counts.update(z["counts"])
        need(counts["anchors"]==p["required_previous_abstractions"],"partial old frame")
        write(ROOT/"results"/(x.cohort+"_earlier_spelling_audit.json"),
              {"stage":"FKC-073","scope":"EXPLORATORY_LEGACY_DATA_ONLY","status":check,
               "cohort":x.cohort,"counts":dict(counts),"lineages":rows})
        print(x.cohort,dict(counts),flush=True)
