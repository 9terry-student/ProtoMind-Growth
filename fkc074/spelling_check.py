"""Forward certificate checker for post-lock historical diagnostics, not a discovery search.

This does not import the opening search, its matcher, its parser or its quotient
routine. It derives the two open images using only the *listed prior rows* and
the prior tool snapshot and checks each row with the unchanged S/K interpreter.
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
import argparse,json
from fkc047.observe import digest
from fkc053.verify import need
from fkc053 import lambda_check as L
from fkc054.run import checksum
from fkc058.run import write
from fkc073.source import previous as older,member as before
from .bank import checked_frame,historical_plan
from .source import ROOT,member,previous


def sub(x,m):
    if isinstance(x,int):return x
    if x[0]=="V":return m[str(x[1])]
    return [sub(u,m) for u in x]


def parts(x):
    if not isinstance(x,int) and x[0]!="V":
        yield from parts(x[0]);yield from parts(x[1])
    yield x


def collapse(pair,receipts,cp):
    ids=cp["online_law_snapshot"]["tool_eids"];rows=cp["app_cache"]
    @lru_cache(maxsize=None)
    def val(i):
        if i in (0,1):return (L.K,L.S)[i]
        f,x=cp["id_pair"][i];need(0<=f<i and 0<=x<i,"invalid native tool ordering")
        return L.norm(("A",val(f),val(x)))
    table={};used=set()
    for j,f,a,r in receipts:
        need(0<=j<len(rows) and rows[j]==[f,a,r] and r is not None and (f,a) not in table,"bad prior row")
        need(L.norm(("A",val(f),val(a)))==val(r),"incorrect prior application")
        table[f,a]=r
    def read(t):
        if type(t) is int:return ids[t]
        if t[0]=="V":return t
        x,y=map(read,t)
        if type(x) is int and type(y) is int:
            used.add((x,y));return table[x,y]
        return [x,y]
    result=list(map(read,pair));need(used==set(table),"unused application")
    return result


def check(p,s,case,prior,frame):
    t=case["snapshot"];cp,day=prior[t];saved=cp["online_law_snapshot"]
    v,=(v for v in frame["qualified_feedback_support_roles"] if any(
        k==case["ground_support"] and row["actual_origin_feedback"]["exact_raw_application"][0]==case["cache_row"]
        for _,k,row in v["linked"]))
    origin,=(row["actual_origin_feedback"] for _,k,row in v["linked"]
             if k==case["ground_support"] and row["actual_origin_feedback"]["exact_raw_application"][0]==case["cache_row"])
    need(origin["snapshot_period"]==t and len(cp["app_cache"])==case["strict_cut"]<=case["cache_row"]
         and t<origin["app_period"]==case["feedback_period"]<=frame["period"],"future dependency")
    tr,=(x for x in day["feedback"][str(origin["app_period"])] if digest(x)==origin["trace_sha256"])
    need(saved==day["snapshots"][str(tr["snapshot_idx"])],"unexpected law snapshot")
    step=tr["trace"][case["step_index"]];law=saved["laws"][step["law_idx"]]
    g=list(L.parse_eq(case["source"]));h=list(L.parse_eq(frame["child"]))
    need([law["lhs"],law["rhs"]]==g and step["direction"]==case["direction"] and step["path"]==case["path"]
         and step["subst"]==case["original_binding"],"wrong recorded substitution")
    gen=case["opened_binding"];env={str(case["variable"]):case["argument"]}
    need(set(gen)==set(step["subst"]) and {i:sub(v,env) for i,v in gen.items()}==step["subst"],"not the original binding")
    args=[x for a in h for x in parts(a)]
    need(all(u==step["subst"][i] or u in args for i,u in gen.items()),"new term outside target")
    ground=list(L.parse_eq(case["ground_support"]))
    need([sub(u,env) for u in h] in (ground,ground[::-1]),"incorrect anchor grounding")
    opened=[sub(u,gen) for u in g]
    need(opened==case["generalized_equation"] and [sub(u,env) for u in opened]==[sub(u,step["subst"]) for u in g],
         "old equation not recovered")
    left=collapse(opened,case["prior_source_application_rows"],cp)
    right=collapse(h,case["prior_target_application_rows"],cp)
    need(left==(right[::-1] if case["reversed"] else right) and right==case["common_form"],"unequal residual open syntax")
    terms=L.tool_terms(cp,saved["tool_eids"])
    need(all(L.opens(z,terms) for z in (g,h,opened)),"false equation")
    return {"anchor":frame["child"],"source":case["source"],"witness_sha256":digest(case),
            "root_forward":step["path"]==[] and step["direction"]=="fwd","birth":frame["period"],"cut":t}


def verify(c,path,s):
    p=historical_plan(c);fr=checked_frame(p,s)
    original=ROOT.parent/f"fkc073/results/{c}_verification.json"
    need(checksum(original)==fr["prior_report_sha256"],"bad earlier report")
    row,=(v["detached"] for v in json.loads(original.read_bytes())["lineages"] if v["seed"]==s)
    data=json.loads((path/f"{c}_historical_grounded_spelling.json").read_bytes())
    q,=(v for v in data["lineages"] if v["seed"]==s)
    links={v["child"]:v for v in row["primary_verified_chains"]}
    need(digest(row)==fr["prior_detached_sha256"] and set(links)=={a["anchor"] for a in q["anchors"]} and
         len(links)==len(q["anchors"]),"earlier source or new frame mismatch")
    if not links:return {"seed":s,"confirmed":[]}
    old,f,r,_=previous(p,s);_,f0,r0,_=older(old,s);base=old["boundary"];prior={}
    with ZipFile(f0) as z:cp=before(z,r0,f"{s}/shared-P{base}.checkpoint.json.gz")[0]["final_checkpoint"]
    with ZipFile(f) as z:
        for t in old["blocks"]:
            tape=member(z,r,f"{s}/shared-P{t}.trace.json.gz")[0]
            prior[t-4]=(cp,tape["law_provenance"])
            cp=member(z,r,f"{s}/shared-P{t}.checkpoint.json.gz")[0]["final_checkpoint"]
    out=[]
    for v in q["anchors"]:
        need((v["status"]=="WITNESSED")==bool(v["witnesses"]),"witness flag")
        for x in v["witnesses"]:out.append(check(p,s,x,prior,links[v["anchor"]]))
    need(len(set(z["anchor"] for z in out))==q["counts"].get("WITNESSED",0),"bad independent counts")
    return {"seed":s,"confirmed":out}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("cohort",choices=["pilot","confirmatory"]);a.add_argument("dir",type=Path);a.add_argument("seed",type=int,nargs="?")
    w=a.parse_args();c=w.cohort;p=historical_plan(c)
    name=lambda s:w.dir/f"{c}-authenticated-{s}.json"
    if w.seed is not None:
        o=verify(c,w.dir,w.seed);write(name(w.seed),o);print(w.seed,len(o["confirmed"]),flush=True)
    else:
        records=[json.loads(name(s).read_bytes()) for s in p["seeds"]]
        sc=json.loads((w.dir/f"{c}_historical_grounded_spelling.json").read_bytes())
        keys={(r["seed"],k["anchor"]) for r in records for k in r["confirmed"]}
        earlier=json.loads((ROOT/f"results/{c}_earlier_spelling_audit.json").read_bytes())
        old={(r["seed"],v["child"]) for r in earlier["lineages"] for v in r["cases"]
             if v["status"]=="prior_operational_spelling"}
        need(len(keys)==sc["counts"]["WITNESSED"],"confirmed count mismatch")
        result={"scope":"HISTORICAL_POSITIVE_CERTIFICATES_ONLY","cohort":c,"checked":len(keys),
                "earlier_narrow_overlap":len(keys&old),"only_in_earlier_narrow":len(old-keys),
                "additional_confirmed":len(keys-old),"root_forward":len({(r["seed"],k["anchor"]) for r in records
                    for k in r["confirmed"] if k["root_forward"]}),"records":records}
        write(w.dir/f"{c}_historical_spelling_authentication.json",result)
        print({k:v for k,v in result.items() if k!="records"},flush=True)
