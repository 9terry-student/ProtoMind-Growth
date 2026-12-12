"""Post-lock exploratory FKC-073 historical diagnostic, no FKC-074 learner outcomes.

Generalize an *actual closed binding*, retaining the exact ground instance of a
recorded rewrite. Only known closed islands from before that feedback can collapse.
This is a sufficient positive certificate, not an exhaustive negative criterion.
"""
from collections import Counter
from itertools import product
from pathlib import Path
from zipfile import ZipFile
import argparse,json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need,equation,raw
from fkc054.run import checksum
from fkc058.run import write
from fkc065.ground import Ledger
from fkc070.bank import closed_values
from fkc072.assay import replay_rewrite
from fkc073 import source as previous_source
from .bank import checked_frame,historical_plan
from .legacy_alias import fill,quotient,Absent
from .source import ROOT,member,previous


def nodes(t):
    yield t
    if V.is_app(t):
        yield from nodes(t[0]);yield from nodes(t[1])


def plug(pair,m):
    return tuple(fill(a,m) for a in pair)


def openings(h,ground,record):
    variables=set().union(*map(V.tvars,h))
    need(len(variables)==1 and not any(map(V.tvars,ground)),"expected a unary anchor and a closed row")
    i,=variables
    openings=sorted({t for y in h for t in nodes(y) if V.tvars(t)},key=repr)
    options=sorted({t for y in ground for t in nodes(y)},key=repr)
    for a in options:
        inst=plug(h,{i:a})
        if inst!=ground and inst!=ground[::-1]:continue
        choices=[[y]+[u for u in openings if fill(u,{i:a})==y] for _,y in sorted(record.items())]
        candidates=[]
        for row in product(*choices):
            if not any(map(V.tvars,row)):continue
            m=dict(zip(sorted(record),row,strict=True))
            need({j:fill(x,{i:a}) for j,x in m.items()}==record,"generalization changed actual substitution")
            candidates.append(m)
        yield i,a,candidates


def fixtures():
    x=("V",0);h=(((0,13),(2,(x,16))),(2,(x,16)))
    ground=plug(h,{0:28});m={1:(2,(28,16))}
    for src in [ground,ground[::-1]]:
        z,=list(openings(h,src,m));need(z==(0,28,[{1:(2,(x,16))}]),"open subterm not recovered")
    need(list(openings(h,ground,{1:(2,(8,16))}))==[(0,28,[])],"changed actual binding")
    need(not list(openings(h,(ground[0],(2,(8,16))),m)),"inconsistent occurrence")
    h2=(((0,1),x),1)
    need(list(openings(h2,plug(h2,{0:2}),{4:1,8:2}))==[(0,2,[{4:1,8:x}])],"closed binding must remain unchanged")
    return "PASSED"


def spell(m):
    return {str(i):V.J(v) for i,v in sorted(m.items())}


def examine(p,s):
    c=p["cohort"];fr=checked_frame(p,s);old,f,receipt,_=previous(p,s)
    ledger=ROOT.parent/f"fkc073/results/{c}_verification.json"
    need(checksum(ledger)==fr["prior_report_sha256"],"wrong earlier archive")
    d,=(x["detached"] for x in json.loads(ledger.read_bytes())["lineages"] if x["seed"]==s)
    need(digest(d)==fr["prior_detached_sha256"],"earlier score mismatch")
    rows={a["child"]:a for a in d["primary_verified_chains"]}
    need(set(rows)=={x["child"] for x in fr["anchors"]},"frozen frame mismatch")
    if not rows:return {"seed":s,"counts":{},"anchors":[]}
    b=old["boundary"];_,src,r0,_=previous_source.previous(old,s)
    with ZipFile(src) as z:initial=previous_source.member(z,r0,f"{s}/shared-P{b}.checkpoint.json.gz")[0]
    histories={};checks={b:initial["final_checkpoint"]}
    with ZipFile(f) as z:
        for t in old["blocks"]:
            checks[t]=member(z,receipt,f"{s}/shared-P{t}.checkpoint.json.gz")[0]["final_checkpoint"]
            histories[t-4]=member(z,receipt,f"{s}/shared-P{t}.trace.json.gz")[0]["law_provenance"]
    ld=Ledger(checks,[b,*old["blocks"]]);closed=closed_values(ld.core)
    per=[];ct=Counter()
    for anchor in fr["anchors"]:
        k=anchor["child"];h=V.parse_key(k);chain=rows[k];hits=[];seen=set();counts=Counter()
        for role in chain["qualified_feedback_support_roles"]:
            for _,ground_key,e in role["linked"]:
                ground=V.parse_key(ground_key);v=e["actual_origin_feedback"];a=v["snapshot_period"]
                day=histories[a];snap=day["snapshots"][str(v["snapshot_index"])]
                found,=(x for x in day["feedback"][str(v["app_period"])] if digest(x)==v["trace_sha256"])
                idx,*obs=v["exact_raw_application"];cut=ld.cuts[a];ids=snap["tool_eids"]
                need(snap==checks[a]["online_law_snapshot"] and a<v["app_period"]<=anchor["birth_review"]
                     and cut<=idx and list(ld.rows[idx])==obs and raw_id(e)==ground_key
                     and tuple(v["rewrite_steps"])==replay_rewrite(found,snap),"wrong grounded witness")
                vals=L.tool_terms(ld.core,ids);need(L.opens(equation(k),vals),"invalid open H")
                for j,step in enumerate(found["trace"]):
                    if (ground_key,idx,j) in seen:continue
                    seen.add((ground_key,idx,j));counts["attributed_rewrite_steps"]+=1
                    law=snap["laws"][step["law_idx"]];g=raw(law);rule=V.parse_key(g)
                    observed={int(i):V.T(y) for i,y in step["subst"].items()}
                    need(g in anchor["producers"] and set(observed)==set().union(*map(V.tvars,rule)) and
                         not any(map(V.tvars,observed.values())) and L.opens(equation(g),vals),"wrong actual G/binding")
                    witnesses=list(openings(h,ground,observed))
                    if not witnesses:counts["no_literal_support_instance"]+=1
                    for vid,argument,choices in witnesses:
                        counts["literal_support_matches"]+=1
                        for m in choices:
                            counts["ground_preserving_openings"]+=1
                            generalized=plug(rule,m)
                            need(plug(generalized,{vid:argument})==plug(rule,observed),"reapplication did not recover actual equation")
                            try:
                                sx,w=quotient(generalized,ids,cut,ld,closed);sy,y=quotient(h,ids,cut,ld,closed)
                            except Absent:
                                counts["missing_prior_receipt"]+=1;continue
                            counts["fully_witnessed_openings"]+=1
                            if sx!=sy and sx!=sy[::-1]:continue
                            need(L.opens([V.J(z) for z in generalized],vals),"invalid prior specialization")
                            nontrivial=any(V.is_app(y) and V.tvars(y) for y in m.values())
                            hits.append({"source":g,"feedback_period":v["app_period"],"cache_row":idx,"step_index":j,
                              "direction":step["direction"],"path":step["path"],"ground_support":ground_key,
                              "snapshot":a,"strict_cut":cut,"variable":vid,"argument":V.J(argument),
                              "original_binding":spell(observed),"opened_binding":spell(m),"uses_open_application":nontrivial,
                              "prior_source_application_rows":w,"prior_target_application_rows":y,
                              "generalized_equation":[V.J(z) for z in generalized],"common_form":sy,"reversed":sx!=sy})
        ct["anchors"]+=1;ct.update(counts)
        counts["hits"]=len(hits)
        status="WITNESSED" if hits else "MISSING_INPUT" if counts["missing_prior_receipt"] or counts["no_literal_support_instance"] else "NO_WITNESS_IN_SCOPE"
        ct[status]+=1
        if hits:
            ct["root_forward_witness"]+=int(any(not z["path"] and z["direction"]=="fwd" for z in hits))
            ct["opened_a_compound_subterm"]+=int(any(z["uses_open_application"] for z in hits))
            ct["active_witnessed"]+=int(anchor["terminal_pool"]=="active")
        per.append({"anchor":k,"pool":anchor["terminal_pool"],"status":status,"counts":dict(counts),"witnesses":hits})
    return {"seed":s,"counts":dict(ct),"anchors":per}


def raw_id(e):
    a,b=e["native_presented_operands"];r=e["native_presented_raw_return"]
    k=V.parse_key(e["key"])
    need(k in (((V.T(a),V.T(b)),V.T(r)),(V.T(r),(V.T(a),V.T(b)))),"mismatched presentation")
    return e["key"]


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("cohort",choices=["pilot","confirmatory"]);a.add_argument("scratch",type=Path)
    a.add_argument("seed",type=int,nargs="?");w=a.parse_args();p=historical_plan(w.cohort);checks=fixtures()
    name=lambda s:w.scratch/f"spelling-{w.cohort}-{s}.json"
    if w.seed is not None:
        need(not name(w.seed).exists(),"preserve earlier record")
        q=examine(p,w.seed);write(name(w.seed),q);print(w.seed,q["counts"],flush=True)
    else:
        rr=[json.loads(name(s).read_bytes()) for s in p["seeds"]];tot=Counter()
        for row in rr:tot.update(row["counts"])
        need(tot["anchors"]==p["required_previous_abstractions"],"coverage")
        write(w.scratch/f"{w.cohort}_historical_grounded_spelling.json",
              {"scope":"POSTLOCK_HISTORICAL_FKC073_ONLY","status":checks,"cohort":w.cohort,"counts":dict(tot),"lineages":rr})
        print(w.cohort,dict(tot),flush=True)
