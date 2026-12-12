"""Diagnostic only: an earlier expression used under an arbitrary consumer acquires an operator role."""
from collections import Counter
from zipfile import ZipFile
import json
from fkc045 import verify as V
from fkc053.verify import need,raw
from fkc053 import lambda_check as L
from fkc058.run import write
from fkc077.space import Algebra,X
from fkc081.access import Assay,exact
from fkc081.checks import Search
from fkc082.evidence import compatible
from fkc082.overlap import token
from fkc082.index import read
from fkc082.run import plan_for
from fkc082.source import ROOT,operational,member
from fkc082.future import sealed_bank

Y=("V",1)
TARGET="(((23,33),v0),v1)==v0"


def match(k):
    l,t=V.parse_key(k)
    if not (V.is_app(l) and l[0]==X and V.is_app(l[1]) and l[1][1]==Y and not V.tvars(l[1][0])):return
    if not (V.is_app(t) and t[1]==Y and V.is_app(t[0]) and t[0][1]==X and not V.tvars(t[0][0])):return
    return l[1][0],t[0][0]


def flip(k):
    l,t=V.parse_key(k)
    if V.is_app(l) and V.is_app(l[0]) and not V.tvars(l[0][0]) and (l[0][1],l[1])==(X,Y) and t==(Y,X):
        return l[0][0]


def census(p,r,x,ar):
    base=ROOT/"results";s=r["seed"];t=p["periods"]
    roles={k:match(k) for k in r["online"] if match(k)}
    reversals={k:flip(k) for k in r["online"] if flip(k) is not None}
    if not roles:return {"seed":s,"rows":[],"counts":{},"flips":list(reversals)}
    start,h=operational(p,s)
    with ZipFile(base/ar["name"]) as z:
        cp,_=member(z,ar,f"{s}/shared-P{t}.checkpoint.json.gz")
        log,_=member(z,ar,f"{s}/shared-P{t}.trace.json.gz")
    need(h==x["initial_checkpoint_sha256"] and x["end_state_digest"]==log["state_digest"]==cp["state_digest"],"different history")
    f=x["future"];old=start["final_checkpoint"];new=cp["final_checkpoint"]
    final=list(map(raw,new["online_law_snapshot"]["laws"]));need(final==f["terminal"],"different terminal")
    idx=read(p,s);history=idx["proofs"].keys()|idx["extra_observations"].keys()
    a=Assay(r,new,Algebra(p,old,new));pre=Search(r["online"]);post=Search(final)
    counts=Counter();rows=[];events=log["relations"][str(t)]["events"]
    for k,(A,D) in roles.items():
        key=V.key(((A,X),Y),X);u,v=V.parse_key(key)
        term=a.form(A);other=a.form(D)
        need(a.valid(k) and term is not None and other is not None,"cannot characterize a consumer")
        counts["consumer"]+=1;counts["projects_first"]+=int(term==L.K)
        if term!=L.K:
            rows.append({"earlier":k,"A":V.J(A),"D":V.J(D),"form_A":term,"form_D":other});continue
        need(a.valid(key),"invalid forecast")
        prev=a.old.step(u);q=a.present.step(u)
        need((prev is None)==(not pre.reductions(u)) and (q is None)==(not post.reductions(u)),"earlier availability")
        fresh=key not in history
        items=[(j,e) for j,e in enumerate(events,1) if e["child"]==key]
        is_new=fresh and key in final
        need(not is_new or (items and key in f["fresh"]),"addition lacks a receipt")
        win=exact(q,key,v);matches=[];attested=[]
        for w,c in zip(r["inventory"]["forks"],f["cases"],strict=True):
            if w["identity"]!=token(u,v) or k not in w["parents"] or not set(w["parents"])&reversals.keys():continue
            matches.append(c["index"])
            chosen=c["bridge"]
            if chosen and chosen["key"]==key and chosen["receipt"] and compatible(w,chosen["receipt"]):
                attested.append({"index":c["index"],"rule_order":w["parents"],"receipt":chosen["receipt"],"H2":c["H2"]})
        stats={"target_old_online":key in r["online"],"target_first":fresh,"old_stuck":prev is None,
               "first_online":is_new,"newly_selected":is_new and win,"first_at_boundary":r["origins"][k][0]==p["boundary"],
               "flip_disagreement":bool(matches),"matching_ancestry":bool(attested)}
        counts.update({name:int(v) for name,v in stats.items()})
        rows.append({"earlier":k,"date":r["origins"][k],"A":V.J(A),"D":V.J(D),"form_A":term,"form_D":other,"key":key,
                     "status":stats,"before":prev,"after":q,"events":items,"witnesses":matches,"attested":attested})
    return {"seed":s,"rows":rows,"counts":dict(counts),"flips":list(reversals),
            "distinct_A":len(set(y[0] for y in roles.values())),"distinct_D":len(set(y[1] for y in roles.values()))}


if __name__=="__main__":
    c="confirmatory";p=plan_for(c);bank=sealed_bank(p)
    base=ROOT/"results";doc=json.loads((base/f"{c}_verification.json").read_bytes())
    ars=json.loads((base/f"{c}_archive_receipts.json").read_bytes())
    out=[]
    for r,x,ar in zip(bank["results"],doc["lineages"],ars,strict=True):
        need(r["seed"]==x["seed"]==ar["seeds"][0],"different cohorts")
        z=census(p,r,x,ar);out.append(z);print(z["seed"],z["counts"],z.get("distinct_D"))
    target=[x for z in out if z["seed"]==54113 for x in z["rows"] if x.get("key")==TARGET];print("selected",len(target))
    write(ROOT/"retrospective/consumer.json",{"histories":out,"selected":target})
