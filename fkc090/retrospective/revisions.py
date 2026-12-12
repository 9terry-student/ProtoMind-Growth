"""Nonvoting audit of the active discriminating returns and selected parent mentions outside expansion."""
import json
from collections import Counter
from zipfile import ZipFile
from fkc053.verify import need
from fkc058.run import write
from fkc090.source import ROOT,member
from fkc090.run import plan_for
from fkc090.future import sealed_bank
from fkc090.index import read


def inspect(p,rec,r,out):
    s=rec["seed"];t=p["periods"];d=ROOT/"results"
    need(r["seeds"]==[s] and out["seed"]==s,"wrong history")
    with ZipFile(d/r["name"]) as z:log=member(z,r,f"{s}/shared-P{t}.trace.json.gz")[0]
    need(log["state_digest"]==out["end_state_digest"],"changed state")
    old=read(p,s)["proofs"];selected={u[1] for c in rec["self"]["tests"] for u in c["pair"]}
    events=log["relations"][str(t)]["events"]
    marked={x["event"]:x["key"] for x in out["future"]["trial"]["tests"]
            if x["status"].startswith("SPLIT_") and x["active"]}
    uses=[];kept=[];first={}
    for j,e in enumerate(events,1):
        first.setdefault(e["child"],j)
        for i,k in enumerate(e["parents"]):
            if k in selected:uses.append([j,e["lane"],i,k,e["child"]])
        if j in marked:
            need(e["child"]==marked[j],"wrong retained event")
            kept.append({"event":j,"original":e,"prior":[old.get(k) for k in e["parents"]],
                         "returned_by":[first.get(k) for k in e["parents"]]})
    need(len(kept)==len(marked),"retained event lost")
    return {"seed":s,"any_literal_parent":uses,"retained":kept}


if __name__=="__main__":
    p=plan_for("confirmatory");d=ROOT/"results";x=sealed_bank(p)
    a=json.loads((d/"confirmatory_archive_receipts.json").read_bytes())
    v=json.loads((d/"confirmatory_verification.json").read_bytes())["lineages"]
    out=[inspect(p,*row) for row in zip(x["results"],a,v,strict=True)]
    for r in out:
        print(r["seed"],Counter(z[1] for z in r["any_literal_parent"]),len(r["retained"]))
        for z in r["retained"]:print(z["event"],z["original"]["lane"],z["prior"],z["returned_by"])
    write(d/"posthoc_retained.json",out)
