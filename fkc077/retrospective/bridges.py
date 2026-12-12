"""Post-hoc census of all six retained mature operations and all three retained pilot operations."""
from collections import Counter
import json
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need,kpair
from fkc058.run import write
from fkc077 import index
from fkc077.source import ROOT,member
from fkc077.space import X


def bridge(q,p,proofs,tr):
    j=str(p["periods"]);s=q["seed"];d=q["detached"]
    active=[u for u in d["selected"] if u["assessment"]["status"]=="SEPARATED" and u["active_at_exit"]]
    events=tr["relations"][j]["events"];cy=tr["audit"][j]["cycle"]
    pairs=[]
    for u in active:
        r=d["screen"][u["ordinal"]-1];key=r["key"]
        need(key==u["key"] and key in cy["active_out_keys"] and r["source"]=="crit_pair","wrong retained proof")
        item=events[r["event"]-1];event=tr["calls"][j]["events"][u["ordinal"]-1]
        need(item["child"]==event["key"]==key and item["parents"]==r["ordered_parents"]
             ==[kpair(z) for z in event["evidence"]["parent_laws"]],"wrong native proof roles")
        old,=r["prior_explicit_roles"];a,=(k for k in r["ordered_parents"] if k!=old["key"])
        (step,new),=((i,x) for i,x in enumerate(events,1) if x["child"]==a)
        need(a not in proofs and step<r["event"] and new["lane"]=="extract" and new["source"]=="shared_abs"
             and new["typed"]["support"]==2 and a in cy["expansion_input_keys"] and a not in cy["carried_in_keys"]
             and old["origin"]==proofs[old["key"]] and old["key"] in cy["carried_in_keys"],"not a new-old bridge")
        pairs.append({"ordinal":u["ordinal"],"event":r["event"],"key":key,"meaning":digest(u["meaning"]),
                      "new_key":a,"new_event":step,"new_source":new["source"],"new_support":new["typed"]["threshold_roles"],
                      "new_active":a in cy["active_out_keys"],"old_key":old["key"],"old_origin":old["origin"],"old_slot":old["role"],
                      "old_active":old["key"] in cy["active_out_keys"]})
    if s==54113:
        f=lambda x:(18,x);g=lambda x:((4,18),x);h=lambda x:((30,18),x);i=lambda x:((31,18),x)
        need({z["old_key"] for z in pairs}=={V.key(f(g(X)),h(X))} and {z["new_key"] for z in pairs}=={V.key(g(f(X)),i(X))}
             and {z["key"] for z in pairs}=={V.key(i(g(X)),g(h(X))),V.key(h(f(X)),f(i(X)))},"composition orientation")
    return {"seed":s,"period":p["periods"],"ordered_candidates":pairs}


def run(c):
    p=index.plan(c);d=ROOT/"results"
    v=json.loads((d/f"{c}_verification.json").read_bytes());out=[]
    for r in v["lineages"]:
        if not r["detached"]["counts"]["separated_active"]:continue
        s=r["seed"];seal,=(x for x in json.loads((d/f"{c}_archive_receipts.json").read_bytes()) if x["seeds"]==[s])
        with ZipFile(d/seal["name"]) as z:tr,sha=member(z,seal,f"{s}/shared-P{p['periods']}.trace.json.gz")
        need(tr["state_digest"]==r["end_state_digest"],"changed proof state")
        b=bridge(r,p,index.read(p,s)["proofs"],tr);b["trace"]=sha;out.append(b)
    need(sum(len(k["ordered_candidates"]) for k in out)==v["counts"]["separated_active"],"omitted active witness")
    return out


if __name__=="__main__":
    z={"status":"POST_HOC_ALL_ACTIVE","pilot":run("pilot"),"confirmatory":run("confirmatory")}
    write(ROOT/"retrospective"/"bridges.json",z)
    for c in ("pilot","confirmatory"):
        for g in z[c]:print(g["seed"],[(x["ordinal"],x["new_active"],x["old_active"]) for x in g["ordered_candidates"]])
