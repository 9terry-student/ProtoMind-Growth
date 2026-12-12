"""Post-lock provenance audit for the only reused secondary child; no acquisition.

Check its earlier native proof, uninterrupted carriage, and explicit previous closed
receipts for the two subsequent output spellings. This is not a new H1 gate.
"""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import argparse,json

from fkc045 import verify as V
from fkc053 import lambda_check as L
from fkc053.verify import kpair,need,equation
from fkc054.run import checksum
from fkc058.run import write
from fkc070.bank import closed_values
from .legacy_alias import fill,quotient
from .source import ROOT,member


def trace():
    cohort="confirmatory";box=ROOT/"results"
    links=json.loads((box/"confirmatory_birth_children.json").read_bytes())
    s,q=next((x["seed"],v) for x in links["lineages"] for v in x["birth_children"] if v["direct_proof_slots"])
    key=q["child"];ref=q["links"][0]["anchor"]
    need(s==54101 and links["counts"]["new_proof_slots"]==len(q["direct_proof_slots"])==2 and
         len(q["links"])==1 and key=="(((4,22),v0),v1)==(22,(v0,v1))" and ref=="(((4,22),v0),20)==(22,(v0,20))",
         "unexpected selection")
    law=V.parse_key(key)
    need(tuple(fill(x,{1:20}) for x in law)==V.parse_key(ref),"anchor is not a specialization")
    history=[];proofs=[];roles=[];target={}
    for n in range(66,75):
        d=ROOT.parent/f"fkc{n:03}/results"
        receipt,=(j for j in json.loads((d/"confirmatory_archive_receipts.json").read_bytes()) if j["seeds"]==[s])
        f=d/receipt["name"];need(checksum(f)==receipt["sha256"] and f.stat().st_size==receipt["bytes"],"old archive modified")
        with ZipFile(f) as z:
            for loc in sorted(z.namelist()):
                if not loc.endswith(".trace.json.gz"):continue
                tr,_=member(z,receipt,loc)
                for j,r in tr["relations"].items():
                    t=int(j)
                    if not 192<=t<=296:continue
                    cy=tr["audit"][j]["cycle"]
                    x={"review":t,"raw_archive_stage":n,"carried":key in cy["carried_in_keys"],"active":key in cy["active_out_keys"],
                       "input":key in cy["expansion_input_keys"]}
                    history.append(x)
                    for i,e in enumerate(r["events"],1):
                        if e["child"]==key:proofs.append({"review":t,"ordinal":i,"event":e})
                        if key in e["parents"]:
                            roles.append([t,i,e["lane"],e["child"]])
                            if t==296:
                                raw=tr["calls"][j]["raw"][e["child"]]
                                need(e["lane"]=="expand" and list(map(kpair,raw["parent_laws"]))==e["parents"],
                                     "subsequent raw slot mismatch")
                                target[e["child"]]=e
            if n==74:cp=member(z,receipt,f"{s}/shared-P292.checkpoint.json.gz")[0]["final_checkpoint"]
    history.sort(key=lambda x:x["review"]);proofs.sort(key=lambda x:x["review"])
    need([r["review"] for r in history]==list(range(192,297,4)) and
         [[x["review"],x["ordinal"],x["event"]["lane"],x["event"]["source"]] for x in proofs]==q["all_previous_exact_key_proof_events"]
         and {v["event"]["child"] for v in q["direct_proof_slots"]}==set(target),"incorrect proof history")
    ids=cp["online_theory"]["teids"];cells=cp["app_cache"];cut=len(cells)
    ld=SimpleNamespace(rows=cells,pairs={(f,a):(i,r) for i,(f,a,r) in enumerate(cells)})
    closed=closed_values(cp);env=L.tool_terms(cp,ids)
    need(all(L.opens(equation(x),env) for x in [key,ref,*[k for q in proofs for k in q["event"]["parents"]]]),
         "unproved prior open identity")
    receipts=[]
    for k,m in [("(((4,22),35),v0)==(22,((1,10),v0))",{0:35,1:("V",0)}),
                ("((5,(4,22)),v0)==(22,((5,5),v0))",{0:(5,5),1:("V",0)})]:
        actual=target[k];prior=tuple(fill(z,m) for z in law)
        a,rx=quotient(prior,ids,cut,ld,closed);b,ry=quotient(V.parse_key(k),ids,cut,ld,closed)
        need(a==b and L.opens([V.J(u) for u in prior],env) and L.opens(equation(k),env),"prior spelling not established")
        receipts.append({"output":actual,"old_law_bindings":{str(i):V.J(u) for i,u in m.items()},
                         "instantiated_old_equation":list(map(V.J,prior)),"prior_rows":rx,"output_rows":ry,"common_image":a})
    return {"scope":"POSTLOCK_ONLY_REUSED_BIRTH_CHILD","seed":s,"anchor":ref,"earlier_law":key,
            "earlier_proof_events":proofs,"history":history,"consistently_active":all(z["active"] for z in history),
            "carried_after_first":all(z["carried"] and z["input"] for z in history[1:]),
            "explicit_parent_occurrences_from_P192":roles,"comparison_snapshot":292,"strict_cache_cut":cut,
            "subsequent_spellings":receipts,"decoded_tools":{i:[ids[i],env[i]] for i in (4,5,22,35)}}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("output",type=Path);x=a.parse_args()
    z=trace();write(x.output,z)
    print(z["seed"],z["consistently_active"],z["carried_after_first"],len(z["history"]),
          len(z["explicit_parent_occurrences_from_P192"]),len(z["subsequent_spellings"]),flush=True)
