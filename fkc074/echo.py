"""Secondary, non-gating census of direct *birth-review offspring* versus their parents.

These descriptive exact-key links are not causal transmission, first-observed novelty,
or direct later reuse of the anchor. Never imported by the learning process.
"""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile

from fkc047.observe import digest
from fkc053.verify import equation,kpair,need,raw
from fkc053 import lambda_check as L
from fkc054.run import checksum
from fkc058.run import write
from fkc063.ancestry import reviews
from fkc073.ancestry_input import before
from .assay import tracked_output
from .bank import checked_frame,inventory
from .run import plan_for
from .source import ROOT,member,previous


def proofs(x,t,ledger):
    for n,e in enumerate(x["relations"][str(t)]["events"],1):
        if e["child"] in ledger:
            ledger[e["child"]].append([t,n,e["lane"],e["source"]])


def inherited(p,s):
    frame=checked_frame(p,s);old,f,receipt,state=previous(p,s)
    uses=defaultdict(list)
    for a in frame["anchors"]:
        for h in a["prior_explicit_uses"]:
            if h["same_review"]:uses[h["child"]].append((a,h))
    if not uses:return []
    ledger={k:[] for k in uses}
    for t,rel,_,_ in reviews(before(old,s)):
        for n,e in enumerate(rel["events"],1):
            if e["child"] in ledger:ledger[e["child"]].append([t,n,e["lane"],e["source"]])
    past={}
    with ZipFile(f) as z:
        for t in old["blocks"]:
            log,_=member(z,receipt,f"{s}/shared-P{t:02d}.trace.json.gz")
            proofs(log,t,ledger);past[t]=log["relations"][str(t)]["events"]
        cp,h=member(z,receipt,f"{s}/shared-P{p['boundary']:02d}.checkpoint.json.gz")
    need(cp["state_digest"]==frame["entry_state"]==state and h==frame["entry_checkpoint_sha256"],"wrong historical seam")
    snap=cp["final_checkpoint"];A,D,E=inventory(snap);env=L.tool_terms(snap,snap["online_theory"]["teids"])
    out=[]
    for child,links in uses.items():
        rows=[]
        for a,h in links:
            t=h["period"];i=h["ordinal"];k=a["child"];event=past[t][i-1]
            need(a["birth_review"]==t and a["birth_relation_ordinal"]<i
                 and [j for j,g in enumerate(event["parents"]) if g==k]==h["indices"]
                 and (event["child"],event["source"],event["lane"])==(child,h["source"],h["lane"]),
                 "same-review predecessor identity failure")
            rows.append({"anchor":k,"entry_pool_of_anchor":a["terminal_pool"],"period":t,"ordinal":i,
                         "slot_indices":h["indices"],"lane":event["lane"],"source":event["source"]})
        need(L.opens(equation(child),env) and ledger[child],"historical direct child proof failure")
        out.append({"child":child,"links":rows,"all_previous_exact_key_proof_events":ledger[child],
                    "entry_pool":tracked_output(child,A,D),"in_extractor":child in E,
                    "sole_exact_proof_at_entry":len(ledger[child])==1})
    return out


def assess(p,s,row,pack,receipt):
    need(s in p["seeds"] and row["seed"]==s and receipt["seeds"]==[s] and row["verified_end"]==p["periods"]
         and [x["period"] for x in row["verified_replays"]]==p["blocks"],"unverified review history")
    prior=inherited(p,s);f=pack/receipt["name"]
    need(f.stat().st_size==receipt["bytes"] and checksum(f)==receipt["sha256"],"bad native archive")
    checked=row["detached"]["scope"]["proved_exact_native_feedback_rows"]==row["detached"]["scope"]["native_successful_feedback_rows"]
    for a in prior:
        a.update(direct_proof_slots=[],successful_application_records=[],paths=[],repeat_proofs=[])
    if prior:
        with ZipFile(f) as z:
            for t in p["blocks"]:
                x,_=member(z,receipt,f"{s}/shared-P{t:02d}.trace.json.gz")
                cy=x["audit"][str(t)]["cycle"];ev=x["relations"][str(t)]["events"]
                prev=set(cy["carried_in_keys"]);columns={kpair(e) for g in ("red","bal") for e in x["calls"][str(t)]["context"][g]}
                active=set(cy["active_out_keys"]);dormant=set(cy["dormant_out_keys"])
                for a in prior:
                    k=a["child"]
                    need((k in prev)==((a["paths"][-1]["pool"] if a["paths"] else a["entry_pool"])=="active"),
                         "wrong earlier child carry status")
                    a["paths"].append({"period":t,"carried":k in prev,"admitted":k in columns,
                                      "pool":tracked_output(k,active,dormant)})
                    for i,e in enumerate(ev,1):
                        if e["child"]==k:a["repeat_proofs"].append([t,i,e["lane"],e["source"]])
                        for j,g in enumerate(e["parents"]):
                            if g==k:a["direct_proof_slots"].append({"period":t,"ordinal":i,"index":j,"event":e})
                    fb=x["law_provenance"]
                    for group in fb["feedback"].values():
                        for v in group:
                            snap=fb["snapshots"][str(v["snapshot_idx"])]
                            indices=[i for i,step in enumerate(v["trace"]) if raw(snap["laws"][step["law_idx"]])==k]
                            if indices:
                                need(k in prev,"inactive exact descendant in application")
                                a["successful_application_records"].append({"period":v["period"],"steps":indices,
                                      "resolution":v["resolution_kind"],"trace_sha256":digest(v),"entire_feedback_tape_reproved":checked})
    counts=Counter(direct_birth_child_keys=len(prior),entry_active=sum(a["entry_pool"]=="active" for a in prior),
                   sole_exact_proof_at_entry=sum(a["sole_exact_proof_at_entry"] for a in prior),
                   active_at_end=sum(a["paths"][-1]["pool"]=="active" for a in prior),
                   active_with_nonactive_anchor_at_entry=sum(a["entry_pool"]=="active" and any(
                       r["entry_pool_of_anchor"]!="active" for r in a["links"]) for a in prior),
                   new_proof_slots=sum(len(a["direct_proof_slots"]) for a in prior),
                   successful_application_records=sum(len(a["successful_application_records"]) for a in prior),
                   repeat_proof_events=sum(len(a["repeat_proofs"]) for a in prior))
    return {"seed":s,"counts":dict(counts),"birth_children":prior}


def run(p,reports,pack,out,subset):
    if out.exists():raise ValueError("preserve original diagnostic")
    rows=[];c=Counter()
    need(subset is None or subset in p["seeds"],"out of scope")
    for s in p["seeds"] if subset is None else [subset]:
        report=json.loads((reports/f"{s}.json").read_bytes())
        need(report["status"]=="PASSED" and report["cohort"]==p["cohort"] and len(report["lineages"])==1,"unverified raw inputs")
        receipt=json.loads((pack/f"{s}.json").read_bytes())
        q=assess(p,s,report["lineages"][0],pack,receipt)
        rows.append(q);c.update(q["counts"])
        print(s,q["counts"],flush=True)
    write(out,{"cohort":p["cohort"],"status":"SECONDARY_EXACT_KEYS_ONLY","complete":subset is None,
               "counts":dict(c),"lineages":rows})


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort")
    for key in ("reports","pack","output"):a.add_argument(key,type=Path)
    a.add_argument("--subset",type=int)
    n=a.parse_args();run(plan_for(n.cohort),n.reports,n.pack,n.output,n.subset)
