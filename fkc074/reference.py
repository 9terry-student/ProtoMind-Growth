"""Historical role sensitivity and contextual denominator from the actual raw theorem map.

This checksum-bound audit reads no future claims into the learner. It is descriptive,
without randomization or matched-age inference. It never changes the H1 decision.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile
from fkc047.observe import digest
from fkc053.verify import need,kpair,raw
from fkc054.run import checksum
from fkc058.run import write
from .bank import checked_frame,inventory
from .run import plan_for
from .source import ROOT,member,previous


def links(day,t):
    call=day["calls"][str(t)]
    for k,item in call["raw"].items():
        need(raw(item)==k,"unexpected raw proof key")
        for i,pair in enumerate(item.get("parent_laws",[])):
            yield k,i,kpair(pair)


def scope(p,s,report,pack,receipt):
    frame=checked_frame(p,s);old,f,r,state=previous(p,s)
    need(report["verified_end"]==p["periods"] and report["seed"]==s and report["initial_checkpoint_sha256"]==frame["entry_checkpoint_sha256"]
         and receipt["seeds"]==[s] and [x["period"] for x in report["verified_replays"]]==p["blocks"],"unverified role denominator")
    anchors={a["child"]:a for a in frame["anchors"]}
    prescribed=sorted((e["period"],e["child"],j,h) for h,a in anchors.items() for e in a["prior_explicit_uses"]
                      if e["lane"]=="expand" and e["same_review"] for j in e["indices"])
    with ZipFile(f) as z:
        seen=[]
        for t in old["blocks"]:
            day,_=member(z,r,f"{s}/shared-P{t:02d}.trace.json.gz")
            seen.extend((t,k,j,h) for k,j,h in links(day,t) if h in anchors and anchors[h]["birth_review"]==t)
        cp,h=member(z,r,f"{s}/shared-P{p['boundary']:02d}.checkpoint.json.gz")
    need(sorted(seen)==prescribed and h==frame["entry_checkpoint_sha256"] and cp["state_digest"]==state,
         "base role sensitivity control failed")
    active=inventory(cp["final_checkpoint"])[0];eligible=active.copy()
    exact=[];ever=set();continuous=set();used=set();events=set();reviews=[];slots=0
    zip_path=pack/receipt["name"]
    need(checksum(zip_path)==receipt["sha256"] and zip_path.stat().st_size==receipt["bytes"],"changed original")
    with ZipFile(zip_path) as z:
        for t in p["blocks"]:
            day,_=member(z,receipt,f"{s}/shared-P{t:02d}.trace.json.gz")
            cy=day["audit"][str(t)]["cycle"];call=day["calls"][str(t)]
            carried=set(cy["carried_in_keys"]); admitted={kpair(a) for b in ("red","bal") for a in call["context"][b]}
            need(eligible<=carried and carried<=admitted,"expected carried active equations absent from actual constructor")
            local=set();freshly_used=set();proofs=set()
            for k,j,h in links(day,t):
                if h in anchors:exact.append((t,k,j,h))
                if h in carried:
                    used.add(h);events.add((t,k));local.add(h);proofs.add(k);slots+=1
                if h in eligible:
                    freshly_used.add(h);continuous.add(h)
                if h in active:ever.add(h)
            reviews.append({"period":t,"carried":len(carried),"carried_used":len(local),"proofs_with_carried_key":len(proofs),
                            "entry_continuous_active_inputs":len(eligible),"entry_continuous_used":len(freshly_used),
                            "expansions":len(call["raw"])})
            eligible.intersection_update(cy["active_out_keys"])
    reported=sorted((a["period"],a["child"],a["slot"]["role"],a["anchor"])
                    for a in report["detached"]["anchor_premise_slots"] if a["ordered_proof"]["lane"]=="expand")
    need(sorted(exact)==reported and len(exact)==report["detached"]["scope"]["anchor_premise_slots_expand"],
         "independent actual-parent index disagreement")
    c=Counter(entry_active=len(active),entry_active_later_expansion_parents=len(ever),
              continuously_active_to_use_entry_parents=len(continuous),distinct_any_carried_parents=len(used),
              proof_events_with_a_carried_parent=len(events),carried_slots=slots,
              historical_birth_expansion_anchor_slots=len(seen),new_cross_review_expansion_anchor_slots=len(exact))
    return {"seed":s,"counts":dict(c),"review_denominators":reviews,"prior_detected":sorted(seen),
            "new_detected":sorted(exact),"entry_parents_used_before_gap_sha256":digest(sorted(continuous))}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("reports",type=Path)
    a.add_argument("pack",type=Path);a.add_argument("output",type=Path);a.add_argument("--subset",type=int)
    x=a.parse_args();p=plan_for(x.cohort);c=Counter();rows=[]
    need(x.subset is None or x.subset in p["seeds"],"scope")
    for s in p["seeds"] if x.subset is None else [x.subset]:
        doc=json.loads((x.reports/f"{s}.json").read_bytes());receipt=json.loads((x.pack/f"{s}.json").read_bytes())
        need(doc["status"]=="PASSED" and doc["cohort"]==x.cohort and len(doc["lineages"])==1,"wrong proof output")
        q=scope(p,s,doc["lineages"][0],x.pack,receipt);rows.append(q);c.update(q["counts"]);print(s,q["counts"],flush=True)
    write(x.output,{"cohort":x.cohort,"complete":x.subset is None,"counts":dict(c),"lineages":rows,
                    "status":"RAW_PARENT_ROLE_CROSSCHECK_ONLY"})
