"""Aggregate independent histories without adjusting for missing opportunities."""
import json,argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from fkc046.run import blob
from fkc053.verify import need
from .source import ARMS,ROOT,plan_for
from .archive import put_atomic,proof_zip

def collect_decisions(p,rows):
    need([x["seed"]for x in rows]==p["seeds"] and all(x["status"]=="PASSED" and x["cohort"]==p["cohort"]for x in rows),
         "missing or duplicate history")
    m=p["minimum"];pilot=p["cohort"]=="pilot"
    flags={k:[x["seed"] for x in rows if x["outcome"]["votes"][k]] for k in rows[0]["outcome"]["votes"]}
    metrics=Counter();trial={"I":Counter(),"B":Counter()};alternate=Counter()
    for z in rows:
        o=z["outcome"];metrics.update(o["counts"]);alternate.update(o["alternate_counts"])
        for k in trial:trial[k].update(o["trials"][k])
        metrics["effective_later_changes"]+=sum(t["eligible"]for t in o["effects"])
        metrics["linked_rows"]+=len(o["linked_roles"])
        metrics["proposals_tested"]+=len({r["plan"]["proposal"]for r in o["approach"]["execution"]})
        metrics["linked_laws"]+=len(o["formations"])
        for x in o["formations"]:
            metrics["laws_marginal_as_group"]+=int(x["group_marginal"])
            if not x["single_marginal"]:continue
            metrics["H2_laws"]+=1
            metrics["H2_terminal_held"]+=int(x["terminal_held"])
            metrics["H2_followup_exposed"]+=int(x["period"]<p["periods"])
            metrics["H2_missing_elsewhere_to_tick"]+=int(x["controls_missing_to_tick"])
            metrics["H2_missing_elsewhere_to_end"]+=int(x["controls_missing_to_end"])
            metrics["H3_laws"]+=int(x["later_use"])
            metrics["H3_new_children"]+=len(x["ordered_use"])
            metrics["H3_online_rows"]+=len(x["online_use"])
    return {"votes":flags,"decisions":{k:("CALIBRATION_ONLY"if pilot else "SUPPORTED"if len(flags[k])>=m else "NOT_SUPPORTED")
                     for k in ("H1","H2","H3")},"counts":dict(metrics),"trials":{k:dict(v)for k,v in trial.items()},
                     "input_comparisons":dict(alternate),"promotion":False}

def collect(p,home):
    c=p["cohort"];folder=ROOT/"results";rows=[];archives=[];raw_size=replay_size=0
    if c=="pilot":
        x=json.loads((home/"controls.json").read_bytes())
        need(len(x["tamper_cases"])==15 and x["changed_prediction_rejected"],"control")
        put_atomic(folder/"controls.json",blob(x)+b"\n")
    for s in p["seeds"]:
        seal=json.loads((home/(c+"-pack")/f"{s}.json").read_bytes())
        z=json.loads((home/(c+"-reports")/f"{s}.json").read_bytes())
        original=home/(c+"-pack")/seal["name"]
        need(z["binding"]==seal and sha256(original.read_bytes()).hexdigest()==seal["sha256"],"raw binding")
        proof_zip(home,c,s);proof=home/f"FKC-093_{c}_{s}_reproof.zip"
        put_atomic(folder/original.name,original.read_bytes());put_atomic(folder/proof.name,proof.read_bytes())
        archives.append({**seal,"proof":proof.name,"proof_sha256":sha256(proof.read_bytes()).hexdigest(),
                         "proof_size":proof.stat().st_size})
        rows.append(z);raw_size+=original.stat().st_size;replay_size+=proof.stat().st_size
    report=collect_decisions(p,rows)
    resources={"native_verified_boundaries":[x["terminal"]["I"]for x in rows],"raw_bytes":raw_size,
               "reproof_bytes":replay_size,"arm_totals":{m:{k:sum(x["cost"][m][k]for x in rows)
               for k in ("cpu_s","period_cpu_s","wall_s","extra_allocations","extra_steps","extra_rows",
                         "extra_bank","restores","checkpoint_bytes","inquiry_bytes","replay_cpu_s","replay_wall_s")}for m in ARMS},
               "peak_agent_kib":max(x["cost"][m]["peak_kib"]for x in rows for m in ARMS),
               "peak_replay_kib":max(x["cost"][m]["replay_kib"]for x in rows for m in ARMS),
               "assessment_cpu_s":sum(x["assessment"]["cpu_s"]for x in rows),
               "scope":"Summed process time over new intervals and new verification only. Blind-control and ordinary experience budgets do not match all computation."}
    for k,item in (("archive_receipts",archives),("resource_and_scope",resources),
                 ("verification",{"cohort":c,"complete":True,"status":"PASSED",**report,"lineages":rows})):
        put_atomic(folder/(c+"_"+k+".json"),blob(item)+b"\n")
    print("DECISIONS",report["decisions"],report["votes"],flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path)
    x=a.parse_args();collect(plan_for(x.cohort),x.home)
