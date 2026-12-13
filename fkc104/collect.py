"""Aggregate independent histories without adjusting for missing opportunities."""
import json,argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from fkc046.run import blob
from fkc053.verify import need
from .source import ARMS,ROOT,plan_for
from .archive import put_atomic,logical
from .retention import physical,check_pair,results
from zipfile import ZipFile
from io import BytesIO

def collect_decisions(p,rows):
    need([x["seed"]for x in rows]==p["seeds"] and all(x["status"]=="PASSED" and x["cohort"]==p["cohort"]for x in rows),
         "missing or duplicate history")
    m=p["minimum"];pilot=p["cohort"]=="pilot"
    flags={k:[x["seed"] for x in rows if x["outcome"]["votes"][k]] for k in rows[0]["outcome"]["votes"]}
    thresholds={k:m for k in ("two_questions","prediction","steering","advantage","review","formation","use")}
    need(set(thresholds)==set(flags),"changed hypotheses")
    scores={};filters={};chosen={}
    for arm in ARMS:
        counts=Counter();screen=Counter();n=Counter()
        for r in rows:
            detail=r["outcome"]["details"][arm]
            counts.update(detail["metrics"]);screen.update(detail["screen"]);n.update(detail["selected"])
        scores[arm]=dict(counts);filters[arm]=dict(screen);chosen[arm]=dict(n)
    return {"votes":flags,"thresholds":thresholds,"decisions":{k:("CALIBRATION_ONLY"if pilot else
             "SUPPORTED"if len(flags[k])>=t else "NOT_SUPPORTED")for k,t in thresholds.items()},
             "counts":scores,"screen":filters,"selected":chosen,"promotion":False}

def pin(source,dest):
    dest.parent.mkdir(exist_ok=True,parents=True)
    if not source.exists():return check_pair(source,dest)
    if not dest.exists():dest.hardlink_to(source)
    need(sha256(source.read_bytes()).digest()==sha256(dest.read_bytes()).digest(),"sealed transfer mismatch")

def collect(p,home):
    c=p["cohort"];folder=results(c);rows=[];archives=[];raw_size=replay_size=0
    if c=="pilot":
        x=json.loads((home/"controls.json").read_bytes())
        need(len(x["tamper_cases"])==30 and x["changed_commitment_rejected"],"control")
        put_atomic(folder/"controls.json",blob(x)+b"\n")
    for s in p["seeds"]:
        seal=json.loads((home/(c+"-pack")/f"{s}.json").read_bytes())
        z=json.loads((home/(c+"-reports")/f"{s}.json").read_bytes())
        original=home/(c+"-pack")/seal["name"]
        need(z["binding"]==seal and sha256(physical(original)).hexdigest()==seal["sha256"],"raw binding")
        proof=home/f"FKC-104_{c}_{s}_reproof.zip"
        receipt=json.loads(proof.with_suffix(".json").read_bytes())
        for path,card,kind in ((original,seal,"raw"),(proof,receipt,"proof")):
            with ZipFile(BytesIO(logical(path,card,kind,c,s)))as container:
                need(all(sha256(container.read(k)).hexdigest()==h for k,h in card["members"].items()),"logical member")
                if kind=="proof":
                    need(container.read(f"{c}-reports/{s}.json")==blob(z)+b"\n","report seal")
        pin(original,folder/original.name);pin(proof,folder/proof.name)
        archives.append({**seal,"proof_receipt":receipt,"proof":proof.name,"proof_sha256":sha256(physical(proof)).hexdigest(),
                         "proof_size":len(physical(proof))})
        rows.append(z);raw_size+=len(physical(original));replay_size+=len(physical(proof))
    report=collect_decisions(p,rows)
    resources={"native_verified_boundaries":[x["terminal"]["A"]for x in rows],"research_witness":"A","all_verified_boundaries":[x["terminal"]for x in rows],"raw_bytes":raw_size,
               "reproof_bytes":replay_size,"arm_totals":{m:{k:sum(x["cost"][m][k]for x in rows)
               for k in ("cpu_s","period_cpu_s","wall_s","extra_allocations","extra_steps","extra_rows",
                         "extra_bank","restores","checkpoint_bytes","inquiry_bytes","replay_cpu_s","replay_wall_s")}for m in ARMS},
               "peak_agent_kib":max(x["cost"][m]["peak_kib"]for x in rows for m in ARMS),
               "peak_replay_kib":max(x["cost"][m]["replay_kib"]for x in rows for m in ARMS),
               "assessment_cpu_s":sum(x["assessment"]["cpu_s"]for x in rows),
               "scope":"Summed process time over new intervals and new verification only. Opportunity and nominal allocation budgets do not match all computation."}
    for k,item in (("archive_receipts",archives),("resource_and_scope",resources),
                 ("verification",{"cohort":c,"complete":True,"status":"PASSED",**report,"lineages":rows})):
        put_atomic(folder/(c+"_"+k+".json"),blob(item)+b"\n")
    print("DECISIONS",report["decisions"],report["votes"],flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("cohort");a.add_argument("home",type=Path)
    x=a.parse_args();collect(plan_for(x.cohort),x.home)
