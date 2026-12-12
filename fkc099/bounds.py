"""Descriptive bounds only. collect.py stays fixed, and cannot sign off an incomplete gate."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json,sys
from fkc046.run import blob
from fkc053.verify import need
from .source import ROOT,ARMS,plan_for
from .archive import proof_zip,put_atomic
from .supplement import supplement_zip

def supplemental_bounds(p,rows):
    limits=p["limits"]["cohort_thresholds"]
    need(len(rows)==6 and [r["seed"]for r in rows]==p["seeds"] and
         all(r["status"]==("PASSED" if r["seed"]!=92153 else "SUPPLEMENTAL_RECONCILED")
             and r["cohort"]=="confirmatory" and set(r["outcome"]["votes"])==set(limits)for r in rows),
         "all original/replay data and the one disclosed gap required")
    appendix=next(r for r in rows if r["seed"]==92153)
    need(appendix["locked_status"]=="INCOMPLETE" and
         json.loads((ROOT/"results/92153_supplement.json").read_bytes())==appendix["supplement"],
         "the first-check failure was not preserved")
    direct=[r for r in rows if r["status"]=="PASSED"]
    def status(which):
        flags={k:[r["seed"]for r in which if r["outcome"]["votes"][k]]for k in limits}
        def tally(topic):
            totals={}
            for a in ARMS:
                c=Counter()
                for r in which:c.update(r["outcome"]["details"][a][topic])
                totals[a]=dict(c)
            return totals
        return {"votes":flags,"counts":tally("metrics"),"screen":tally("screen"),
                "selected":tally("selected"),"summed_records":len(which)}
    original=status(direct)
    extra=status(rows)
    bounds={k:{"minimum":len(original["votes"][k]),"maximum":len(original["votes"][k])+1,
               "threshold":t,"conservative":"MET_EVEN_WITH_OMISSION"if len(original["votes"][k])>=t else
                ("UNREACHABLE_EVEN_WITH_EXTRA"if len(original["votes"][k])+1<t else "OPEN"),
               "with_separate_proof":len(extra["votes"][k])}for k,t in limits.items()}
    return {**original,"thresholds":limits,"decisions":{k:"INCOMPLETE"for k in limits},"denominator":6,
            "unresolved_locked_history":[92153],"bounds":bounds,"supplemental_descriptive":extra,
            "promotion":False,"note":"No primary gate is certified as complete; the descriptive six includes a separate proof."}

def collect(p,home):
    c=p["cohort"];folder=ROOT/"results";rows=[];archives=[];raw_size=replay_size=0
    if c=="pilot":
        x=json.loads((home/"controls.json").read_bytes())
        need(len(x["tamper_cases"])==30 and x["changed_prediction_rejected"],"control")
        put_atomic(folder/"controls.json",blob(x)+b"\n")
    for s in p["seeds"]:
        seal=json.loads((home/(c+"-pack")/f"{s}.json").read_bytes())
        z=json.loads((home/(c+"-reports")/f"{s}.json").read_bytes())
        original=home/(c+"-pack")/seal["name"]
        need(z["binding"]==seal and sha256(original.read_bytes()).hexdigest()==seal["sha256"],"raw binding")
        if s==92153:supplement_zip(home,c,s)
        else:proof_zip(home,c,s)
        proof=home/f"FKC-099_{c}_{s}_reproof.zip"
        put_atomic(folder/original.name,original.read_bytes());put_atomic(folder/proof.name,proof.read_bytes())
        archives.append({**seal,"proof":proof.name,"proof_sha256":sha256(proof.read_bytes()).hexdigest(),
                         "proof_size":proof.stat().st_size})
        rows.append(z);raw_size+=original.stat().st_size;replay_size+=proof.stat().st_size
    report=supplemental_bounds(p,rows)
    resources={"native_verified_boundaries":[x["terminal"]["A"]for x in rows],"research_witness":"A","all_verified_boundaries":[x["terminal"]for x in rows],"raw_bytes":raw_size,
               "reproof_bytes":replay_size,"arm_totals":{m:{k:sum(x["cost"][m][k]for x in rows)
               for k in ("cpu_s","period_cpu_s","wall_s","extra_allocations","extra_steps","extra_rows",
                         "extra_bank","restores","checkpoint_bytes","inquiry_bytes","replay_cpu_s","replay_wall_s")}for m in ARMS},
               "peak_agent_kib":max(x["cost"][m]["peak_kib"]for x in rows for m in ARMS),
               "peak_replay_kib":max(x["cost"][m]["replay_kib"]for x in rows for m in ARMS),
               "assessment_cpu_s":sum(x["assessment"]["cpu_s"]for x in rows),
               "scope":"Exact replay boundaries for all, 92153 separate optional classifier not an unqualified locked decision. Summed process time over new intervals and new verification only. Opportunity and nominal allocation budgets do not match all computation."}
    for k,item in (("archive_receipts",archives),("resource_and_scope",resources),
                 ("verification",{"cohort":c,"complete":False,"records_complete":True,"status":"INCOMPLETE",**report,"lineages":rows})):
        put_atomic(folder/(c+"_"+k+".json"),blob(item)+b"\n")
    print("DECISIONS",report["decisions"],report["votes"],flush=True)


if __name__=="__main__":collect(plan_for("confirmatory"),Path(sys.argv[1]))
