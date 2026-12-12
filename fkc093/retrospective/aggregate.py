"""Preserve *all* registered seeds, censor one scorer failure, do not silently coerce it to a pass."""
from pathlib import Path
import sys,json
from hashlib import sha256
from collections import Counter
from fkc046.run import blob
from fkc053.verify import need
from ..source import ROOT,ARMS,plan_for
from ..archive import put_atomic,proof_zip
from ..collect import collect_decisions
from .supplement import S,C,TRIAL_ROOT,proof

def aggregate(home):
    p=plan_for(C)
    rows=[];out=ROOT/"results";archives=[]
    for s in p["seeds"]:
        path=TRIAL_ROOT/"92143_supplement.json" if s==S else home/(C+"-reports")/f"{s}.json"
        z=json.loads(path.read_bytes())
        status="LOCKED_SCORER_CENSORED" if s==S else "PASSED"
        need((z["seed"],z["cohort"],z["status"])==(s,C,status),"unexpected status")
        raw=home/(C+"-pack")/z["binding"]["name"];doc=raw.read_bytes()
        need(sha256(doc).hexdigest()==z["binding"]["sha256"],"raw binding")
        alt=proof(home) if s==S else proof_zip(home,C,s)
        put_atomic(out/raw.name,doc);put_atomic(out/alt.name,alt.read_bytes())
        archives.append({**z["binding"],"proof":alt.name,"proof_sha256":sha256(alt.read_bytes()).hexdigest(),
                         "proof_size":alt.stat().st_size,"score_status":status})
        rows.append(z)
    # The original helper rejects any partial series. Use it for descriptive counts on the printed
    # *passed only* subset. Recompute decisions explicitly over the full predeclared design below.
    accepted=[x for x in rows if x["status"]=="PASSED"]
    eligible=[x["seed"] for x in accepted]
    view=collect_decisions(dict(p,seeds=eligible),accepted)
    votes={k:[x["seed"]for x in rows if x["status"]=="PASSED" and x["outcome"]["votes"][k]]
           for k in view["votes"]}
    decisions={k:"SUPPORTED" if len(votes[k])>=p["minimum"] else "NOT_SUPPORTED" for k in ("H1","H2","H3")}
    need(votes==view["votes"] and decisions==view["decisions"] and len(eligible)==len(p["seeds"])-1 and
         sorted(eligible+[S])==p["seeds"] and p["minimum"]==2,"cohort drift")
    meta={"cohort":C,"complete":False,"status":"ONE_LOCKED_SCORE_CENSORED","all_trajectories_sealed":True,
          "all_new_period_replays_passed":True,"fixed_denominator":len(p["seeds"]),"minimum":p["minimum"],
          "fixed_seeds":p["seeds"],"eligible":eligible,"withheld":[S],"votes":votes,"decisions":decisions,
          "interpretation":"Only the five passing histories contribute registered votes or descriptive counts. Preserve sixth history in the denominator; its outcome field is supplementary and nonvoting.",
          "lineages":rows,"promotion":False,**{k:view[k]for k in ("trials","counts","input_comparisons")}}
    metrics=("cpu_s","period_cpu_s","wall_s","extra_allocations","extra_steps","extra_rows","extra_bank",
             "restores","checkpoint_bytes","inquiry_bytes","replay_cpu_s","replay_wall_s")
    resources={"native_verified_boundaries":[dict(x["terminal"]["I"],score_status=x["status"])for x in rows],
               "raw_bytes":sum(x["bytes"]for x in archives),"reproof_bytes":sum(x["proof_size"]for x in archives),
               "arm_totals":{m:{k:sum(x["cost"][m][k]for x in rows)for k in metrics}for m in ARMS},
               "peak_agent_kib":max(x["cost"][m]["peak_kib"]for x in rows for m in ARMS),
               "peak_replay_kib":max(x["cost"][m]["replay_kib"]for x in rows for m in ARMS),
               "assessment_cpu_s":sum(x["assessment"]["cpu_s"]for x in accepted),
               "supplement_cpu_s":next(x["assessment"]["cpu_s"]for x in rows if x["seed"]==S),
               "failed_assessment_wall_proxy_s":6.188798357,
               "scope":"All six new continuations, replays and supplemental work. Original 92143 assessor CPU unavailable after exception; wall handoff estimated from file timestamps, not exact. Excludes earlier history, packaging, IO and reporting."}
    for k,obj in (("archive_receipts",archives),("resource_and_scope",resources),("verification",meta)):
        put_atomic(out/(C+"_"+k+".json"),blob(obj)+b"\n")
    print(decisions,votes,flush=True)
if __name__=="__main__":aggregate(Path(sys.argv[1]))
