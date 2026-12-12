"""Replay only an actual new native block; separately test elementary operation certificates."""
import argparse,json,os,sys
from collections import Counter
from pathlib import Path
from time import process_time
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from . import index
from .assay import inspect
from .audit import checked
from .checks import audit
from .run import plan_for


def verify(c,dest,out,s):
    p=plan_for(c);need(s in p["seeds"] and not out.exists(),"unexpected repeated report")
    source,h,cp,trace,proof=checked(dest,p,s);start=process_time()
    record=inspect(p,source["final_checkpoint"],cp["final_checkpoint"],trace,index.read(p,s))
    r={"seed":s,"end_state_digest":cp["state_digest"],"initial_checkpoint_sha256":h,"verified_replays":[proof],
       "acquisition":trace["acquisition"],"maxrss_process_kib":trace["maxrss_process_kib"],"verified_end":p["periods"],
       "detached":record,"plan_digest":digest(p)}
    audit(p,r);r["verifier_assay_cpu_s"]=process_time()-start
    q={"cohort":c,"status":"PASSED","complete":False,"H1_status":"PARTIAL","lineages":[r],
       "completed_native_replay_cpu_s":proof["cpu_s"]}
    out.parent.mkdir(parents=True,exist_ok=True);write(out,q)
    print(s,cp["state_digest"],record["counts"],flush=True)


def summary(p,rows):
    need([r["seed"] for r in rows]==p["seeds"],"incomplete new horizon")
    total=Counter();worlds=[];active=[]
    for x in rows:
        s=x["seed"];d=x["detached"]
        need(x["initial_checkpoint_sha256"]==p["source_sha256"][str(s)] and x["verified_end"]==p["periods"]
             and x["plan_digest"]==digest(p) and [a["period"] for a in x["verified_replays"]]==p["blocks"]
             and x["verified_replays"][-1]["actual_state"]==x["end_state_digest"],"changed proof horizon or input")
        if audit(p,x):worlds.append(s)
        if d["counts"]["separated_active"]:active.append(s)
        total.update(d["counts"])
    status="PILOT_ONLY" if p["cohort"]=="pilot" else ("SUPPORTED" if len(worlds)>=p["positive_worlds_min"] else "NOT_SUPPORTED")
    return {"cohort":p["cohort"],"status":"PASSED","H1_status":status,"complete":True,"counts":dict(total),
            "worlds_with_separation":worlds,"worlds_with_active_separation":active,"lineages":rows}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path)
    a.add_argument("out",type=Path);a.add_argument("seed",type=int);x=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("frozen execution")
    verify(x.cohort,x.source,x.out,x.seed)
