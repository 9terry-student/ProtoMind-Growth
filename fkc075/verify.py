"""Seal the screen before interventions. Never replace a null by another child."""
import argparse,json,os,sys
from pathlib import Path
from time import process_time
from collections import Counter
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from .screen import execute
from .probe import test,criterion
from .run import plan_for


def verify(c,dest,out,s):
    p=plan_for(c);need(s in p["seeds"] and not out.exists(),"wrong or repeated seed report")
    path=dest.with_name(dest.name+"-screen")/f"{s}.json"
    path.parent.mkdir(parents=True,exist_ok=True);out.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():execute(c,dest,path,s)
    row=json.loads(path.read_bytes());start=process_time()
    study=test(dest,p,s,path)
    r={k:row[k] for k in ("seed","end_state_digest","initial_checkpoint_sha256","verified_replays","acquisition","maxrss_process_kib")}
    r.update(verified_end=p["periods"],detached=study,plan_digest=digest(p),
             verifier_assay_cpu_s=row["scope_cpu_s"]+process_time()-start)
    q={"cohort":c,"status":"PASSED","complete":False,"H1_status":"PARTIAL","lineages":[r],
       "completed_native_replay_cpu_s":sum(v["cpu_s"] for v in r["verified_replays"])}
    write(out,q);print(s,study["decision"],study["detached_cpu_s"],flush=True)


def summary(p,rows):
    need([r["seed"] for r in rows]==p["seeds"],"missing or changed lineage order")
    total=Counter();decisions=Counter();positive=[];selected=[]
    for r in rows:
        s=r["seed"];d=r["detached"];sel=d["screen"];runs=d["conditions"]
        need(r["plan_digest"]==digest(p) and r["verified_end"]==p["periods"] and r["initial_checkpoint_sha256"]==p["source_sha256"][str(s)]
             and [q["period"] for q in r["verified_replays"]]==p["blocks"] and r["verified_replays"][-1]["actual_state"]==r["end_state_digest"]
             and bool(runs)==(sel["chosen_ordinal"] is not None) and d["decision"]==criterion(runs)
             and d["H1"]==(d["decision"]=="TWO_LOCAL_DEPENDENCIES"),"incomplete assessment")
        decisions[d["decision"]]+=1;total.update(sel["counts"])
        if runs:selected.append(s)
        if d["H1"]:positive.append(s)
    h="PILOT_ONLY" if p["cohort"]=="pilot" else ("SUPPORTED" if len(positive)>=p["positive_seed_min"] else "NOT_SUPPORTED")
    return {"cohort":p["cohort"],"status":"PASSED","complete":True,"H1_status":h,"positive":positive,
            "preselected":selected,"decisions":dict(decisions),"counts":dict(total),"lineages":rows}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path)
    a.add_argument("out",type=Path);a.add_argument("seed",type=int);x=a.parse_args()
    if sys.version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0" or not __debug__:a.error("require Python 3.13, hash seed 0 and assertions")
    verify(x.cohort,x.source,x.out,x.seed)
