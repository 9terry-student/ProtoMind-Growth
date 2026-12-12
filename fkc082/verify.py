"""Bind the original interval to the independent analysis and adjudicate the registered result."""
import argparse,os,sys
from collections import Counter
from pathlib import Path
from time import process_time
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from . import index
from .audit import checked
from .future import require_bank,sealed_bank
from .observation import follow
from .checks import score
from .run import plan_for


def verify(c,dest,out,s):
    p=plan_for(c);need(s in p["seeds"] and not out.exists(),"unexpected repeated report")
    source,h,cp,trace,proof=checked(dest,p,s);start=process_time()
    rec=require_bank(p,s)
    record=follow(p,s,source["final_checkpoint"],cp["final_checkpoint"],trace,index.read(p,s),rec)
    r={"seed":s,"end_state_digest":cp["state_digest"],"initial_checkpoint_sha256":h,"verified_replays":[proof],
       "acquisition":trace["acquisition"],"maxrss_process_kib":trace["maxrss_process_kib"],"verified_end":p["periods"],
       "future":record,"plan_digest":digest(p),"verifier_assay_cpu_s":process_time()-start,"forecast_digest":digest(rec)}
    q={"cohort":c,"status":"PASSED","complete":False,"H1_status":"PARTIAL","lineages":[r],
       "completed_native_replay_cpu_s":proof["cpu_s"]}
    out.parent.mkdir(parents=True,exist_ok=True);write(out,q)
    print(s,cp["state_digest"],record["scores"]["counts"],flush=True)


def adjudicate(worlds,field,minimum):
    hit=[w["seed"] for w in worlds if w["scores"][field]]
    return hit,"SUPPORTED" if len(hit)>=minimum else "NOT_SUPPORTED"


def summary(p,rows):
    bank=sealed_bank(p);pilot=p["cohort"]=="pilot"
    detail=[];totals=Counter();census=Counter();events=Counter();pairs=Counter();worlds=[];keys=0
    need([r["seed"] for r in rows]==p["seeds"],"incomplete horizon")
    for x,r in zip(rows,bank["results"],strict=True):
        s=x["seed"];f=x["future"];worlds.append(f)
        need(x["initial_checkpoint_sha256"]==p["source_sha256"][str(s)] and x["verified_end"]==p["periods"]
             and x["plan_digest"]==digest(p) and [q["period"] for q in x["verified_replays"]]==p["blocks"]
             and x["verified_replays"][-1]["actual_state"]==x["end_state_digest"]
             and s==r["seed"]==f["seed"] and x["forecast_digest"]==digest(r),"different horizon or forecast")
        results=score(r,f["cases"],f["terminal"],f["balance"],f["fresh"],f["prior_terminal"])
        need(results==f["scores"] and digest(f["terminal"])==f["terminal_snapshot_digest"],"outcome drift")
        events.update(f["counts"]);census.update(r["inventory"]["counts"]);totals.update(results["counts"])
        pairs.update(results["distinct_pairs"]);keys+=len(results["qualifying_keys"])
        detail.append({"seed":s,"old":r["inventory"]["counts"],"outcomes":results["counts"],
                       "pairs":results["distinct_pairs"],"qualifying_keys":len(results["qualifying_keys"]),
                       "direct_without_credit":results["direct_without_credit"]})
    out={"cohort":p["cohort"],"status":"PASSED","complete":True,"new_review":dict(events),"old_inventory":dict(census),
         "counts":dict(totals),"pairs_by_history":dict(pairs),"keys_by_history":keys,
         "earlier_table":bank["result_digest"],"by_world":detail,"lineages":rows}
    for label,field in [("H1","open"),("H2","historical")]:
        hit,status=adjudicate(worlds,field,p["positive_worlds_min"])
        out[label+"_worlds"]=hit;out[label+"_status"]="PILOT_ONLY" if pilot else status
    return out


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path)
    a.add_argument("out",type=Path);a.add_argument("seed",type=int);x=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("frozen execution")
    verify(x.cohort,x.source,x.out,x.seed)
