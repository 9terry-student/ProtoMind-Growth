"""Authenticate the new review, retain all native outcomes and use the registered comparison."""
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
    print(s,cp["state_digest"],record["proper_categories"],flush=True)


def adjudicate(records,min_worlds):
    win=[r["seed"] for r in records if r["scores"]["H1"]]
    return win,"SUPPORTED" if len(win)>=min_worlds else "NOT_SUPPORTED"


def summary(p,rows):
    bank=sealed_bank(p)
    need([r["seed"] for r in rows]==p["seeds"],"incomplete new horizon")
    total=Counter();proper=Counter();truth=Counter();figures=[]
    for x,r in zip(rows,bank["results"],strict=True):
        s=x["seed"];f=x["future"]
        need(x["initial_checkpoint_sha256"]==p["source_sha256"][str(s)] and x["verified_end"]==p["periods"]
             and x["plan_digest"]==digest(p) and [q["period"] for q in x["verified_replays"]]==p["blocks"]
             and x["verified_replays"][-1]["actual_state"]==x["end_state_digest"]
             and s==r["seed"]==f["seed"] and x["forecast_digest"]==digest(r),"changed horizon or targets")
        exact=Counter();seen=set();witness=[]
        for idx,v in enumerate(f["cases"]):
            k=tuple(v["forms"])
            if v["proper_check"]!="PROPER" or k in seen:continue
            seen.add(k);witness.append(idx);exact[v["category"]]+=1
        need(witness==f["first_proper_indices"] and dict(exact)==f["proper_categories"] and
             exact["MOTIF_IDENTITY"]==f["motif_observed"] and exact["MOTIF_IDENTITY"]+exact["CONTROL_IDENTITY"]==f["forecast_observed"],
             "incorrect future combination count")
        total.update(f["counts"]);proper.update(exact);truth.update(r["truth"])
        figures.append({"seed":s,"ever":len(r["known"]),"active":len(r["active"]),"candidates":len(r["rows"]),
                        "D":len(r["symbols"].get("D",{})),"E":len(r["symbols"].get("E",{})),
                        "scores":r["scores"],"truth":r["truth"],"unknown_factors":len(r["unknown_factors"]),
                        "future_proper":dict(exact),"future_unknown":len(f["factor_unknowns"])})
    win,status=adjudicate(bank["results"],p["positive_worlds_min"])
    return {"cohort":p["cohort"],"status":"PASSED","H1_status":"PILOT_ONLY" if p["cohort"]=="pilot" else status,
            "complete":True,"counts":dict(total),"matched_positive_lineages":win,"proper_categories":dict(proper),
            "prediction_table":bank["result_digest"],"candidate_outcomes":dict(truth),"by_world":figures,"lineages":rows}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path)
    a.add_argument("out",type=Path);a.add_argument("seed",type=int);x=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("frozen execution")
    verify(x.cohort,x.source,x.out,x.seed)
