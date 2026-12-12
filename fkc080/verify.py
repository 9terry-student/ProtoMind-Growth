"""Grade the complete registered historical scope and untouched observational interval."""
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
from .observation import follow,tabulate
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
    print(s,cp["state_digest"],record["observations"],flush=True)


def adjudicate(records,min_worlds,criterion):
    name={"H1":"active_families","H2":"all_spellings_families"}[criterion]
    win=[r["seed"] for r in records if r["scores"]["counts"][name]>0]
    return win,"SUPPORTED" if len(win)>=min_worlds else "NOT_SUPPORTED"


def summary(p,rows):
    bank=sealed_bank(p);pilot=p["cohort"]=="pilot"
    need([r["seed"] for r in rows]==p["seeds"],"incomplete new horizon")
    total=Counter();usage=Counter();base=Counter();controls=Counter();figures=[]
    for x,r in zip(rows,bank["results"],strict=True):
        s=x["seed"];f=x["future"]
        need(x["initial_checkpoint_sha256"]==p["source_sha256"][str(s)] and x["verified_end"]==p["periods"]
             and x["plan_digest"]==digest(p) and [q["period"] for q in x["verified_replays"]]==p["blocks"]
             and x["verified_replays"][-1]["actual_state"]==x["end_state_digest"]
             and s==r["seed"]==f["seed"] and x["forecast_digest"]==digest(r),"changed horizon or targets")
        need(tabulate(f,r)==f["observations"],"future count disagreement")
        base.update(r["scores"]["counts"]);controls.update(r["controls"])
        total.update(f["counts"]);usage.update(f["observations"])
        figures.append({"seed":s,"exposure":r["scores"]["counts"],"observations":f["observations"],
                        "unknown_matched":len(r["matches_on_previously_unresolved"]),"controls":r["controls"]})
    need(base["held_out"]==int(not pilot) and base["eligible"]==(1159 if pilot else 187),"exclusion or universe changed")
    out={"cohort":p["cohort"],"status":"PASSED","complete":True,"counts":dict(total),"scope":dict(base),
         "observations":dict(usage),"prediction_table":bank["result_digest"],"by_world":figures,"controls":dict(controls),"lineages":rows}
    for tag in ("H1","H2"):
        win,status=adjudicate(bank["results"],p["positive_worlds_min"],tag)
        out[tag+"_worlds"]=win;out[tag+"_status"]="PILOT_ONLY" if pilot else status
    return out


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path)
    a.add_argument("out",type=Path);a.add_argument("seed",type=int);x=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("frozen execution")
    verify(x.cohort,x.source,x.out,x.seed)
