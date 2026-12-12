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


def adjudicate(items,skip,minimum,endpoint):
    selected=[q["seed"] for q in items if q["seed"]!=skip and q["scores"][endpoint]]
    return selected,"SUPPORTED" if len(selected)>=minimum else "NOT_SUPPORTED"


def summary(p,rows):
    bank=sealed_bank(p);pilot=p["cohort"]=="pilot";answer=[];scope=Counter();total=Counter();semantic=Counter();worlds=[]
    need([r["seed"] for r in rows]==p["seeds"],"incomplete new horizon")
    for x,r in zip(rows,bank["results"],strict=True):
        s=x["seed"];f=x["future"];worlds.append(f);counts=f["counts"]
        need(x["initial_checkpoint_sha256"]==p["source_sha256"][str(s)] and x["verified_end"]==p["periods"]
             and x["plan_digest"]==digest(p) and [q["period"] for q in x["verified_replays"]]==p["blocks"]
             and x["verified_replays"][-1]["actual_state"]==x["end_state_digest"]
             and s==r["seed"]==f["seed"] and x["forecast_digest"]==digest(r),"different horizon or forecast")
        need(score(f["cases"],r)==f["scores"] and counts["newly_online"]==len(f["cases"])+counts["newly_online_previously_known"],"incorrect case score")
        need({k:u["role"] for k,u in f["watch"].items()}==r["watch"],"diagnostic coverage")
        sem=Counter(z["status"] for z in f["semantic_comparison"]["outcomes"].values())
        total.update(counts)
        if s!=p["diagnostic_seed"]:scope.update(f["scores"]["counts"]);semantic.update(sem)
        answer.append({"seed":s,"online":len(r["online"]),"balanced":len(r["balanced"]),
                       "outcomes":f["scores"]["counts"],"semantic":dict(sem),"diagnostic":s==p["diagnostic_seed"]})
    out={"cohort":p["cohort"],"status":"PASSED","complete":True,"counts":dict(total),"primary_cohort":dict(scope),
         "earlier_table":bank["result_digest"],"primary_semantics":dict(semantic),"by_world":answer,"lineages":rows}
    for tag,field in [("H1","open_keys"),("H2","ground_keys")]:
        win,status=adjudicate(worlds,p["diagnostic_seed"],p["positive_worlds_min"],field)
        out[tag+"_worlds"]=win;out[tag+"_status"]="PILOT_ONLY" if pilot else status
    return out


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("source",type=Path)
    a.add_argument("out",type=Path);a.add_argument("seed",type=int);x=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("frozen execution")
    verify(x.cohort,x.source,x.out,x.seed)
