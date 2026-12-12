"""Seal the entire one-use comparison language before any new acquisition."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from time import process_time
from fkc047.observe import digest
from fkc053.verify import need,raw
from fkc054.run import checksum
from fkc058.run import write
from . import index
from .source import ROOT,BASE,preserve_guard,operational
from .run import plan_for
from fkc053 import lambda_check as L
from fkc075.retrospective.lazy_sk import Machine
from fkc089.judge import meaning
from fkc089.decoder import compact
from .catalogue import catalogue,combine_catalogues,H
from .witness import validate_catalogue


def path(p):
    return ROOT/"results"/("pilot_access.json" if p["cohort"]=="pilot" else "prospective_access.json")


def committed(f):
    name=str(f.relative_to(ROOT.parent))
    return subprocess.check_output(["git","show","HEAD:"+name],cwd=ROOT.parent)==f.read_bytes()


def earlier(p,s):
    cp,h=operational(p,s);before=cp["final_checkpoint"]
    old=index.read(p,s);proofs=old["proofs"]
    snap=before["online_law_snapshot"];theory=before["online_theory"]
    sr=list(map(raw,snap["laws"]));bal=list(map(raw,theory["active_bal"]));red=list(map(raw,theory["active_red"]))
    need(snap["period"]==p["boundary"]==old["boundary"] and snap["tool_eids"]==theory["teids"]
         and len(set(sr))==len(sr) and set(sr)<=set(red) and len(set(red+bal))==len(red)+len(bal)
         and set(red+bal)<=proofs.keys(),"incomplete pool")
    names=list(snap["tool_eids"]);n=len(names);active=set(red+bal)
    need(n>0 and len(set(names))==n and min(names)>=2,"not a promoted alphabet")
    need(before["actions"]==[0,1]+names and before["config"]["horizon"]==2*H-1,"changed native grammar")
    need(len(before["promoted_meta"])==n,"extra promoted metadata")
    values=L.tool_terms(before,names);machine=Machine(before,names)
    dates=[]
    for i,eid in enumerate(names):
        z=before["promoted_meta"][i]
        need(z["tool_idx"]==i and z["eid"]==eid and 0<z["period_added"]<=p["boundary"] and
             meaning(before["id_key"][eid])==machine.normal(i,budget=p["symbolic_limits"][0])==values[i],
             "unknown primitive history or meaning")
        dates.append(z["period_added"])
    data=catalogue(values);need(validate_catalogue(data),"bad enumeration")
    prior=sorted({compact(meaning(k)) for k in before["id_key"]})
    row={"seed":s,"period":p["boundary"],"checkpoint":h,"known_digest":digest([proofs,old["extra_observations"]]),
         "known":len(proofs.keys()|old["extra_observations"].keys()),"online":sr,"active_red":red,"balanced":bal,
         "origins":{k:proofs[k] for k in sorted(active)},"tool_eids":names,"watch":{},
         "catalogue":data,"seal":digest(data),"promotion":dates,"prior_ids":len(before["id_key"]),
         "prior_values":len(prior),"prior_sha256":digest(prior),"prefix":len(before["app_cache"])}
    return json.loads(json.dumps(row))


def readback(p,row):
    s=row["seed"];on=set(row["online"]);red=set(row["active_red"]);bal=set(row["balanced"])
    need(s in p["seeds"] and row["period"]==p["boundary"] and row["checkpoint"]==p["source_sha256"][str(s)]
         and len(on)==len(row["online"]) and on<=red and not red&bal and len(bal)==len(row["balanced"])
         and len(red)==len(row["active_red"]) and not row["watch"] and row["origins"].keys()==red|bal
         and all(0<v[0]<=p["boundary"] for v in row["origins"].values()),"invalid initial inventory")
    z=row["catalogue"];n=len(row["tool_eids"])
    need(row["seal"]==digest(z) and z["inventory"]==digest(z["parts"])
         and n==z["size"]==len(row["promotion"]) and row["prior_ids"]>=row["prior_values"]>0 and
         validate_catalogue(z),"different earlier comparison grammar")
    return True


def sealed_bank(p):
    q=path(p);z=json.loads(q.read_bytes())
    need(z["parent"]==BASE and z["cohort"]==p["cohort"] and z["plan"]==digest(p)
         and z["result_digest"]==digest(z["results"]) and [r["seed"] for r in z["results"]]==p["seeds"],"inventory drift")
    for row in z["results"]:readback(p,row)
    need(z["pooled"]==combine_catalogues([x["catalogue"] for x in z["results"]]),"changed pooled language")
    return z


def require_bank(p,s):
    if p["cohort"]=="confirmatory":need(committed(path(p)),"not committed before future")
    z=sealed_bank(p)
    rec,=(r for r in z["results"] if r["seed"]==s)
    return rec


def before(c,unopened):
    p=plan_for(c);f=path(p);preserve_guard();partial=unopened.with_name(c+"-forecast")
    need(not f.exists() and not unopened.exists() and not (ROOT/"results"/(c+"_verification.json")).exists(),"already opened")
    if c=="confirmatory":need(committed(ROOT/"registry"/"CONFIRMATORY.json"),"protocol uncommitted")
    partial.mkdir(exist_ok=True);results=[];total=0.
    for s in p["seeds"]:
        out=partial/f"{s}.json"
        if not out.exists():
            t=process_time();r=earlier(p,s);readback(p,r);cpu=process_time()-t
            write(out,{"row":r,"cpu":cpu,"digest":digest(r),"plan":digest(p)})
        item=json.loads(out.read_bytes());r=item["row"]
        need(item["digest"]==digest(r) and item["plan"]==digest(p) and r["seed"]==s,"changed partial table")
        results.append(r);total+=item["cpu"]
        print(s,r["known"],len(r["online"]),len(r["balanced"]),r["checkpoint"][:12],flush=True)
    need(not unopened.exists(),"observations started early")
    z={"parent":BASE,"cohort":c,"plan":digest(p),"result_digest":digest(results),"results":results,"assessment_cpu_s":total,
       "pooled":combine_catalogues([x["catalogue"] for x in results])}
    write(f,z);need(z==sealed_bank(p),"inventory readback error")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("unopened",type=Path);a.add_argument("--pilot",action="store_true");x=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("wrong runtime")
    before("pilot" if x.pilot else "confirmatory",x.unopened)
