"""Seal every blind dictionary and all matching future calculations before receiving new evidence."""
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
from .decoder import decode
from .forecaster import matrix
from .cross import proof,matching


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
    # The decoder is never given the actual list of opaque entity IDs.
    v,d=decode(active,n,p["symbolic_limits"][1])
    u,o=decode(set(sr),n,p["symbolic_limits"][1])
    need(v==proof(active,n,d)[0] and u==proof(set(sr),n,o)[0],"different blind interpretations")
    # No implementation, output key or hidden DAG is used for prediction.
    rows=before["app_cache"]
    m=matrix(names,rows,v,d["direct"],p["ground_limits"][1])
    matching(names,rows,v,d["direct"],m)
    row={"seed":s,"period":p["boundary"],"checkpoint":h,"known_digest":digest([proofs,old["extra_observations"]]),
         "known":len(proofs.keys()|old["extra_observations"].keys()),"online":sr,"active_red":red,"balanced":bal,
         "origins":{k:proofs[k] for k in sorted(active)},"tool_eids":names,"watch":{},
         "decoder":d,"online_decoder":o,"matrix":m,"seal":digest([d,o,m])}
    return json.loads(json.dumps(row))


def readback(p,row):
    s=row["seed"];on=set(row["online"]);red=set(row["active_red"]);bal=set(row["balanced"])
    need(s in p["seeds"] and row["period"]==p["boundary"] and row["checkpoint"]==p["source_sha256"][str(s)]
         and len(on)==len(row["online"]) and on<=red and not red&bal and len(bal)==len(row["balanced"])
         and len(red)==len(row["active_red"]) and not row["watch"] and row["origins"].keys()==red|bal
         and all(0<v[0]<=p["boundary"] for v in row["origins"].values()),"invalid initial inventory")
    d,o,m=row["decoder"],row["online_decoder"],row["matrix"]
    need(len(row["tool_eids"])==d["alphabet"]==o["alphabet"] and m["root_count"]==len(m["forecasts"])
         and d["input_digest"]==digest(sorted(red|bal)) and o["input_digest"]==digest(sorted(on))
         and m["table_digest"]==digest(m["forecasts"]) and row["seal"]==digest([d,o,m]),"different earlier prediction")
    return True


def sealed_bank(p):
    q=path(p);z=json.loads(q.read_bytes())
    need(z["parent"]==BASE and z["cohort"]==p["cohort"] and z["plan"]==digest(p)
         and z["result_digest"]==digest(z["results"]) and [r["seed"] for r in z["results"]]==p["seeds"],"inventory drift")
    for row in z["results"]:readback(p,row)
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
    z={"parent":BASE,"cohort":c,"plan":digest(p),"result_digest":digest(results),"results":results,"assessment_cpu_s":total}
    write(f,z);need(z==sealed_bank(p),"inventory readback error")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("unopened",type=Path);a.add_argument("--pilot",action="store_true");x=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("wrong runtime")
    before("pilot" if x.pilot else "confirmatory",x.unopened)
