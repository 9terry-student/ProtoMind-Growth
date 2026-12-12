"""Materialize the compatibility table before opening any future observations."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from time import process_time
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from .checks import check_network,score
from .graph import network
from .source import ROOT,BASE,preserve_guard
from .run import plan_for


def path(p):
    return ROOT/"results"/("pilot_access.json" if p["cohort"]=="pilot" else "prospective_access.json")


def committed(f):
    name=str(f.relative_to(ROOT.parent))
    return subprocess.check_output(["git","show","HEAD:"+name],cwd=ROOT.parent)==f.read_bytes()


def sealed_bank(p):
    f=path(p);z=json.loads(f.read_bytes())
    need(z["parent"]==BASE and z["cohort"]==p["cohort"] and z["plan"]==digest(p)
         and z["result_digest"]==digest(z["results"]) and [r["seed"] for r in z["results"]]==p["seeds"],"exposure table altered")
    for r in z["results"]:
        need(r["period"]==p["boundary"] and r["checkpoint"]==p["source_sha256"][str(r["seed"])],"wrong earlier state")
        check_network(r)
        need(digest(r["scores"])==digest(score(r)),"changed matched statistics")
    return z


def require_bank(p,s):
    if p["cohort"]=="confirmatory":need(committed(path(p)),"not committed before future")
    z=sealed_bank(p)
    rec,=(r for r in z["results"] if r["seed"]==s)
    return rec


def before(c,unopened):
    p=plan_for(c);f=path(p);preserve_guard();partial=unopened.with_name(c+"-forecast")
    need(not f.exists() and not unopened.exists() and not (ROOT/"results"/(c+"_verification.json")).exists(),"future already opened")
    if c=="confirmatory":need(committed(ROOT/"registry"/"CONFIRMATORY.json"),"protocol uncommitted")
    partial.mkdir(exist_ok=True);results=[];total=0.
    for s in p["seeds"]:
        out=partial/f"{s}.json"
        if not out.exists():
            t=process_time();r=network(p,s);cpu=process_time()-t
            write(out,{"row":r,"cpu":cpu,"digest":digest(r),"plan":digest(p)})
        item=json.loads(out.read_bytes());r=item["row"]
        need(item["digest"]==digest(r) and item["plan"]==digest(p) and r["seed"]==s,"changed partial table")
        results.append(r);total+=item["cpu"];scores=r["scores"]["D_and_E_degree"]
        print(s,len(r["active"]),len(r["rows"]),scores["all_motif"],scores["all_control"],scores["cells"],scores["advantage_bounds"],round(item["cpu"],2),flush=True)
    need(not unopened.exists(),"observations started early")
    z={"parent":BASE,"cohort":c,"plan":digest(p),"result_digest":digest(results),"results":results,"assessment_cpu_s":total}
    write(f,z);need(z==sealed_bank(p),"forecast readback error")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("unopened",type=Path);a.add_argument("--pilot",action="store_true");x=a.parse_args()
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0" or sys.version_info[:2]!=(3,13):a.error("wrong runtime")
    before("pilot" if x.pilot else "confirmatory",x.unopened)
