"""python3.13 -B -m fkc053.run <pilot|confirmatory> <fresh-output-directory> [seeds...]"""
import argparse,json,os,sys,resource
from hashlib import sha256
from pathlib import Path
from fkc046.run import config,elapsed
from fkc047.observe import digest
from fkc047.run import save
from fkc049.run import Recorder,check_archive
from protomind_core.core import ProtoMindCore
from .live import Live,native_taps
from .policy import Scheduled

ROOT=Path(__file__).resolve().parent
def plan_for(cohort):
    plan=json.loads((ROOT/"registry"/(cohort.upper()+".json")).read_bytes())
    if plan["review_stride"]!=4: raise ValueError("schedule must coincide with native refresh")
    for n,h in plan.get("code_sha256",{}).items():
        if sha256((ROOT.parent/n).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=h: raise ValueError("changed locked code: "+n)
    return plan

def one(core,ident,plan,arm,end,prior=None):
    rows={};rec=Recorder(core,plan,arm,ident["seed"])
    side=Live(core,prior); rec.setup={"pre":digest(core.checkpoint()),"delta":{},"side_pre":digest(side.checkpoint())}
    core.revise_knowledge_state=Scheduled(core,core.revise_knowledge_state,side,arm=="relational",plan,rows.__setitem__)
    with native_taps(side.birth,side.change):
        record=rec.series(end,ident)
    record.update(relations=rows,side_checkpoint=side.checkpoint(),maxrss_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return record

def run(cohort,dest,seed):
    plan=plan_for(cohort)
    if sys.version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0": raise RuntimeError("use PYTHONHASHSEED=0 and Python 3.13")
    if seed not in plan["seeds"]: raise ValueError("unregistered seed")
    root=dest/str(seed); root.mkdir(parents=True,exist_ok=True)
    ident={"cohort":cohort,"seed":seed,"plan_digest":digest(plan)}
    f=root/"prefix.json.gz"
    pr=check_archive(f,{**ident,"arm":"prefix"},plan["boundary"])
    if pr is None:
        core=ProtoMindCore(config(plan,seed,"ERE"))
        pr=one(core,ident,plan,"prefix",plan["boundary"]);save(f,pr)
    for arm in ("native","relational"):
        f=root/(arm+".json.gz")
        if check_archive(f,{**ident,"arm":arm},plan["periods"]) is not None: continue
        core=ProtoMindCore.from_checkpoint(pr["final_checkpoint"])
        if core.state_digest()!=pr["state_digest"]: raise ValueError("restore failed")
        result=one(core,ident,plan,arm,plan["periods"],pr["side_checkpoint"])
        save(f,result)
        print(seed,arm,[(p,len(x["events"]),len(x["visits"]),len(x["waves"])) for p,x in result["relations"].items()],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cohort",choices=("pilot","confirmatory"));p.add_argument("output",type=Path);p.add_argument("seeds",type=int,nargs="*");a=p.parse_args()
    for s in a.seeds or plan_for(a.cohort)["seeds"]: run(a.cohort,a.output,s)

