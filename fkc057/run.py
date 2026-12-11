"""Real autonomous continuation; detached donor laws never enter this module."""
import argparse,json,os,sys
from hashlib import sha256
from pathlib import Path

from fkc047.observe import digest
from fkc054.run import block
from fkc055.coverage import rebind
from fkc055.run import acquire
from fkc056.run import ArchiveInput
from .review import Repaired
from .source import BASE,ROOT,operational,extend


def plan_for(cohort):
    if cohort not in ("pilot","confirmatory"):raise ValueError("unknown cohort")
    p=json.loads((ROOT/"registry"/(cohort.upper()+".json")).read_bytes())
    seeds=set(p["seeds"])
    if (p["cohort"]!=cohort or p["parent"]!=BASE or p["review_stride"]!=4 or len(seeds)!=len(p["seeds"])
            or set(map(int,p["anchor"]))!=seeds or set(map(int,p["donor"]))!=seeds or set(p["donor"].values())!=seeds
            or any(int(r)==s for r,s in p["donor"].items()) or p["blocks"]!=sorted(set(p["blocks"]))
            or p["blocks"][-1]!=p["periods"] or p["blocks"][0]<=max(p["anchor"].values())
            or any(n%4 for n in [*p["anchor"].values(),*p["blocks"]])):
        raise ValueError("misconfigured preregistration")
    if cohort=="confirmatory":
        if p["status"]!="PREREGISTERED_CONFIRMATORY" or not p["code_sha256"] or seeds&set(plan_for("pilot")["seeds"]):
            raise ValueError("unlocked or overlapping cohorts")
        for x,h in p["code_sha256"].items():
            if sha256((ROOT.parent/x).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=h:
                raise ValueError("changed registered code: "+x)
    return p


def run(cohort,folder,seed):
    p=plan_for(cohort)
    if seed not in p["seeds"]:raise ValueError("unregistered seed")
    cp,h=operational(p,seed); previous=extend(cp,p)
    ident={"cohort":cohort,"seed":seed,"plan_digest":digest(p),"fkc056_checkpoint_sha256":h}
    root=folder/str(seed);root.mkdir(parents=True,exist_ok=True)
    execute=rebind(block,acquire=rebind(acquire,SharedScheduled=Repaired,Recorder=ArchiveInput))
    for end in p["blocks"]:
        previous=execute(root,ident,p,"shared",previous,end)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=("pilot","confirmatory"))
    a.add_argument("directory",type=Path);a.add_argument("seeds",nargs="*",type=int);p=a.parse_args()
    if sys.version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0":
        raise RuntimeError("Python 3.13 and PYTHONHASHSEED=0 required")
    for seed in p.seeds or plan_for(p.cohort)["seeds"]:run(p.cohort,p.directory,seed)
