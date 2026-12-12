"""Use the unchanged FKC-072 observer around the same native pure-S/K lifecycle."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from fkc047.observe import digest
from fkc055.source import extend
from fkc072.run import engine,Provenance
from .source import BASE,ROOT,operational

THRESHOLDS={"shared_abs":2,"erase_abs":3,"plotkin_lgg":2}


def plan_for(cohort):
    if cohort not in ("pilot","confirmatory"):raise ValueError("unknown cohort")
    f=ROOT/"registry"/(cohort.upper()+".json")
    p=json.loads(f.read_bytes()); b=p["boundary"]
    if (p["cohort"]!=cohort or p["parent"]!=BASE or len(set(p["seeds"]))!=len(p["seeds"])
            or p["blocks"]!=[b+4,b+8] or p["periods"]!=b+8 or p["review_stride"]!=4 or p["fork_period"] or p["probe_periods"]
            or p["allocs_per_period"]!=22500 or p["visits"]!=96 or p["positive_seed_min"]!=2
            or p["native_support_thresholds"]!=THRESHOLDS or p["native_support_policy"]!="historical"):
        raise ValueError("unexpected stage hypothesis or schedule")
    if cohort=="confirmatory":
        if (p["status"]!="PREREGISTERED_CONFIRMATORY" or not p["code_sha256"]
                or set(p["seeds"])&set(plan_for("pilot")["seeds"])):
            raise ValueError("unlocked or overlapping scope")
        for f,h in p["code_sha256"].items():
            if sha256((ROOT.parent/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=h:
                raise ValueError("registered source has changed: "+f)
    return p


def identity(p,s,sha):
    return {"cohort":p["cohort"],"seed":s,"plan_digest":digest(p),"fkc072_checkpoint_sha256":sha}


def run(p,dest,s):
    if s not in p["seeds"]:raise ValueError("unregistered seed")
    if p["cohort"]=="confirmatory":
        f=ROOT/"registry"/"CONFIRMATORY.json"
        if subprocess.check_output(["git","show","HEAD:fkc073/registry/CONFIRMATORY.json"],cwd=ROOT.parent)!=f.read_bytes():
            raise ValueError("registration was not committed before mature execution")
    origin,h=operational(p,s)
    ident=identity(p,s,h);q=extend(origin,p)
    d=dest/str(s);d.mkdir(parents=True,exist_ok=True)
    go=engine(Provenance)
    for end in p["blocks"]:
        q=go(d,ident,p,"shared",q,end)
    return q


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort");a.add_argument("out",type=Path)
    a.add_argument("seeds",nargs="*",type=int);x=a.parse_args()
    if sys.version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0":
        a.error("Python 3.13 and PYTHONHASHSEED=0 required")
    p=plan_for(x.cohort)
    for s in x.seeds or p["seeds"]:run(p,x.out,s)
