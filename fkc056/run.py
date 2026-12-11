"""Continue exactly the same learner, logging full native constructor inputs write-only."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from fkc047.observe import digest,serial
from fkc049.run import Recorder
from fkc054.run import block
from fkc055.coverage import rebind
from fkc055.run import acquire
from .source import ROOT,BASE,operational,extend


class ArchiveInput(Recorder):
    def __init__(self,*args):
        super().__init__(*args)
        self.history = {}

    def expand(self,red,bal,**kw):
        t=self.core.completed_periods+1
        self.history[t]={"red":deepcopy(red),"bal":deepcopy(bal),"kw":serial(kw),
                         "tools":list(self.core.promoted_tool_eids)}
        return super().expand(red,bal,**kw)

    def record(self,*args):
        out=super().record(*args)
        out["constructor_inputs_exact"]=self.history
        return out


def plan_for(cohort):
    if cohort not in ("pilot","confirmatory"):
        raise ValueError("cohort is not registered")
    p=json.loads((ROOT/"registry"/(cohort.upper()+".json")).read_bytes())
    if (p["cohort"]!=cohort or p["parent"]!=BASE or p["review_stride"]!=4
       or sorted(set(p["blocks"]))!=p["blocks"] or p["blocks"][0]<=p["boundary"] or p["blocks"][-1]!=p["periods"]
       or not all(x%4==0 for x in [p["boundary"],*p["blocks"]]) or len(set(p["seeds"]))!=len(p["seeds"])):
        raise ValueError("invalid plan")
    if cohort=="confirmatory":
        if p["status"]!="PREREGISTERED_CONFIRMATORY" or not p["code_sha256"] or set(p["seeds"])&set(plan_for("pilot")["seeds"]):
            raise ValueError("unlocked or overlapping scope")
        for f,h in p["code_sha256"].items():
            if sha256((ROOT.parent/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=h:
                raise ValueError("changed preregistered source: "+f)
    return p


def run(cohort,root,seed):
    p=plan_for(cohort)
    if seed not in p["seeds"]:
        raise ValueError("unregistered seed")
    cp,h=operational(p,seed)
    previous=extend(cp,p)
    ident={"cohort":cohort,"seed":seed,"plan_digest":digest(p),"fkc055_checkpoint_sha256":h}
    root=root/str(seed);root.mkdir(parents=True,exist_ok=True)
    step=rebind(block,acquire=rebind(acquire,Recorder=ArchiveInput))
    for t in p["blocks"]:
        previous=step(root,ident,p,"shared",previous,t)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cohort",choices=("pilot","confirmatory"))
    p.add_argument("output",type=Path);p.add_argument("seeds",nargs="*",type=int);a=p.parse_args()
    if sys.version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0":
        raise RuntimeError("use Python 3.13 with PYTHONHASHSEED=0")
    for s in a.seeds or plan_for(a.cohort)["seeds"]:
        run(a.cohort,a.output,s)
