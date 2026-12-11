"""Leave the unchanged learner running and atomically record its three real reviews."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from fkc047.observe import digest
from fkc054.run import block,checksum
from fkc055.coverage import rebind
from fkc055.run import acquire
from fkc055.source import extend
from fkc056.run import ArchiveInput
from fkc057.review import Repaired
from .source import BASE,ROOT,operational


def plan_for(cohort):
    if cohort not in ("pilot","confirmatory"):
        raise ValueError("unknown cohort")
    p=json.loads((ROOT/"registry"/(cohort.upper()+".json")).read_bytes())
    b=p["boundary"]
    if (p["cohort"]!=cohort or p["parent"]!=BASE or len(set(p["seeds"]))!=len(p["seeds"])
            or p["blocks"]!=list(range(b+4,b+13,4)) or p["periods"]!=b+12 or p["review_stride"]!=4
            or p["visits"]!=96 or p["allocs_per_period"]!=22500 or p["probe_periods"] or p["fork_period"]
            or p["positive_seed_min"]!=2 or p["old_same_min"]!=2 or p["forecast_cap_per_pair"]!=12):
        raise ValueError("unexpected native acquisition schedule")
    if cohort=="confirmatory":
        if (p["status"]!="PREREGISTERED_CONFIRMATORY" or not p["code_sha256"]
                or set(p["seeds"])&set(plan_for("pilot")["seeds"])):
            raise ValueError("unlocked or overlapping experiment")
        for f,h in p["code_sha256"].items():
            if sha256((ROOT.parent/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=h:
                raise ValueError("registered source has changed: "+f)
    return p


def run(p,root,s):
    if s not in p["seeds"]:
        raise ValueError("unregistered seed")
    bank=ROOT/"results"/f"{p['cohort']}_forecasts.json"
    if not bank.is_file() or (p['cohort']=='confirmatory' and checksum(bank)!=p.get('forecast_bank_sha256')):
        raise ValueError("forecast bank was not frozen before this native horizon")
    origin,h=operational(p,s)
    ident={"cohort":p["cohort"],"seed":s,"plan_digest":digest(p),"fkc069_checkpoint_sha256":h}
    folder=root/str(s);folder.mkdir(parents=True,exist_ok=True)
    go=rebind(block,acquire=rebind(acquire,SharedScheduled=Repaired,Recorder=ArchiveInput))
    q=extend(origin,p)
    for end in p["blocks"]:
        q=go(folder,ident,p,"shared",q,end)
    return q


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=("pilot","confirmatory"))
    a.add_argument("out",type=Path);a.add_argument("seeds",type=int,nargs="*");x=a.parse_args()
    if sys.version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0":
        a.error("Python 3.13 and PYTHONHASHSEED=0 required")
    p=plan_for(x.cohort)
    for s in x.seeds or p["seeds"]:
        run(p,x.out,s)
