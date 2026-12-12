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

FRAMES={"pilot":([54001,54007],320),"confirmatory":([54101,54113,54121,54133,54139,54151],360)}


def plan_for(cohort):
    if cohort not in FRAMES:raise ValueError("unknown phase")
    p=json.loads((ROOT/"registry"/(cohort.upper()+".json")).read_bytes());b=p["boundary"]
    if (p["cohort"]!=cohort or p["parent"]!=BASE or (p["seeds"],b)!=FRAMES[cohort]
            or p["blocks"]!=[b+4] or p["periods"]!=b+4 or p["review_stride"]!=4 or p["fork_period"] or p["probe_periods"]
            or p["visits"]!=96 or p["allocs_per_period"]!=22500 or p["positive_worlds_min"]!=2
            or p["symbolic_limits"]!=[25000,100000] or p["ground_limits"]!=[3000,20000]
            or set(p["prior_index_sha256"])!=set(map(str,p["seeds"])) or set(p["source_sha256"])!=set(map(str,p["seeds"]))):
        raise ValueError("unexpected operational or evaluator limits")
    if any(p.get(k)!=v for k,v in {'slots': 'all', 'onset_min': 2, 'grammar': 'all_ordered_trees_zero_or_one_occurrence', 'episode_actions': 9, 'room_leaves': 4, 'full_leaves': 5, 'comparison_budget': 4500, 'unresolved': 'charge_each_distinct_residual', 'contribution': 'omit_each_history', 'birth': 'earliest_stored_tree_with_prefix_receipts'}.items()):raise ValueError("operational coverage changed")
    if cohort=="confirmatory":
        if p["status"]!="PREREGISTERED_CONFIRMATORY" or not p["code_sha256"] or set(p["seeds"])&set(plan_for("pilot")["seeds"]):
            raise ValueError("unlocked or overlapping cohort")
        for name,h in p["code_sha256"].items():
            if sha256((ROOT.parent/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=h:
                raise ValueError("registered method changed: "+name)
    return p


def identity(p,s,sha):
    return {"cohort":p["cohort"],"seed":s,"plan_digest":digest(p),"fkc090_checkpoint_sha256":sha}


def run(p,dest,s):
    if s not in p["seeds"]:raise ValueError("unregistered seed")
    if p["cohort"]=="confirmatory":
        f=ROOT/"registry"/"CONFIRMATORY.json"
        if subprocess.check_output(["git","show","HEAD:fkc091/registry/CONFIRMATORY.json"],cwd=ROOT.parent)!=f.read_bytes():
            raise ValueError("registration was not committed before mature execution")
    from .future import require_bank
    require_bank(p,s)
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
