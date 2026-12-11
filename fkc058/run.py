"""Run real native continuations from matched valid pure-S/K checkpoints."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from fkc046.run import blob
from fkc047.observe import digest
from fkc054.run import block
from fkc055.coverage import rebind
from fkc055.run import acquire
from fkc055.source import extend
from fkc056.run import ArchiveInput
from fkc057.review import Repaired
from .intervene import ARMS,dictionary,install,withdraw
from .source import BASE,ROOT,compare,operational,receipts


def plan_for(cohort):
    if cohort not in ("pilot","confirmatory"):
        raise ValueError("unknown cohort")
    p=json.loads((ROOT/"registry"/(cohort.upper()+".json")).read_bytes())
    seeds=p["seeds"];ma=p["donor"];start=p["boundary"]
    if (p["cohort"]!=cohort or p["parent"]!=BASE or len(seeds)!=len(set(seeds))
            or set(map(int,ma))!=set(seeds) or set(ma.values())!=set(seeds)
            or any(int(r)==d for r,d in ma.items()) or p["blocks"]!=[start+4,start+8,start+12]
            or p["periods"]!=p["blocks"][-1] or p["review_stride"]!=4 or p["probe_periods"]
            or p["maximum_matched_laws"]!=8 or p["visits"]!=96 or p["allocs_per_period"]!=22500):
        raise ValueError("bad experimental registry")
    if cohort=="confirmatory":
        if (p["status"]!="PREREGISTERED_CONFIRMATORY" or not p["code_sha256"]
                or set(seeds)&set(plan_for("pilot")["seeds"])):
            raise ValueError("unlocked or overlapping experiment")
        for name,h in p["code_sha256"].items():
            if sha256((ROOT.parent/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=h:
                raise ValueError("registered source has changed: "+name)
    return p


def write(path,obj):
    expected=blob(obj)+b"\n"
    stage=path.with_suffix(".prepared")
    if path.exists():
        if path.read_bytes()!=expected:
            raise ValueError("existing receipt differs: "+str(path))
    else:
        stage.write_bytes(expected)
        stage.replace(path)


def prepare(p,seed):
    if seed not in p["seeds"]:
        raise ValueError("unregistered receiver")
    donor_id=p["donor"][str(seed)]
    anchor,h=operational(p,seed)
    donor,k=operational(p,donor_id)
    pairs,stats=compare(anchor,donor,receipts(p,seed),p)
    if len(pairs)!=stats["matches"]:
        raise ValueError("input pairing does not reconcile")
    manifest={"seed":seed,"donor":donor_id,"anchor_sha256":h,"donor_sha256":k,"pairs":pairs,"inputs":stats}
    if p.get("input_digest",{}).get(str(seed),digest(manifest))!=digest(manifest):
        raise ValueError("prospectively paired input receipt differs")
    return anchor,manifest


def run(cohort,folder,seed):
    p=plan_for(cohort)
    origin,m=prepare(p,seed)
    dest=folder/str(seed);dest.mkdir(parents=True,exist_ok=True)
    write(dest/"input_receipt.json",m)
    act=rebind(block,acquire=rebind(acquire,SharedScheduled=Repaired,Recorder=ArchiveInput))
    source=extend(origin,p)
    for role in ARMS:
        arm=dest/role;arm.mkdir(exist_ok=True)
        supplied=dictionary(m["pairs"],role)
        ident={"cohort":cohort,"seed":seed,"plan_digest":digest(p),"fkc057_anchor_sha256":m["anchor_sha256"],
               "input_digest":digest(m),"condition":role}
        before=install(source,supplied)
        first=act(arm,ident,p,"shared",before,p["blocks"][0])
        start,removed=withdraw(first,supplied)
        write(arm/"intervention.json",{"before_native_digest":source["state_digest"],"pulse_open_digest":before["state_digest"],
              "pulse_close_digest":first["state_digest"],"after_withdrawal_digest":start["state_digest"],
              "after_withdrawal_side_digest":start["side_digest"],**removed})
        for n in p["blocks"][1:]:
            start=act(arm,ident,p,"shared",start,n)
    print("sealed conditions:",seed,flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("cohort",choices=("pilot","confirmatory"));a.add_argument("directory",type=Path)
    a.add_argument("seeds",type=int,nargs="*");ns=a.parse_args()
    if sys.version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0":
        a.error("require Python 3.13 and PYTHONHASHSEED=0")
    for seed in ns.seeds or plan_for(ns.cohort)["seeds"]:
        run(ns.cohort,ns.directory,seed)
