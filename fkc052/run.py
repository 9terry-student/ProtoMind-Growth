"""Matched continuations from the same fresh pure S/K checkpoint."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from fkc046.run import config, elapsed
from fkc047.observe import digest
from fkc047.run import save
from fkc049.intervention import Reconsider
from fkc049.run import Recorder, check_archive
from protomind_core.core import ProtoMindCore

from .interface import Interface

ROOT=Path(__file__).parent
ARMS=("native","shadow","integrated")


def plan_for(cohort):
    plan=json.loads((ROOT/"registry"/(cohort.upper()+".json")).read_bytes())
    for name,hashvalue in plan.get("code_sha256",{}).items():
        got=sha256((ROOT.parent/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        if got!=hashvalue:
            raise ValueError(f"Frozen input changed: {name}")
    return plan


def run(cohort,dest,seed):
    plan=plan_for(cohort)
    if seed not in plan["seeds"]:
        raise ValueError("Unregistered seed")
    path=dest/str(seed)
    path.mkdir(parents=True,exist_ok=True)
    ident={"seed":seed,"cohort":cohort,"plan_digest":digest(plan)}
    file=path/"prefix.json.gz"
    p0=plan["boundary"]
    prefix=check_archive(file,{**ident,"arm":"prefix"},p0)
    if prefix is None:
        core=ProtoMindCore(config(plan,seed,"ERE"))
        prefix=Recorder(core,plan,"prefix",seed).series(p0,ident)
        save(file,prefix)
    for arm in ARMS:
        f=path/(arm+".json.gz")
        if check_archive(f,{**ident,"arm":arm},plan["periods"]) is not None:
            continue
        model,t=elapsed(lambda:ProtoMindCore.from_checkpoint(prefix["final_checkpoint"]))
        record=Recorder(model,plan,arm,seed)
        if record.core_begin!=prefix["state_digest"]:
            raise ValueError("Common checkpoint reconstruction differs")
        record.setup={"restore":t,"pre":digest(model.checkpoint()),"delta":{}}
        exposure={}
        if arm!="native":
            model.revise_knowledge_state=Reconsider(model.revise_knowledge_state,plan["closure_slots"],record.linked_sink)
            model.online_theory.refresh=Interface(model.online_theory.refresh,arm=="integrated",plan["pair_budget"],
                                                  exposure.__setitem__)
        outcome=record.series(plan["periods"],ident)
        outcome["interface"]=exposure
        save(f,outcome)
        print(seed,arm,[(p,len(a["submitted"]),len(a["proposal"]["acquired"]))
              for p,a in exposure.items()],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",choices=("pilot","confirmatory"))
    p.add_argument("raw",type=Path)
    p.add_argument("seeds",type=int,nargs="*")
    a=p.parse_args()
    for s in a.seeds or plan_for(a.cohort)["seeds"]:
        run(a.cohort,a.raw,s)


if __name__=="__main__":
    main()
