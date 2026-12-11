"""Prospective ERE continuations with unchanged execution and extractor state."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from fkc046.run import config, elapsed
from fkc047.observe import digest
from fkc047.run import load, save
from fkc049.run import Recorder, check_archive
from protomind_core.core import ProtoMindCore

from .policy import Review

ROOT = Path(__file__).parent
ARMS = ("native","whole","demand","proactive")


def plan_for(cohort):
    p = json.loads((ROOT/"registry"/(cohort.upper()+".json")).read_bytes())
    for name, checksum in p.get("code_sha256",{}).items():
        if sha256((ROOT.parent/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest() != checksum:
            raise ValueError(f"Pinned input changed: {name}")
    return p


def run(cohort, raw, seed):
    plan = plan_for(cohort)
    if seed not in plan["seeds"]:
        raise ValueError("Unregistered seed")
    end, boundary = plan["periods"],plan["boundary"]
    identity = {"seed":seed,"cohort":cohort,"plan_digest":digest(plan)}
    root = raw/str(seed)
    root.mkdir(parents=True,exist_ok=True)
    file = root/"prefix.json.gz"
    prefix = check_archive(file,{**identity,"arm":"prefix"},boundary)
    if prefix is None:
        model = ProtoMindCore(config(plan,seed,"ERE"))
        prefix = Recorder(model,plan,"prefix",seed).series(boundary,identity)
        save(file,prefix)
    for arm in ARMS:
        path = root/(arm+".json.gz")
        if check_archive(path,{**identity,"arm":arm},end) is not None:
            continue
        model, rt = elapsed(lambda:ProtoMindCore.from_checkpoint(prefix["final_checkpoint"]))
        capture = Recorder(model,plan,arm,seed)
        if capture.core_begin != prefix["state_digest"]:
            raise ValueError("Common checkpoint restoration changed")
        capture.setup = {"restore":rt,"pre":digest(model.checkpoint()),"delta":{}}
        if arm != "native":
            policy = Review(model.revise_knowledge_state,arm,plan["visit_budget"],capture.linked_sink)
            t = model.online_theory
            _, init_cost = elapsed(lambda:policy.initialize((t.active_red,t.active_bal,t.dormant_red,t.dormant_bal)))
            capture.setup["relation_init"] = init_cost
            model.revise_knowledge_state = policy
        outcome = capture.series(end,identity)
        save(path,outcome)
        print(seed,arm,"completed",flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cohort",choices=("pilot","confirmatory"))
    ap.add_argument("raw",type=Path)
    ap.add_argument("seeds",type=int,nargs="*")
    a = ap.parse_args()
    for seed in a.seeds or plan_for(a.cohort)["seeds"]:
        run(a.cohort,a.raw,seed)


if __name__ == "__main__":
    main()
