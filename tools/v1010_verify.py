"""Recheck stored E-A2 observations, action executions, locks and model boundaries."""
import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tools.v1010_common import ROOT,atomic_record,read,sha
from tools.v1010_world import CrossAxisDynamicsSpec,CrossAxisDynamicsWorld
from track_b_origin.persistence import load_checkpoint


def ast_boundary():
    approved = {
        "tools/v1010_models.py": {"time","numpy","track_b_v101.general_dynamics_learner"},
        "tools/v1010_planning.py": {"functools","itertools","numpy","torch",
                                   "track_b_origin.representation","track_b_v05.core"},
    }
    for file,allowed in approved.items():
        parsed = ast.parse((ROOT/file).read_text(encoding="utf-8"))
        imports = {n.module for n in ast.walk(parsed) if isinstance(n,ast.ImportFrom)}
        imports.update(alias.name for n in ast.walk(parsed) if isinstance(n,ast.Import) for alias in n.names)
        if not imports<=allowed:
            raise ValueError(f"Unexpected learner/planner import in {file}: {imports-allowed}")
    for leaf in ("v1010_world.py","v1010_common.py","v1010_models.py","v1010_planning.py"):
        tree = ast.parse((ROOT/"tools"/leaf).read_text(encoding="utf-8"))
        assert all(not (isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="hash")
                   for n in ast.walk(tree))
    return sorted(approved)


def check_split(trace, allowed):
    split = trace["fit_hold"]
    fit,hold = set(split["fit_ids"]),set(split["hold_ids"])
    assert fit.isdisjoint(hold)
    assert set(split["tracker_fit_only_ids"])|set(split["gate_fit_only_ids"]) <= fit
    ever,first = set(),{}
    for row in trace["timeline"]:
        for event in row["candidate_events"]:
            assert set(event["fit_ids"]) <= fit and set(event["hold_ids"]) <= hold
            slot = int(event["slot"])
            assert event["physically_false_slot"]==(slot not in allowed)
            if slot not in allowed and event["approved"]:
                ever.add(slot)
                first.setdefault(slot,row["observations"])
        for slot in row["false_in_memory"]:
            assert slot not in allowed
            ever.add(slot)
            first.setdefault(slot,row["observations"])
    assert sorted(ever)==trace["ever_approved_false_slots"]
    assert first=={int(k):v for k,v in trace["first_false_approval_observations"].items()}
    assert bool(ever)==trace["any_false_approval"]


def physical_stream(spec, entries, null=False, clean_required=True):
    for row in entries:
        env=CrossAxisDynamicsWorld(row["kind"],int(row["reset_seed"]),spec,null_world=null)
        np.testing.assert_array_equal(env.reset(),np.asarray(row["start"],dtype=np.float32))
        actions=row["actions"]
        if clean_required:
            assert all(a!=b for a,b in zip(actions,actions[1:]))
        for action,expected in zip(actions,row["outcomes"],strict=True):
            np.testing.assert_array_equal(env.step(action),np.asarray(expected,dtype=np.float32))
    return sum(len(r["actions"]) for r in entries)


def separate_plans(result):
    """Walk nested analysis branches without treating candidates as plans."""
    if isinstance(result,dict):
        if {"records","n","actual_goal_transitions"}<=set(result):
            yield result
        else:
            for v in result.values():
                yield from separate_plans(v)
    elif isinstance(result,list):
        for v in result:
            yield from separate_plans(v)


def physical_plan(spec,block,tasks):
    count,actions = 0,0
    for row in block["records"]:
        task=tasks[(row["tag"],row["instance"])]
        assert task["eligible"]
        env=CrossAxisDynamicsWorld(task["world_kind"],task["reset_seed"],spec,
                                   disable=task["disabled"],null_world=task.get("null_world",False))
        env.reset()
        env.obs=np.asarray(task["start"][:6],dtype=np.float32).copy()
        true={int(r["slot"]) for r in spec.relations.values()} if not task.get("null_world") else set()
        if row["steps"] is None:
            for action in row["actions"]:
                env.step(action)
        else:
            used=set()
            previous=-1
            for action,step in zip(row["actions"],row["steps"],strict=True):
                np.testing.assert_array_equal(env.obs,np.asarray(step["observed_before"],dtype=np.float32))
                assert step["action"]==action
                np.testing.assert_array_equal(env.step(action),np.asarray(step["observed_after"],dtype=np.float32))
                for slot in step["applied_slots"]:
                    assert slot==5+5*previous+action
                used.update(step["significant_slots"])
                previous=action
            assert sorted(used-true)==row["false_used_slots"]
            assert sorted(used)==row["significant_used_slots"]
        error=abs(float(env.obs[task["axis"]])-float(task["goal"]))
        assert abs(row["error"]-error)<1e-6
        assert row["success"]==(error<=task["tolerance"])
        actions+=len(row["actions"])
        count+=1
    assert count==block["n"] and actions==block["actual_goal_transitions"]
    return count,actions


def verify(directory):
    torch.set_num_threads(1)
    checked=ast_boundary()
    totals=Counter()
    final_locks=[]
    for p in sorted((directory/"runs").glob("s*.json")):
        result=read(p)
        lock=result["lock"]
        seed=lock["seed"]
        assert p.stem==f"s{seed}"
        if "code" in lock:
            assert all(sha(ROOT/name)==digest for name,digest in lock["code"].items())
        else:
            assert lock["freeze_sha256"]==sha(ROOT/"docs/v1010_confirmation_freeze.json")
        assert lock["bootstrap_sha256"]==sha(ROOT/"evidence/v09/checkpoints"/f"model{lock['body']}.pt")
        final_locks.append(seed)
        directory_seed=directory/"world_cache"/p.stem
        all_tasks={}
        for regime,group in result["regimes"].items():
            spec=CrossAxisDynamicsSpec(seed,regime)
            assert group["lock"]==dict(lock,regime=regime)
            infile=directory_seed/f"input_{regime}.json"
            assert group["input_sha256"]==sha(infile)
            inp=read(infile)
            assert inp["lock"]==group["lock"]
            x=inp["payload"]
            all_tasks[regime]={(t["tag"],t["instance"]):t for ts in x["tasks"].values() for t in ts}
            assert group["eligibility"]=={k:[t["eligible"] for t in v] for k,v in x["tasks"].items()}
            for kind,seq in x["controls"].items():
                if kind=="held":
                    totals["observed_transitions"]+=physical_stream(spec,seq[0],True)+physical_stream(spec,seq[1])
                else:
                    totals["observed_transitions"]+=physical_stream(spec,seq,kind=="null")
            for name in ("models","null"):
                labels={int(r["slot"]) for r in spec.relations.values()} if name=="models" else set()
                for model in group[name].values():
                    check_split(model["trace"],labels)
                    if "final" in model:
                        assert model["final"]["budget"]["aux_sgd_updates"]==0
                    else:
                        assert model["budget"]["aux_sgd_updates"]==0
                    totals["fit_hold_models"]+=1
                    for block in separate_plans(model):
                        n,a=physical_plan(spec,block,all_tasks[regime])
                        totals["plan_replays"]+=n
                        totals["replayed_plan_transitions"]+=a
            for m in group["checkpoints"].values():
                ck=directory_seed/m["file"]
                rc=read(ck.with_suffix(".sha256.json"))
                assert rc["sha256"]==m["sha256"]==sha(ck) and rc["bytes"]==ck.stat().st_size
                payload=load_checkpoint(ck,"cpu")
                assert payload["lock"]==group["lock"]
                totals["checkpoints"]+=1
        for model in result["adaptation"].values():
            allowed={int(v["slot"]) for v in CrossAxisDynamicsSpec(seed,"E2").relations.values()}
            check_split(model["adapt_trace"],allowed)
            groups=dict(model["zero_adapt"])
            groups["E2"]=[groups["E2"],model["sixteen_episode_adapt"]]
            groups["E0"]=[model["return_e0"],model["pre_adapt_e0_plan"]]
            for reg,obj in groups.items():
                for block in separate_plans(obj):
                    n,a=physical_plan(CrossAxisDynamicsSpec(seed,reg),block,all_tasks[reg])
                    totals["plan_replays"]+=n
                    totals["replayed_plan_transitions"]+=a
    assert final_locks and len(set(final_locks))==len(final_locks)
    state=read(directory/"launcher_cost.json")
    assert set(final_locks)==set(state["seeds"])
    return dict(verified=True,mode=state["mode"],seeds=sorted(final_locks),learner_planner_ast_checked=checked,**totals)


def determinism():
    script = """
import hashlib,json
import numpy as np
import torch
from tools.v1010_common import observe,make_model,fit_state,shared_stream,stream_record,plain
from tools.v1010_world import CrossAxisDynamicsSpec,abc_tasks
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
s=2026112310100789
sp=CrossAxisDynamicsSpec(s,'E2')
stream=shared_stream(s,sp,(('ABC',16),),'determinism',True)
m=make_model('B2',s,0,sp)
tr,g=fit_state(s,m)
res=observe(m,tr,g,stream,sp,null=True)
p=dict(stream=stream_record(stream),tasks=abc_tasks(s,sp),res=res,A=m.cross_matrix)
print(hashlib.sha256(json.dumps(p,sort_keys=True,default=plain).encode()).hexdigest())
"""
    fingerprints = {}
    for seed in (0,42,1337):
        out = subprocess.check_output([sys.executable,"-B","-c",script],
           cwd=ROOT,env=dict(os.environ,PYTHONHASHSEED=str(seed),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),text=True)
        fingerprints[str(seed)]=out.strip()
    assert len(set(fingerprints.values()))==1
    return dict(all_identical=True,python_hash_seeds=fingerprints,
                scope="One non-confirmatory E2 fixture, physical tasks, 16 Null observations episodes, fit and approval traces.")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--determinism",action="store_true")
    args=p.parse_args()
    result=verify(args.out)
    if args.determinism:
        result["determinism"]=determinism()
    atomic_record(args.out/"integrity.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
