"""Fresh development-only test of the feedback-safe benchmark and Null plan attribution."""
import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter,process_time

import numpy as np

from tools.v1010_common import (
    ROOT,assessment,atomic_record,evaluate_pair,fit_state,make_model,model_resources,observe,
    read,sha,shared_stream,stream_record,
)
from tools.v1010_design import CENSUS_SEEDS
from tools.v1010_experiment import configure_process,evaluate_plan
from tools.v1010_stability import stress
from tools.v1010_stable_world import StableCrossAxisSpec
from tools.v1010_world import STRENGTHS,abc_tasks,null_tasks

DEV_SAFE = tuple(2026112310120001+13*i for i in range(8))
MODELS = ("B0","B1","B2","B3")


def digest():
    prefix=("v1010_common","v1010_world","v1010_stable_world","v1010_models",
            "v1010_planning","v1010_experiment","v1010_stable_pilot")
    return {n:sha(ROOT/"tools"/f"{n}.py") for n in prefix}


def run_null(seed,body,out):
    path=out/f"s{seed}.json"
    lock=dict(seed=seed,body=body,code=digest(),stage="feedback_safe_null_development",
              bootstrap_sha256=sha(ROOT/"evidence/v09/checkpoints"/f"model{body}.pt"))
    if path.exists():
        r=read(path)
        assert r["lock"]==lock
        return r
    t,c = perf_counter(),process_time()
    rows={}
    for reg in ("E2","E3"):
        spec=StableCrossAxisSpec(seed,reg)
        assert spec.directed_union_is_acyclic()
        stream=shared_stream(seed,spec,(("ABC",32),),"stable-null",True)
        held=evaluate_pair(seed,spec)
        tasks=null_tasks(seed,spec,count=6)
        models={}
        for name in MODELS:
            model_cpu=process_time()
            model=make_model(name,seed,body,spec)
            tracker,gate=fit_state(seed,model)
            trace=observe(model,tracker,gate,stream,spec,True)
            decisions={}
            for policy in ("P4","P0"):
                initial=evaluate_plan(model,tracker,spec,tasks,policy=policy,fresh_context=True)
                removed=(evaluate_plan(model,tracker,spec,tasks,policy=policy,excluded=model.discovered,
                          fresh_context=True) if model.discovered else initial)
                decisions[policy]=dict(with_relations=initial,without_relations=removed)
            models[name]=dict(trace=trace,assessment=assessment(model,held,spec),planning=decisions,
                              budget=model_resources(model),cpu_seconds=process_time()-model_cpu)
        rows[reg]=dict(models=models,stream=stream_record(stream),held=[stream_record(x) for x in held],
                       tasks=tasks,offdiag=spec.offdiag,signed_topology=spec.topology,bounded_order=spec.bounded_order,
                       eligible_abc_tags=[t["tag"] for t in abc_tasks(seed,spec) if t["eligible"]])
    result=dict(lock=lock,regimes=rows,wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    atomic_record(path,result)
    return result


def summary(rows):
    out={}
    for reg in ("E2","E3"):
        out[reg]={}
        for name in MODELS:
            entries=[w["regimes"][reg]["models"][name] for w in rows]
            env_any=sum(row["trace"]["any_false_approval"] for row in entries)
            models=dict(n=len(entries),any_false_envs=env_any,
                        ever_slot_fpr=mean(row["trace"]["ever_slot_fpr"] for row in entries),
                        end_slot_fpr=mean(row["trace"]["end_slot_fpr"] for row in entries),
                        held_base_mse=mean(row["assessment"]["base_mse"] for row in entries))
            for policy in ("P4","P0"):
                harm=[]
                use=[]
                wins=[]
                for world,row in zip(rows,entries,strict=True):
                    p=row["planning"][policy]
                    a=p["with_relations"]["records"]
                    b=p["without_relations"]["records"]
                    for x,y in zip(a,b,strict=True):
                        assert x["instance"]==y["instance"] and x["tag"]==y["tag"]
                        item=dict(seed=world["lock"]["seed"],tag=x["tag"],slots_used=x["false_used_slots"],
                                  before_error=x["error"],after_error=y["error"],before_actions=x["actions"],
                                  after_actions=y["actions"])
                        if x["false_used_slots"]:
                            use.append(item)
                            if not x["success"] and y["success"]:
                                harm.append(item)
                            if x["success"] and not y["success"]:
                                wins.append(item)
                models[policy]=dict(worlds_with_false_use=len({x["seed"] for x in use}),
                   worlds_with_attributed_harm=len({x["seed"] for x in harm}),
                   physical_goal_uses=use,losses_rescued_by_removal=harm,successes_lost_by_removal=wins)
            out[reg][name]=models
    return dict(status="development_only",independent_null_worlds=len(rows),regimes=out)


def physics(out):
    p=out/"physics_feedback_safe.json"
    rows=[]
    for seed in CENSUS_SEEDS:
        regimes={}
        ref=StableCrossAxisSpec(seed,"E0")
        for reg in STRENGTHS:
            spec=StableCrossAxisSpec(seed,reg)
            assert spec.directed_union_is_acyclic() and spec.topology==ref.topology and spec.act_perm==ref.act_perm
            assert spec.relations==ref.relations and np.array_equal(spec.gamma,ref.gamma)
            observations=stress(seed,spec,False)
            assert observations["nonfinite_at"] is None
            tasks=abc_tasks(seed,spec)
            regimes[reg]=dict(path_stress=observations,n_eligible=sum(t["eligible"] for t in tasks),
                              tags=[t["tag"] for t in tasks if t["eligible"]],
                              topo=spec.topology,order=spec.bounded_order,stability=spec.stability())
        rows.append(dict(seed=seed,regimes=regimes))
    endpoints={r:dict(n_worlds_eligible=sum(w["regimes"][r]["n_eligible"]>0 for w in rows),
                      total_eligible=sum(w["regimes"][r]["n_eligible"] for w in rows),
                      max_abs_256=max(w["regimes"][r]["path_stress"]["max_abs"] for w in rows))
               for r in STRENGTHS}
    result=dict(scope="development_physics_only",n=len(rows),rows=rows,endpoints=endpoints)
    atomic_record(p,result)
    print(endpoints,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("physics","null"))
    parser.add_argument("--out",type=Path,default=ROOT/"results/v1010_development/feedback_safe_v2")
    args=parser.parse_args()
    configure_process()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.mode=="physics":
        physics(args.out)
    else:
        forbidden=set(read(ROOT/"results/v1010_development/v109_baseline_audit.json")["prior_excluded_seeds"])
        assert not forbidden&set(DEV_SAFE)
        rows=[]
        for i,seed in enumerate(DEV_SAFE):
            row=run_null(seed,i%5,args.out)
            rows.append(row)
            print(f"{i+1}/{len(DEV_SAFE)} Null development seed={seed} wall={row['wall_seconds']:.1f}s",flush=True)
        atomic_record(args.out/"null_summary.json",summary(rows))


if __name__=="__main__":
    main()
