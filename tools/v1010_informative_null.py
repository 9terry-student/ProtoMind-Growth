"""Physics-first Null planning development, with frozen learned-state interventions."""
import copy
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter,process_time

import numpy as np
import torch
from scipy.stats import beta

from tools.v1010_common import ROOT,atomic_record,fit_state,make_model,model_resources,observe,plain,read,restore_stream,sha
from tools.v1010_experiment import configure_process,evaluate_plan,measured,restore_model,save_model
from tools.v1010_stable_pilot import DEV_SAFE
from tools.v1010_stable_world import StableCrossAxisSpec
from tools.v1010_verify import check_split,physical_plan,physical_stream
from tools.v1010_world import CrossAxisDynamicsWorld
from track_b_origin.representation import initial
from track_b_v101.ghost_benchmark import _rollout_all_sequences

BASE=ROOT/"results/v1010_development/feedback_safe_v2"
OUT=BASE/"informative_null"
REGIMES=("E2","E3")
MODELS=("B0","B1","B2","B3","B4","B5")
RELATIONS=tuple(5+5*i+j for i in range(5) for j in range(5) if i!=j)
TOLERANCE=.12
USE_AMPLITUDE=.06


def physics_tasks(seed,spec):
    """Choose two predeclared physical strata at each fixed reset, without fitted models."""
    unchanged=StableCrossAxisSpec(seed,"E0")
    result=[]
    for trial in range(8):
        reset_seed=int(seed+942007+149*trial)
        coupled=CrossAxisDynamicsWorld("ABC",reset_seed,spec,null_world=True)
        diagonal=CrossAxisDynamicsWorld("ABC",reset_seed,unchanged,null_world=True)
        start=initial(coupled.reset())
        _,outcomes=_rollout_all_sequences(coupled,start,5)
        _,no_cross=_rollout_all_sequences(diagonal,start,5)
        axis=spec.axes[1+trial%5]
        y=outcomes[:,axis]
        y0=no_cross[:,axis]
        extremes=sorted({float(y.min()),float(y.max())})
        measured=[]
        for goal in extremes:
            dist=np.abs(y-goal)
            measured.append(dict(goal=goal,physical_solution_fraction=float(np.mean(dist<=TOLERANCE)),
                          physical_best_error=float(dist.min()),
                          no_cross_physical_best_error=float(np.abs(y0-goal).min())))
        for stratum in ("rare_endpoint","cross_sensitive"):
            if stratum=="rare_endpoint":
                chosen=min(measured,key=lambda r:(r["physical_solution_fraction"],r["goal"]))
                active=chosen["physical_solution_fraction"]<=.05
            else:
                chosen=max(measured,key=lambda r:(r["no_cross_physical_best_error"],-r["goal"]))
                active=chosen["no_cross_physical_best_error"]>.15
            row=dict(tag=f"informative_{stratum}_{trial}",instance=len(result),world_kind="ABC",
                     null_world=True,disabled=[],start=start,reset_seed=reset_seed,horizon=5,axis=axis,
                     tolerance=TOLERANCE,eligible=bool(active),stratum=stratum,**chosen)
            result.append(row)
    # Keep all planned strata, but do not give duplicate physical goals two votes.
    seen=set()
    for x in result:
        key=(x["reset_seed"],x["axis"],x["goal"])
        duplicate=key in seen
        if x["eligible"]:
            if duplicate:
                x["eligible"]=False
            seen.add(key)
        x["duplicate_of_eligible_target"]=duplicate
    return result


def shuffled(model):
    """Rotate learned contents among false routes, relocating singletons to a vacant route."""
    variant=copy.deepcopy(model)
    live=[s for s in RELATIONS if str(s) in model.net.blocks and
          float(model.net.blocks[str(s)].detach().abs().max())>0]
    inactive=[s for s in RELATIONS if s not in live]
    if not live:
        return variant,[]
    dst=live[1:]+live[:1] if len(live)>1 else inactive[:1]
    mapping=list(zip(live,dst,strict=True))
    weight={s:model.net.blocks[str(s)].detach().clone() for s in live}
    with torch.no_grad():
        for s in RELATIONS:
            if str(s) in variant.net.blocks:
                variant.net.blocks[str(s)].zero_()
        for source,destination in mapping:
            variant.net.add(destination)
            variant.net.blocks[str(destination)].copy_(weight[source])
    variant.discovered={destination:model.discovered.get(source,len(model.curves)) for source,destination in mapping}
    variant.discovered_specs={destination:copy.deepcopy(model.discovered_specs[source])
                              for source,destination in mapping if source in model.discovered_specs}
    variant.slot_gate={destination:1.0 for _,destination in mapping}
    return variant,mapping


def classify(original,ablated):
    x={(r["tag"],r["instance"]):r for r in original["records"]}
    y={(r["tag"],r["instance"]):r for r in ablated["records"]}
    assert x.keys()==y.keys()
    paired=[]
    for key,r in x.items():
        t=y[key]
        use=bool(r["false_used_slots"])
        changed=r["actions"]!=t["actions"]
        if use:
            label=("nonfunctional_same_actions" if not changed else
                   "false_use_causing_harm" if not r["success"] and t["success"] else
                   "false_use_accidentally_helping" if r["success"] and not t["success"] else
                   "false_use_without_success_reversal")
        else:
            label="no_executed_false_use"
        paired.append(dict(tag=r["tag"],instance=r["instance"],class_label=label,
            false_used_slots=r["false_used_slots"],action_changed=changed,
            before_actions=r["actions"],after_actions=t["actions"],before_error=r["error"],after_error=t["error"],
            before_success=r["success"],after_success=t["success"],
            failure_rescued=not r["success"] and t["success"],
            success_lost=r["success"] and not t["success"]))
    return paired


def evaluate_interventions(model,tracker,spec,tasks):
    if tracker is None:
        p=evaluate_plan(model,tracker,spec,tasks)
        return dict(observation_matched_neural=p,physical_plan_calls=1)
    rejected=[s for s in RELATIONS if str(s) in model.net.blocks]
    # In Null all possible learned relation slots describe false physical relations.
    actually_live=[s for s in rejected if float(model.net.blocks[str(s)].detach().abs().max())>0]
    moved,mapping=shuffled(model) if actually_live else (model,[])
    out=dict(i2_false_slot_permutation=mapping,learned_nonzero_false_slots=actually_live)
    actual=0
    for policy in ("P4","P0"):
        intact=evaluate_plan(model,tracker,spec,tasks,policy=policy,fresh_context=True)
        actual+=intact["actual_goal_transitions"]
        removed=(evaluate_plan(model,tracker,spec,tasks,policy=policy,excluded=RELATIONS,fresh_context=True)
                 if actually_live else intact)
        actual+=removed["actual_goal_transitions"] if actually_live else 0
        shuffle=(evaluate_plan(moved,tracker,spec,tasks,policy=policy,fresh_context=True) if mapping else intact)
        actual+=shuffle["actual_goal_transitions"] if mapping else 0
        out[policy]=dict(i0_intact=intact,i1_remove_false=removed,i2_shuffle_false=shuffle,
            i3_no_relation_memory_reuses_i1=True,paired_i0_i1=classify(intact,removed),paired_i0_i2=classify(intact,shuffle),
            alias_reason="Null has no true physical relation. I1 disables every relation slot, so I3 is identical.")
    out["i4_policy"]="P4"
    out["i5_policy"]="P0"
    out["actual_goal_transitions"]=actual
    return out


def exact_upper(k,n):
    if n==0:
        return None
    return 1.0 if k==n else float(beta.ppf(.95,k+1,n-k))


def summarize(rows):
    output={}
    for reg in REGIMES:
        worlds=[row["regimes"][reg] for row in rows]
        out=dict(n_worlds=len(worlds),eligible_worlds=sum(w["eligible_tasks"]>0 for w in worlds),
                 eligible_goals=sum(w["eligible_tasks"] for w in worlds),physics_strata={},models={})
        for cl in ("rare_endpoint","cross_sensitive"):
            out["physics_strata"][cl]=sum(t["eligible"] and t["stratum"]==cl for w in worlds for t in w["tasks"])
        for name in MODELS:
            panels=[w["models"][name] for w in worlds]
            model=dict(ever_false_worlds=sum(p["any_false_approval"] for p in panels),
                       ever_slot_fpr=mean(p["ever_slot_fpr"] for p in panels),
                       end_slot_fpr=mean(p["end_slot_fpr"] for p in panels),
                       model_work_cpu_seconds=sum(p["timings"]["cpu_seconds"] for p in panels),
                       max_sampled_process_rss=max(p["timings"]["process_rss_peak_sampled_bytes"] for p in panels))
            if name!="B4":
                for policy in ("P4","P0"):
                    pv=[p["interventions"][policy] for p in panels]
                    ids=[r["seed"] for r in rows]
                    c=Counter(x["class_label"] for q in pv for x in q["paired_i0_i1"])
                    for cl in ("nonfunctional_same_actions","false_use_causing_harm",
                               "false_use_accidentally_helping","false_use_without_success_reversal","no_executed_false_use"):
                        c.setdefault(cl,0)
                    ev=[dict(seed=s,**x) for q,s in zip(pv,ids,strict=True)
                        for x in q["paired_i0_i1"] if x["false_used_slots"]]
                    nm=sum(any(x["false_used_slots"] for x in q["paired_i0_i1"]) for q in pv)
                    harms=sum(any(x["class_label"]=="false_use_causing_harm" for x in q["paired_i0_i1"]) for q in pv)
                    eq=sum(x["action_changed"] for q in pv for x in q["paired_i0_i1"])
                    reshuffle=[x for q in pv for x in q["paired_i0_i2"]]
                    model[policy]=dict(environment_any_use=nm,environment_any_harm=harms,classified_goal_outcomes=dict(c),
                        eligible_environment_n=out["eligible_worlds"],use_probability_upper95=exact_upper(nm,out["eligible_worlds"]),
                        harm_probability_upper95=exact_upper(harms,out["eligible_worlds"]),action_changes_after_removal=eq,
                        shuffle_action_changes=sum(x["action_changed"] for x in reshuffle),
                        shuffle_failure_rescued=sum(x["failure_rescued"] for x in reshuffle),
                        shuffle_success_lost=sum(x["success_lost"] for x in reshuffle),false_use_cases=ev)
            out["models"][name]=model
        output[reg]=out
    return dict(stage="development_only",n_independent_environments=len(rows),unit="paired environment seed",
                reuse="Same eight stable Null seeds and observation streams; no selection by learned outcomes.",
                regimes=output)


def main():
    if os.getenv("OMP_NUM_THREADS")!="1" or os.getenv("MKL_NUM_THREADS")!="1":
        raise SystemExit("OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 required")
    configure_process()
    OUT.mkdir(parents=True,exist_ok=True)
    datasets={}
    scripts={p.name:sha(p) for p in sorted((ROOT/"tools").glob("v1010_*.py"))
             if p.name in {"v1010_informative_null.py","v1010_common.py","v1010_models.py","v1010_planning.py",
                           "v1010_stable_world.py","v1010_world.py","v1010_experiment.py","v1010_verify.py"}}
    tasks_path=OUT/"physical_tasks.json"
    lock=dict(scope="development fixed physical candidate grid",code=scripts,seeds=list(DEV_SAFE))
    if tasks_path.exists():
        on_disk=read(tasks_path)
        assert on_disk["lock"]==lock
        datasets=on_disk["tasks"]
    else:
        datasets={str(s):{r:physics_tasks(s,StableCrossAxisSpec(s,r)) for r in REGIMES} for s in DEV_SAFE}
        atomic_record(tasks_path,dict(lock=lock,tasks=datasets))
        datasets=read(tasks_path)["tasks"]
    task_sha=sha(tasks_path)
    print(f"Physical target list committed before reconstruction: {task_sha}",flush=True)
    start,cpu=perf_counter(),process_time()
    rows=[]
    for seed in DEV_SAFE:
        path=BASE/f"s{seed}.json"
        prior=read(path)
        models_dir=OUT/f"s{seed}"
        models_dir.mkdir(exist_ok=True)
        result_path=models_dir/"evaluation.json"
        run_lock=dict(lock,seed=seed,body=prior["lock"]["body"],source_sha256=sha(path),tasks_sha256=task_sha)
        model_runs={}
        resumed=result_path.exists()
        if resumed:
            r=read(result_path)
            assert r["lock"]==run_lock
            for group in r["regimes"].values():
                for m in group["models"].values():
                    record=m["checkpoint"]
                    assert sha(models_dir/record["file"])==record["sha256"]
            rows.append(r)
            print(f"Cached informative development {seed}",flush=True)
            continue
        for reg in REGIMES:
            inputs=prior["regimes"][reg]
            spec=StableCrossAxisSpec(seed,reg)
            tasks=datasets[str(seed)][reg]
            lookup={(t["tag"],t["instance"]):t for t in tasks}
            assert physical_stream(spec,inputs["stream"],True)==512
            stream=restore_stream(inputs["stream"])
            model_runs[reg]=dict(eligible_tasks=sum(t["eligible"] for t in tasks),tasks=tasks,models={})
            for name in MODELS:
                run_model_lock=dict(run_lock,regime=reg,model=name)
                checkpoint=models_dir/"checkpoints"/f"{reg}_{name}.pt"
                model_state=models_dir/f"{reg}_{name}.json"
                with measured() as timing:
                    if model_state.exists():
                        item=read(model_state)
                        assert item["lock"]==run_model_lock
                        assert sha(models_dir/item["checkpoint"]["file"])==item["checkpoint"]["sha256"]
                        model_runs[reg]["models"][name]=item
                        continue
                    model=make_model(name,seed,run_lock["body"],spec)
                    tracker,gate=fit_state(seed,model)
                    trace=observe(model,tracker,gate,stream,spec,null=True)
                    realized=json.loads(json.dumps(trace,default=plain))
                    if name in inputs["models"]:
                        assert realized==inputs["models"][name]["trace"]
                    check_split(realized,set())
                    checkpoint_record=save_model(models_dir,f"{reg}_{name}",run_model_lock,model,tracker,gate)
                    interventions=evaluate_interventions(model,tracker,spec,tasks)
                    if tracker:
                        for policy in ("P4","P0"):
                            for branch in ("i0_intact","i1_remove_false","i2_shuffle_false"):
                                physical_plan(spec,interventions[policy][branch],lookup)
                    else:
                        physical_plan(spec,interventions["observation_matched_neural"],lookup)
                    budget=model_resources(model)
                item=dict(lock=run_model_lock,checkpoint=checkpoint_record,provenance_reconstructed_trace=name in inputs["models"],
                          trace=realized,any_false_approval=trace["any_false_approval"],
                          ever_slot_fpr=trace["ever_slot_fpr"],end_slot_fpr=trace["end_slot_fpr"],
                          interventions=interventions,budget=budget,timings=timing)
                atomic_record(model_state,item)
                model_runs[reg]["models"][name]=item
        row=dict(seed=seed,lock=run_lock,regimes=model_runs)
        atomic_record(result_path,row)
        rows.append(row)
        print(f"Verified informative development {len(rows)}/{len(DEV_SAFE)} seed={seed}",flush=True)
    stats=summarize(rows)
    stats.update(invocation_wall_seconds=perf_counter()-start,invocation_cpu_seconds=process_time()-cpu,
                 physical_tasks_lock_sha256=task_sha)
    atomic_record(OUT/"analysis.json",stats)


if __name__=="__main__":
    main()
