"""Development-only counterexample search with scarce-solution Null goals."""
import json
from time import perf_counter,process_time

import numpy as np

from tools.v1010_analysis import compare_plans
from tools.v1010_common import ROOT,atomic_record,fit_state,make_model,observe,plain,read,restore_stream,sha
from tools.v1010_experiment import configure_process,evaluate_plan
from tools.v1010_stable_pilot import DEV_SAFE
from tools.v1010_stable_world import StableCrossAxisSpec
from tools.v1010_verify import physical_plan
from tools.v1010_world import CrossAxisDynamicsWorld
from track_b_origin.representation import initial
from track_b_v101.ghost_benchmark import _rollout_all_sequences


def hard_goals(seed,spec):
    tasks=[]
    for trial in range(8):
        reset_seed=seed+920000+79*trial
        world=CrossAxisDynamicsWorld("ABC",reset_seed,spec,null_world=True)
        start=initial(world.reset())
        _,ends=_rollout_all_sequences(world,start,5)
        axis=spec.axes[1+trial%5]
        y=ends[:,axis]
        for goal in (float(y.min()),float(y.max())):
            q=float(np.mean(np.abs(y-goal)<=.12))
            if q<=.05:
                tasks.append(dict(tag=f"hard_null_{len(tasks)}",instance=len(tasks),world_kind="ABC",
                    null_world=True,start=start,disabled=[],eligible=True,axis=axis,goal=goal,
                    horizon=5,tolerance=.12,reset_seed=reset_seed,exact_solution_fraction_at_tolerance=q))
    return tasks


def main():
    configure_process()
    root=ROOT/"results/v1010_development/feedback_safe_v2"
    raw=[(root/f"s{s}.json",read(root/f"s{s}.json")) for s in DEV_SAFE]
    outcomes=[]
    start=perf_counter()
    for rg in ("E2","E3"):
        # Select solely for previously recorded B1 event count, not on plan outcomes.
        path,source=max(raw,key=lambda x:len(x[1]["regimes"][rg]["models"]["B1"]["trace"]["ever_approved_false_slots"]))
        seed=source["lock"]["seed"]
        spec=StableCrossAxisSpec(seed,rg)
        ts=hard_goals(seed,spec)
        task_lookup={(x["tag"],x["instance"]):x for x in ts}
        model_results={}
        for name in ("B1","B2"):
            cpu=process_time()
            model=make_model(name,seed,source["lock"]["body"],spec)
            tr,gt=fit_state(seed,model)
            data=source["regimes"][rg]
            result=observe(model,tr,gt,restore_stream(data["stream"]),spec,null=True)
            old=data["models"][name]["trace"]
            assert json.loads(json.dumps(result,default=plain))==old
            plans={}
            for policy in ("P4","P0"):
                original=evaluate_plan(model,tr,spec,ts,policy=policy,fresh_context=True)
                removed=evaluate_plan(model,tr,spec,ts,policy=policy,excluded=model.discovered,fresh_context=True)
                for trace in (original,removed):
                    physical_plan(spec,trace,task_lookup)
                plans[policy]=dict(original=original,removed=removed,paired=compare_plans(original,removed))
            model_results[name]=dict(model_cpu_seconds=process_time()-cpu,plans=plans)
        outcomes.append(dict(regime=rg,seed=seed,source_sha256=sha(path),targets=ts,results=model_results))
    result=dict(stage="development_diagnostic",selection="maximum earlier B1 approved-slot count per regime among the eight development Null seeds",
        tasks="extreme reachable goals with at most 5% of physical 5-step sequences inside tolerance",
        scope="Outcome prevalence is not estimable under this deliberate memory-contamination enrichment.",
        elapsed_wall_seconds=perf_counter()-start,outcomes=outcomes)
    atomic_record(root/"hard_null_probe.json",result)
    for row in outcomes:
        print(row["regime"],row["seed"],len(row["targets"]),[(m,po,sum(x["original"] for x in v["paired"]),
              sum(x["intervention"] for x in v["paired"]),sum(bool(x["original_false_slots"]) for x in v["paired"]))
            for m,mr in row["results"].items() for po,v in mr["plans"].items()],flush=True)


if __name__=="__main__":
    main()
