"""Plan and memory development qualification under the stable v2 topology."""
import argparse
from pathlib import Path

import numpy as np

from tools.v1010_analysis import compare_plans
from tools.v1010_common import (
    MAIN_SCHEDULE,NAMES,ROOT,atomic_record,read,sha,
)
from tools.v1010_experiment import (
    configure_process,measured,save_model,tasks_and_stream,train_model,
)
from tools.v1010_stable_pilot import digest
from tools.v1010_stable_world import StableCrossAxisSpec
from tools.v1010_verify import check_split,physical_plan,physical_stream,separate_plans


def select(census):
    # Physics-only enrichment for a small mechanism development run, before
    # any learner of these seeds is fitted. Do not use it to estimate eligibility.
    eligible = [r for r in census["rows"] if r["regimes"]["E2"]["n_eligible"]>0]
    eligible.sort(key=lambda r: (r["regimes"]["E3"]["n_eligible"]==0,r["seed"]))
    return [dict(seed=r["seed"],regimes=["E2","E3"] if i==0 else ["E2"]) for i,r in enumerate(eligible[:2])]


def run_world(entry,body,out,digest_lock):
    seed=entry["seed"]
    rows={}
    with measured() as elapsed:
        for rg in entry["regimes"]:
            spec=StableCrossAxisSpec(seed,rg)
            directory=out/f"s{seed}_{rg}"
            directory.mkdir(parents=True,exist_ok=True)
            lock=dict(digest_lock,seed=seed,body=body,regime=rg,
                      bootstrap_sha256=sha(ROOT/"evidence/v09/checkpoints"/f"model{body}.pt"))
            path=directory/"evaluation.json"
            if path.exists():
                data=read(path)
                assert data["lock"]==lock
                rows[rg]=data
                continue
            physics,tasks,controls,input_digest=tasks_and_stream(
                seed,spec,lock,directory,MAIN_SCHEDULE,32,True)
            task_map={(t["tag"],t["instance"]):t for ts in tasks.values() for t in ts}
            truth={int(r["slot"]) for r in spec.relations.values()}
            results,checkpoints={},{}
            total_replays=0
            for name in NAMES:
                with measured() as cost:
                    result,model,tracker,gate=train_model(seed,body,name,spec,tasks,controls,dict(milestones=[112,128]))
                    if name in ("B1","B2"):
                        checkpoints[name]=save_model(directory,name,lock,model,tracker,gate)
                check_split(result["trace"],truth)
                for plan in separate_plans(result):
                    count,_=physical_plan(spec,plan,task_map)
                    total_replays+=count
                result["resources"]=cost
                results[name]=result
            sampled=read(directory/f"input_{rg}.json")["payload"]["controls"]
            transitions=physical_stream(spec,sampled["main"])
            data=dict(lock=lock,physics=physics,input_sha256=input_digest,
                      eligibility={k:[bool(t["eligible"]) for t in v] for k,v in tasks.items()},
                      models=results,checkpoints=checkpoints,verified_within_transitions=transitions,
                      verified_plan_records=total_replays)
            atomic_record(path,data)
            rows[rg]=data
            print(f"Stable v2 development {seed} {rg} complete.",flush=True)
    return dict(seed=seed,elapsed=elapsed,regimes=rows)


def summarize(rows):
    report=[]
    for world in rows:
        for rg,data in world["regimes"].items():
            stages={}
            for ep in ("112","128"):
                arm={m:row["stages"][ep] for m,row in data["models"].items()}
                stages[ep]=dict(
                    post_or_pre_success={m:r["plan"]["success"] for m,r in arm.items()},
                    mean_base_mse={m:r["predictive"]["base_mse"] for m,r in arm.items()},
                    mean_abc_mse={m:r["predictive"]["abc_mse"] for m,r in arm.items()},
                    recall={m:r["discovery"]["recall"] for m,r in arm.items()},
                    false_used_goals={m:r["plan"]["false_used_goals"] for m,r in arm.items()},
                    remove=compare_plans(arm["B2"]["plan"],arm["B2"]["relation_removal"]),
                    shuffle=compare_plans(arm["B2"]["plan"],arm["B2"]["relation_shuffle"]))
            report.append(dict(seed=world["seed"],regime=rg,eligible_goals=sum(data["eligibility"]["abc"]),
                               stages=stages,model_resources={m:r["resources"] for m,r in data["models"].items()},
                               verified_within_transitions=data["verified_within_transitions"],
                               verified_plan_records=data["verified_plan_records"]))
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"results/v1010_development/feedback_safe_v2/plan_development")
    args=p.parse_args()
    configure_process()
    args.out.mkdir(parents=True,exist_ok=True)
    census_path=args.out.parent/"physics_feedback_safe.json"
    selected=select(read(census_path))
    if len(selected)<2:
        raise ValueError("Insufficient physically eligible E2 worlds in the physics-only development census")
    scope=dict(mode="development-only",code=digest()|{"v1010_stable_plan":sha(__file__)},
        physics_census_sha256=sha(census_path),selection_rule="first two E2-eligible after preferring E3 eligible, physics only",
        independent_unit="environment_seed")
    atomic_record(args.out/"selection.json",dict(scope=scope,selected=selected))
    results=[run_world(entry,i%5,args.out,scope) for i,entry in enumerate(selected)]
    atomic_record(args.out/"plan_summary.json",dict(scope=scope,phase="development",rows=summarize(results),
                                                  workloads=[r["elapsed"] for r in results]))


if __name__=="__main__":
    main()
