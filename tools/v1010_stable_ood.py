"""Check v2 adaptive transfer with byte-verified, physically identical E0 checkpoints."""
import argparse
import copy
from pathlib import Path

from tools.v1010_common import (
    ROOT,assessment,atomic_record,evaluate_pair,observe,read,retention,sha,
    shared_stream,stream_record,
)
from tools.v1010_experiment import configure_process,evaluate_plan,measured,restore_model
from tools.v1010_stable_world import StableCrossAxisSpec
from tools.v1010_verify import check_split,physical_plan,physical_stream,separate_plans
from tools.v1010_world import abc_tasks,old_tasks

SEED=2026112310100217


def run(out):
    original=ROOT/"results/v1010_development/full_budget_v1"
    sdir=original/"world_cache"/f"s{SEED}"
    e0_state=read(sdir/"result_E0.json")["payload"]
    e0_source=read(sdir/"input_E0.json")["payload"]["controls"]["main"]
    stable={reg:StableCrossAxisSpec(SEED,reg) for reg in ("E0","E2","E3")}
    tasks={reg:abc_tasks(SEED,spec) for reg,spec in stable.items()}
    tasks["E0_old"]=old_tasks(SEED,stable["E0"])
    paired={r:evaluate_pair(SEED,sp) for r,sp in stable.items()}
    assert physical_stream(stable["E0"],e0_source)==2304
    training=shared_stream(SEED,stable["E2"],(("ABC",16),),"adapt",False)
    results={}
    for name,rec in e0_state["checkpoints"].items():
        with measured() as temp:
            model,tracker,gate=restore_model(sdir,rec,e0_state["lock"])
            memory=copy.deepcopy(model.discovered_specs)
            before={reg:dict(score=assessment(model,paired[reg],stable[reg]),
                             plan=evaluate_plan(model,tracker,stable[reg],tasks[reg],fresh_context=True))
                    for reg in ("E0","E2","E3")}
            trace=observe(model,tracker,gate,training,stable["E2"])
            after={reg:dict(score=assessment(model,paired[reg],stable[reg]),
                            plan=evaluate_plan(model,tracker,stable[reg],tasks[reg],fresh_context=True))
                   for reg in ("E0","E2")}
            old=evaluate_plan(model,tracker,stable["E0"],tasks["E0_old"],fresh_context=True)
            true={int(rel["slot"]) for rel in stable["E2"].relations.values()}
            check_split(trace,true)
            replayed=0
            for group in (before,after):
                for reg,d in group.items():
                    ts={(x["tag"],x["instance"]):x for x in tasks[reg]}
                    n,_=physical_plan(stable[reg],d["plan"],ts)
                    replayed+=n
            old_map={(x["tag"],x["instance"]):x for x in tasks["E0_old"]}
            n,_=physical_plan(stable["E0"],old,old_map)
            replayed+=n
            results[name]=dict(original_e0_checkpoint=rec,zero_adaptation=before,after_16=after,
                               e0_return_old=old,training=trace,verified_plan_records=replayed,
                               retention=retention(memory,model.discovered_specs) if tracker else None,
                               resources=temp)
    recorded=stream_record(training)
    assert physical_stream(stable["E2"],recorded)==256
    atomic_record(out,dict(stage="development",seed=SEED,
        e0_source_result_sha256=sha(sdir/"result_E0.json"),same_e0_observed_transitions_verified=2304,
        stable_regimes=list(stable),target_eligibility={r:sum(t["eligible"] for t in rows) for r,rows in tasks.items()},
        target_sets=tasks,adaptation_stream=recorded,models=results))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"results/v1010_development/feedback_safe_v2/ood_development.json")
    args=p.parse_args()
    configure_process()
    run(args.out)
    print(f"Verified v2 OOD transfer for development seed {SEED}",flush=True)


if __name__=="__main__":
    main()
