"""Extend the stored 16-episode v2 OOD development fixture to 48 episodes."""
import copy
import json
import os
from pathlib import Path
from time import perf_counter,process_time

from tools.v1010_common import ROOT,assessment,atomic_record,evaluate_pair,observe,plain,read,restore_stream,retention,sha,shared_stream,stream_record
from tools.v1010_experiment import configure_process,evaluate_plan,measured,restore_model,save_model
from tools.v1010_stable_world import StableCrossAxisSpec
from tools.v1010_verify import check_split,physical_plan,physical_stream
from tools.v1010_world import abc_tasks,old_tasks

BASE=ROOT/"results/v1010_development"
V2=BASE/"feedback_safe_v2"


def main():
    if os.getenv("OMP_NUM_THREADS")!="1" or os.getenv("MKL_NUM_THREADS")!="1":
        raise SystemExit("OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 required")
    configure_process()
    before_path=V2/"ood_development.json"
    before=read(before_path)
    seed=before["seed"]
    src=BASE/"full_budget_v1"/"world_cache"/f"s{seed}"
    old=read(src/"result_E0.json")["payload"]
    out=V2/"ood_extension"
    out.mkdir(exist_ok=True)
    specs={r:StableCrossAxisSpec(seed,r) for r in ("E0","E2","E3")}
    pairs={r:evaluate_pair(seed,spec) for r,spec in specs.items()}
    tasks={r:abc_tasks(seed,spec) for r,spec in specs.items()}
    tasks["old"]=old_tasks(seed,specs["E0"])
    history=restore_stream(before["adaptation_stream"])
    late=shared_stream(seed,specs["E2"],(("ABC",32),),"extension",False)
    late_record=stream_record(late)
    assert physical_stream(specs["E2"],late_record)==512
    lock=dict(source_16_episode_result=sha(before_path),code={p.name:sha(p) for p in (
        Path(__file__),ROOT/"tools/v1010_common.py",ROOT/"tools/v1010_stable_world.py",
        ROOT/"tools/v1010_models.py",ROOT/"tools/v1010_planning.py",ROOT/"tools/v1010_experiment.py")})
    t,c=perf_counter(),process_time()
    results={}
    for m in ("B1","B2","B3"):
        mp=out/f"{m}.json"
        expected=dict(lock,model=m)
        if mp.exists():
            rc=read(mp)
            assert rc["lock"]==expected and sha(out/rc["checkpoint"]["file"])==rc["checkpoint"]["sha256"]
            results[m]=rc
            continue
        data=before["models"][m]
        state={}
        with measured() as metrics:
            model,tracker,gate=restore_model(src,old["checkpoints"][m],old["lock"])
            original=copy.deepcopy(model.discovered_specs)
            verified=observe(model,tracker,gate,history,specs["E2"])
            assert json.loads(json.dumps(verified,default=plain))==data["training"]
            assert assessment(model,pairs["E2"],specs["E2"])["abc_mse"]==data["after_16"]["E2"]["score"]["abc_mse"]
            def sample(ep,ml,tr):
                if ep not in (176,192):
                    return
                panel={}
                for reg,spec in specs.items():
                    score=assessment(ml,pairs[reg],spec)
                    plan=evaluate_plan(ml,tr,spec,tasks[reg],fresh_context=True)
                    lookup={(x["tag"],x["instance"]):x for x in tasks[reg]}
                    physical_plan(spec,plan,lookup)
                    panel[reg]=dict(score=score,abc=plan)
                plan=evaluate_plan(ml,tr,specs["E0"],tasks["old"],fresh_context=True)
                physical_plan(specs["E0"],plan,{(x["tag"],x["instance"]):x for x in tasks["old"]})
                state[str(ep-144)]=dict(restored_ep16_reference_verified=True,eval=panel,
                    old_return=plan,retention=retention(original,ml.discovered_specs))
            remaining=observe(model,tracker,gate,late,specs["E2"],hook=sample)
            check_split(json.loads(json.dumps(remaining,default=plain)),{int(v["slot"]) for v in specs["E2"].relations.values()})
            receipt=save_model(out,m,expected,model,tracker,gate)
        rc=dict(lock=expected,restored_checkpoint=old["checkpoints"][m],checkpoint=receipt,added_episodes=32,
                adaptation_trace=remaining,stage=state,resources=metrics)
        atomic_record(mp,rc)
        results[m]=rc
        print(f"{m}: E2 ep32/48, E0 return, and E3 transfer physically checked",flush=True)
    atomic_record(out/"analysis.json",dict(status="development_only",seed=seed,lock=lock,
        reused_prior_16_episodes="reconstructed and checked because no post-adapt checkpoint was recorded",
        additions=late_record,physical_targets=tasks,models=results,wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c))


if __name__=="__main__":
    main()
