"""Resumable per-environment study runner for v0.10.10."""
import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import contextmanager
from pathlib import Path
from threading import Event,Thread
from time import perf_counter,process_time,time
from types import SimpleNamespace

import numpy as np
import psutil
import torch

from tools.v1010_common import (
    MAIN_SCHEDULE,NAMES,ROOT,assessment,atomic_record,evaluate_pair,fit_state,
    make_model,model_resources,observe,read,restore_stream,retention,sha,
    shared_stream,stream_record,validate_stream,
)
from tools.v1010_planning import plan_execute
from tools.v1010_world import (
    STRENGTHS,CrossAxisDynamicsSpec,CrossAxisDynamicsWorld,abc_tasks,
    ghost_tasks,null_tasks,old_tasks,physical_audit,
)
from tools.v109_dev_study import eval_discovery_generalized
from track_b_origin.persistence import load_checkpoint,save_checkpoint
from track_b_v101.ghost_benchmark import truth_dormant_slots_ext

DEV_SEEDS = (2026112310100217,2026112310100333,2026112310100411,2026112310100527)
DEV_REGIMES = ("E0","E2")
CODE_PREFIX = ("tools/v1010_common.py","tools/v1010_models.py","tools/v1010_planning.py",
               "tools/v1010_world.py","tools/v1010_experiment.py")


def configure_process():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


@contextmanager
def measured():
    proc = psutil.Process()
    stop = Event()
    peak = [proc.memory_info().rss]
    def sample():
        while not stop.wait(.10):
            peak[0] = max(peak[0],proc.memory_info().rss)
    watcher = Thread(target=sample,daemon=True)
    cpu,wall = process_time(),perf_counter()
    watcher.start()
    metrics = {}
    try:
        yield metrics
    finally:
        stop.set()
        watcher.join()
        mem = proc.memory_info()
        metrics.update(cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,
                       process_rss_peak_sampled_bytes=max(peak[0],mem.rss),
                       process_rss_lifetime_high_water_bytes=getattr(mem,"peak_wset",None))


def get_cached(path,lock,make):
    if path.exists():
        result = read(path)
        if result["lock"]!=lock:
            raise ValueError(f"Stale cached input/result at {path}")
        return result["payload"]
    result = make()
    atomic_record(path,dict(lock=lock,payload=result))
    return result


def tasks_and_stream(seed, spec, lock, directory, schedule, null_episodes, with_full_eval=True):
    p = directory/f"input_{spec.regime}.json"
    def build():
        controls = dict(null=stream_record(shared_stream(seed,spec,(("ABC",null_episodes),),"null",True)),
                        held=[stream_record(s) for s in evaluate_pair(seed,spec)])
        if with_full_eval:
            controls.update(main=stream_record(shared_stream(seed,spec,schedule,"within")),
                            adaptation=stream_record(shared_stream(seed,spec,(("ABC",16),),"adapt")))
        tasks = dict(null=null_tasks(seed,spec))
        if with_full_eval:
            tasks.update(abc=abc_tasks(seed,spec),old=old_tasks(seed,spec),ghost=ghost_tasks(seed,spec))
        return dict(controls=controls,tasks=tasks,physics=physical_audit(seed,spec))
    data = get_cached(p,lock,build)
    controls = {k:[restore_stream(s) for s in v] if k=="held" else restore_stream(v)
                for k,v in data["controls"].items()}
    for k,stream in controls.items():
        if k!="held":
            validate_stream(stream)
        else:
            for seg in stream:
                validate_stream(seg)
    return data["physics"],data["tasks"],controls,sha(p)


def evaluate_plan(model, tracker, spec, tasks, policy="P4", excluded=(), fresh_context=False):
    true = {int(r["slot"]) for r in spec.relations.values()}
    records = []
    for task in tasks:
        if not task["eligible"]:
            continue
        null = task.get("null_world",False)
        world = CrossAxisDynamicsWorld(task["world_kind"],task["reset_seed"],spec,
                                       disable=task["disabled"],null_world=null)
        world.reset()
        start = np.asarray(task["start"],dtype=np.float32)
        world.obs = start[:6].copy()
        allowed = true if not null else set()
        dormant = set() if null else truth_dormant_slots_ext(spec,task["world_kind"])
        disabled_slots = {int(spec.relations[x]["slot"]) for x in task["disabled"]}
        if tracker is None:
            result = model.plan_execute(SimpleNamespace(step=world.step),start,task["horizon"],
                                        task["axis"],task["goal"],tolerance=task["tolerance"])
            result["steps"] = None
        else:
            result = plan_execute(model,tracker,world.step,start,task["horizon"],task["axis"],
                                  task["goal"],task["tolerance"],policy=policy,excluded=excluded,
                                  fresh_context=fresh_context)
        used = {s for step in (result["steps"] or []) for s in step["significant_slots"]}
        result.update(instance=task["instance"],tag=task["tag"],false_used_slots=sorted(used-allowed),
                      dormant_used_slots=sorted(used&(dormant|disabled_slots)),
                      significant_used_slots=sorted(used))
        records.append(result)
    return dict(n=len(records),success=float(np.mean([r["success"] for r in records])) if records else None,
                false_used_goal_rate=float(np.mean([bool(r["false_used_slots"]) for r in records]))
                                      if records and tracker else None,
                false_used_goals=sum(bool(r["false_used_slots"]) for r in records),
                dormant_used_goals=sum(bool(r["dormant_used_slots"]) for r in records),
                actual_goal_transitions=sum(len(r["actions"]) for r in records),records=records)


@contextmanager
def relation_shuffle(model):
    saved = {s:model.net.blocks[str(s)].detach().clone() for s in sorted(model.discovered)}
    try:
        slots = list(saved)
        with torch.no_grad():
            for i,slot in enumerate(slots):
                model.net.blocks[str(slot)].copy_(saved[slots[(i+1)%len(slots)]])
        yield
    finally:
        with torch.no_grad():
            for slot,w in saved.items():
                model.net.blocks[str(slot)].copy_(w)


def snapshot_scores(model, tracker, spec, tasks, controls, name, stage):
    result = dict(predictive=assessment(model,controls["held"],spec),
                  discovery=eval_discovery_generalized(model,spec),
                  plan=evaluate_plan(model,tracker,spec,tasks["abc"]),
                  estimated_specs=getattr(model,"discovered_specs",{}).copy())
    if name in ("B1","B2") and tracker:
        true = {int(r["slot"]) for r in spec.relations.values()}
        false = set(model.discovered)-true
        result["false_only_removal"] = (evaluate_plan(model,tracker,spec,tasks["abc"],excluded=false)
                                        if false else result["plan"])
    if name=="B2":
        result["relation_removal"] = evaluate_plan(model,tracker,spec,tasks["abc"],excluded=model.discovered)
        with relation_shuffle(model):
            result["relation_shuffle"] = evaluate_plan(model,tracker,spec,tasks["abc"])
        actual = model.cross_matrix.copy()
        try:
            model.cross_matrix.fill(0)
            result["cross_inference_removal"] = dict(
                predictive=assessment(model,controls["held"],spec),
                plan=evaluate_plan(model,tracker,spec,tasks["abc"]))
        finally:
            model.cross_matrix[:] = actual
    return result


def train_model(seed, body, name, spec, tasks, controls, config):
    state = {}
    model = make_model(name,seed,body,spec)
    if name=="B4" and "neural_steps" in config:
        model.steps_per_ep = config["neural_steps"]
    tracker,gate = fit_state(seed,model)
    def milestone(ep,model,tracker):
        if ep in config["milestones"]:
            state[str(ep)] = snapshot_scores(model,tracker,spec,tasks,controls,name,ep)
    trace = observe(model,tracker,gate,controls["main"],spec,hook=milestone)
    old = evaluate_plan(model,tracker,spec,tasks["old"])
    ghost = evaluate_plan(model,tracker,spec,tasks["ghost"],fresh_context=True)
    ghost_p0 = evaluate_plan(model,tracker,spec,tasks["ghost"],policy="P0",fresh_context=True) if tracker else None
    final = dict(old=old,ghost=ghost,ghost_p0=ghost_p0,budget=model_resources(model),
                 final_discovery=eval_discovery_generalized(model,spec))
    st = state[str(config["milestones"][-1])]
    if tracker:
        final["retention_since_post_abc"] = retention(st["estimated_specs"],model.discovered_specs)
    return dict(trace=trace,stages=state,final=final),model,tracker,gate


def train_null(seed,body,name,spec,tasks,controls):
    model = make_model(name,seed,body,spec)
    tracker,gate = fit_state(seed,model)
    trace = observe(model,tracker,gate,controls["null"],spec,null=True)
    plan = evaluate_plan(model,tracker,spec,tasks["null"])
    removal = evaluate_plan(model,tracker,spec,tasks["null"],excluded=model.discovered) if tracker else None
    return dict(trace=trace,plan=plan,relations_removed=removal,predictive=assessment(model,controls["held"],spec),
                budget=model_resources(model))


def save_model(directory,name,lock,model,tracker,gate):
    path = directory/"checkpoints"/f"{name}.pt"
    path.parent.mkdir(exist_ok=True)
    save_checkpoint(path,dict(lock=lock,model=model,tracker=tracker,gate=gate),"cpu")
    digest = sha(path)
    atomic_record(path.with_suffix(".sha256.json"),dict(file=path.name,bytes=path.stat().st_size,sha256=digest))
    return dict(file=path.relative_to(directory).as_posix(),sha256=digest)


def restore_model(directory,rec,lock):
    path = directory/rec["file"]
    meta = read(path.with_suffix(".sha256.json"))
    if rec["sha256"]!=sha(path) or meta["sha256"]!=rec["sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    state = load_checkpoint(path,"cpu")
    if state["lock"]!=lock:
        raise ValueError(f"Checkpoint lock mismatch: {path}")
    return state["model"],state["tracker"],state["gate"]


def run_adaptation(seed,body,regimes,directory,all_tasks,all_controls):
    e0,mod = CrossAxisDynamicsSpec(seed,"E0"),CrossAxisDynamicsSpec(seed,"E2")
    stored = regimes["E0"]["checkpoints"]
    out = {}
    for name,rec in stored.items():
        with measured() as timings:
            model,tracker,gate = restore_model(directory,rec,regimes["E0"]["lock"])
            baseline_specs = copy.deepcopy(model.discovered_specs)
            zero = {
                reg:dict(predictive=assessment(model,all_controls[reg]["held"],CrossAxisDynamicsSpec(seed,reg)),
                         abc=evaluate_plan(model,tracker,CrossAxisDynamicsSpec(seed,reg),all_tasks[reg]["abc"],fresh_context=True))
                for reg in all_tasks if reg!="E0"
            }
            initial_e0 = evaluate_plan(model,tracker,e0,all_tasks["E0"]["abc"],fresh_context=True)
            trace = observe(model,tracker,gate,all_controls["E2"]["adaptation"],mod)
            after = dict(predictive=assessment(model,all_controls["E2"]["held"],mod),
                         abc=evaluate_plan(model,tracker,mod,all_tasks["E2"]["abc"],fresh_context=True),
                         discovery=eval_discovery_generalized(model,mod))
            ret = dict(predictive=assessment(model,all_controls["E0"]["held"],e0),
                       abc=evaluate_plan(model,tracker,e0,all_tasks["E0"]["abc"],fresh_context=True),
                       old=evaluate_plan(model,tracker,e0,all_tasks["E0"]["old"],fresh_context=True))
            out[name] = dict(zero_adapt=zero,sixteen_episode_adapt=after,adapt_trace=trace,
                             return_e0=ret,pre_adapt_e0_plan=initial_e0,
                             memory=retention(baseline_specs,model.discovered_specs) if tracker else None,
                             timings=timings)
    return out


def launch_world(seed,body,output,config,study_lock):
    t0,c0 = perf_counter(),process_time()
    path = output/"runs"/f"s{seed}.json"
    parts = output/"world_cache"/f"s{seed}"
    parts.mkdir(parents=True,exist_ok=True)
    lock = dict(study_lock,seed=seed,body=body,
                bootstrap_sha256=sha(ROOT/"evidence/v09/checkpoints"/f"model{body}.pt"))
    if path.exists():
        previous = read(path)
        if previous["lock"]!=lock:
            raise ValueError(f"Lock mismatch on completed run {path}")
        for output_regime in previous["regimes"].values():
            for rec in output_regime["checkpoints"].values():
                if sha(parts/rec["file"])!=rec["sha256"]:
                    raise ValueError(f"Checkpoint failure on completed run {path}")
        return dict(seed=seed,cached=True,wall_seconds=previous["wall_seconds"],cpu_seconds=0)
    all_tasks,all_controls,records = {},{},{}
    null_only = config.get("null_only",False)
    for reg in config["regimes"]:
        part_lock = dict(lock,regime=reg)
        spec = CrossAxisDynamicsSpec(seed,reg)
        physics,tasks,controls,inputs_digest = tasks_and_stream(
            seed,spec,part_lock,parts,config["schedule"],config["null_episodes"],not null_only)
        all_tasks[reg],all_controls[reg] = tasks,controls
        part_path = parts/f"result_{reg}.json"
        def collect():
            work = dict(lock=part_lock,models={},null={},checkpoints={},input_sha256=inputs_digest,
                        physics=physics,eligibility={k:[t["eligible"] for t in v] for k,v in tasks.items()})
            if not null_only:
                for name in config["main_models"]:
                    with measured() as timings:
                        row,model,tracker,gate = train_model(seed,body,name,spec,tasks,controls,config)
                        if (reg=="E0" and name!="B5") or (reg!="E0" and name in ("B1","B2")):
                            work["checkpoints"][name] = save_model(parts,f"{reg}_{name}",part_lock,model,tracker,gate)
                    row["timings"] = timings
                    work["models"][name] = row
            if reg in config["null_regimes"]:
                for name in config["null_models"]:
                    with measured() as timings:
                        row = train_null(seed,body,name,spec,tasks,controls)
                    row["timings"] = timings
                    work["null"][name] = row
            return work
        records[reg] = get_cached(part_path,part_lock,collect)
    adaptation = (run_adaptation(seed,body,records,parts,all_tasks,all_controls)
                  if config.get("adaptation",True) else {})
    job = dict(lock=lock,regimes=records,adaptation=adaptation,cpu_seconds=process_time()-c0,
               wall_seconds=perf_counter()-t0,finished_at_unix=time(),
               physical_transitions=dict(
                   main_stream=sum(len(c.get("main",[]))*16 for c in all_controls.values()),
                   null_stream=sum(len(c["null"])*16 for c in all_controls.values()),
                   adapt_stream=sum(len(c.get("adaptation",[]))*16 for c in all_controls.values()),
                   held_eval_transitions=sum(sum(len(s) for s in c["held"])*16 for c in all_controls.values()),
                   note="Shared stream generation. Cached inputs and realised plan transitions accounted separately."),
               process_peak_working_set_bytes=getattr(psutil.Process().memory_info(),"peak_wset",None))
    path.parent.mkdir(exist_ok=True)
    atomic_record(path,job)
    return {k:job[k] for k in ("cpu_seconds","wall_seconds")} | dict(seed=seed,cached=False)


def study_configuration(args):
    v109_audit = read(ROOT/"results/v1010_development/v109_baseline_audit.json")
    excluded = set(v109_audit["prior_excluded_seeds"])
    if args.mode=="development":
        if set(DEV_SEEDS)&excluded:
            raise ValueError("Development seed overlap")
        config = dict(schedule=[list(s) for s in MAIN_SCHEDULE],milestones=[112,128],
                      regimes=list(DEV_REGIMES),main_models=list(NAMES),null_models=["B0","B1","B2","B3","B5"],
                      null_regimes=["E0","E2"],null_episodes=32,adaptation=True)
        lock = dict(mode=args.mode,code={p:sha(ROOT/p) for p in CODE_PREFIX},config=config)
        return config,lock,DEV_SEEDS
    fpath = ROOT/"docs/v1010_confirmation_freeze.json"
    spath = ROOT/"docs/v1010_confirmation_seeds.json"
    freeze,registry = read(fpath),read(spath)
    if freeze.get("status")!="FROZEN" or registry.get("freeze_sha256")!=sha(fpath):
        raise ValueError("Confirmation requires completed freeze and new bound seed registry")
    for file,digest in freeze["files"].items():
        if sha(ROOT/file)!=digest:
            raise ValueError(f"Frozen code changed: {file}")
    lane = "null" if args.mode=="null-confirmation" else "primary"
    seeds = registry[lane]
    if len(seeds)!=len(set(seeds)) or set(seeds)&set(freeze["excluded_seeds"]) or not all(10**12<=s<2**63 for s in seeds):
        raise ValueError("Invalid independent confirmatory seeds")
    if set(registry["primary"])&set(registry["null"]):
        raise ValueError("Primary and Null independent draws overlap")
    config=freeze["execution"][lane]
    lock = dict(mode=args.mode,freeze_sha256=sha(fpath),config=config)
    return config,lock,seeds


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("development","confirmation","null-confirmation"))
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",default=1,type=int,choices=(1,2))
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    if os.getenv("OMP_NUM_THREADS")!="1" or os.getenv("MKL_NUM_THREADS")!="1":
        parser.error("Set OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1")
    if args.mode!="development" and args.limit is not None:
        parser.error("The independent draw may only run its full bound registry")
    config,lock,seeds=study_configuration(args)
    if args.limit:
        seeds=seeds[:args.limit]
    configure_process()
    args.out.mkdir(parents=True,exist_ok=True)
    wall,cpu = perf_counter(),process_time()
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=configure_process) as pool:
        pending={pool.submit(launch_world,s,i%5,args.out,config,lock):s for i,s in enumerate(seeds)}
        for task in as_completed(pending):
            row=task.result()
            results.append(row)
            print(f"{len(results)}/{len(seeds)} seed={row['seed']} cached={row['cached']} wall={row['wall_seconds']:.1f}s",flush=True)
    atomic_record(args.out/"launcher_cost.json",dict(mode=args.mode,workers=args.workers,seeds=list(seeds),
                   elapsed_wall_seconds=perf_counter()-wall,parent_cpu_seconds=process_time()-cpu,
                   completed_worker_cpu_seconds=sum(r["cpu_seconds"] for r in results),results=results))


if __name__=="__main__":
    main()
