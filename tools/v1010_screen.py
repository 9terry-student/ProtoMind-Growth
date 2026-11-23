"""Small fresh-seed E-A2 screen. This module has no confirmation entry point."""
import argparse
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter, process_time

import psutil
import torch

from tools.v1010_common import (
    ROOT, assessment, atomic_record, evaluate_pair, fit_state, make_model,
    model_resources, observe, read, sha, shared_stream, stream_record, validate_stream,
)
from tools.v1010_world import CrossAxisDynamicsSpec, abc_tasks, physical_audit

SCREEN_SEEDS = (2026112310100013, 2026112310100041, 2026112310100107, 2026112310100139)
REGIMES = ("E0","E2","E3")
MODELS = ("B0","B1","B2","B3","B2_no_cross")
REAL = (("old",8),("A",8),("B",8),("C",8),("ABC",8))
NULL = (("ABC",32),)


def digest():
    return {p:sha(ROOT/p) for p in ("tools/v1010_world.py","tools/v1010_models.py",
                                         "tools/v1010_common.py","tools/v1010_screen.py")}


def screen(seed,body,directory):
    path = directory/f"s{seed}.json"
    lock = dict(seed=seed,body=body,code=digest(),stage="development_screen_v1",
                bootstrap_sha256=sha(ROOT/"evidence/v09/checkpoints"/f"model{body}.pt"))
    if path.exists():
        row = read(path)
        if row["lock"]!=lock:
            raise ValueError(f"Lock mismatch at {path}")
        return row
    wall,cpu = perf_counter(),process_time()
    worlds = {}
    for regime in REGIMES:
        spec = CrossAxisDynamicsSpec(seed,regime)
        physics = physical_audit(seed,spec)
        targets = abc_tasks(seed,spec)
        held = evaluate_pair(seed,spec)
        worlds[regime] = dict(physics=physics,abc_tasks=targets,groups={})
        for group,schedule in (("real",REAL),("null",NULL)):
            shared = shared_stream(seed,spec,schedule,f"screen-{group}",null_world=group=="null")
            validate_stream(shared)
            results = {}
            for name in MODELS:
                t = process_time()
                model = make_model(name,seed,body,spec)
                tracker,gate = fit_state(seed,model)
                trace = observe(model,tracker,gate,shared,spec,null=group=="null")
                scores = assessment(model,held,spec)
                results[name] = dict(scores=scores,trace=trace,resource=model_resources(model),
                                  model_cpu_seconds=process_time()-t)
            worlds[regime]["groups"][group] = dict(stream=stream_record(shared),models=results)
    proc = psutil.Process()
    result = dict(lock=lock,worlds=worlds,wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
                  process_peak_working_set_bytes=proc.memory_info().peak_wset if os.name=="nt" else proc.memory_info().rss)
    atomic_record(path,result)
    return result


def summarize(rows):
    summary = dict(n=len(rows),independent_unit="development_environment",regimes={})
    for regime in REGIMES:
        summary["regimes"][regime] = dict(eligible_worlds=sum(
            any(t["eligible"] for t in row["worlds"][regime]["abc_tasks"]) for row in rows),groups={})
        for group in ("real","null"):
            models = {}
            for name in MODELS:
                sr = [r["worlds"][regime]["groups"][group]["models"][name] for r in rows]
                models[name] = dict(
                    base_mse_mean=mean(x["scores"]["base_mse"] for x in sr),
                    abc_mse_mean=mean(x["scores"]["abc_mse"] for x in sr),
                    ever_false_envs=sum(x["trace"]["any_false_approval"] for x in sr),
                    end_slot_fpr=mean(x["trace"]["end_slot_fpr"] for x in sr),
                    ever_slot_fpr=mean(x["trace"]["ever_slot_fpr"] for x in sr),
                    mean_true_edges=mean(x["scores"].get("detected_true_edges",0) for x in sr),
                    mean_false_edges=mean(x["scores"].get("detected_false_edges",0) for x in sr),
                    median_cpu=median(x["model_cpu_seconds"] for x in sr))
            summary["regimes"][regime]["groups"][group]=models
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=ROOT/"results/v1010_development/screen_v1")
    args = ap.parse_args()
    if os.environ.get("OMP_NUM_THREADS")!="1" or os.environ.get("MKL_NUM_THREADS")!="1":
        raise SystemExit("Set OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    args.out.mkdir(parents=True,exist_ok=True)
    archive = read(ROOT/"results/v1010_development/v109_baseline_audit.json")
    assert not set(SCREEN_SEEDS)&set(archive["prior_excluded_seeds"])
    rows = []
    for index,seed in enumerate(SCREEN_SEEDS):
        row = screen(seed,index%5,args.out)
        rows.append(row)
        print(f"{index+1}/{len(SCREEN_SEEDS)} Development seed {seed} wall {row['wall_seconds']:.1f}s",flush=True)
    atomic_record(args.out/"summary.json",summarize(rows))


if __name__=="__main__":
    main()
