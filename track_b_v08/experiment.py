"""Locked new-seed v0.8 goal planning comparisons and ablations."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v06.experiment import SEEDS, load_v05_frozen_checkpoint
from track_b_v06.loop import file_sha256
from .loop import CONDITIONS, AdaptiveLoop
from track_b_v071.loop import MechanismLoop
from .evaluation import evaluate

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = Path(__file__).with_name("protocol.json")
SCENARIOS = {
    "E5": [("E5", 36)], "E5-Null": [("E5-Null", 36)],
    "E5-Shift": [("E5-Shift", 36)], "E5-Changed": [("E5-Changed", 36)],
    "Switch-Changed": [("E5", 12), ("E5-Changed", 24), ("E5", 24)],
    "Switch-Null": [("E5", 12), ("E5-Null", 24), ("E5", 24)],
}
STAGE_OFFSETS = {"development": 3250000, "confirmation": 7250000, "test": 10250000}


def code_digest():
    files = sorted(p for folder in ("track_b_origin", "track_b_v02", "track_b_v03",
                                    "track_b_v04", "track_b_v05", "track_b_v06", "track_b_v07", "track_b_v071", "track_b_v08")
                   for p in (ROOT / folder).rglob("*.py") if "tests" not in p.parts)
    digest = hashlib.sha256()
    for p in files:
        digest.update(p.relative_to(ROOT).as_posix().encode())
        digest.update(p.read_bytes())
    digest.update(PROTOCOL_PATH.read_bytes())
    return digest.hexdigest()


def evaluation_seed(stage, scenario_index, seed_index):
    return STAGE_OFFSETS[stage] + SEEDS[seed_index][1] + scenario_index * 1000


def trajectory_digest(loop):
    digest = hashlib.sha256()
    for ep in loop.episodes:
        for arr in (ep.history, ep.actions, ep.outcomes):
            digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


METRICS=("goal_success_rate","reachable_goal_success_rate","final_goal_error_mean","oracle_planning_loss",
    "goal_planning_rows","goal_plan_calls","goal_comparison_rows","environment_actions","one_step_mse",
    "probe_actions","probe_compute_rows","validation_calls","early_validation_calls")

def aggregate(rows):
    result={}
    for scenario in sorted({r['scenario'] for r in rows}):
        group=[r for r in rows if r['scenario']==scenario]
        by={}
        for condition in sorted({r['condition'] for r in group}):
            selected=sorted([r for r in group if r['condition']==condition],key=lambda r:r['seed_index'])
            by[condition]={}
            for metric in METRICS:
                values=[r['metrics'].get(metric) for r in selected]
                if any(v is None for v in values):continue
                by[condition][metric]=dict(mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)) if len(values)>1 else 0.,per_seed=values)
        paired={}
        if 'I' in by:
            improved={r['seed_index']:r for r in group if r['condition']=='I'}
            for condition in by:
                if condition=='I':continue
                controls={r['seed_index']:r for r in group if r['condition']==condition}
                paired['I_vs_'+condition]={}
                for metric in METRICS:
                    if metric not in by['I'] or metric not in by[condition]:continue
                    diff=[improved[s]['metrics'][metric]-controls[s]['metrics'][metric] for s in sorted(improved.keys()&controls.keys())]
                    paired['I_vs_'+condition][metric]=dict(mean_delta=float(np.mean(diff)),per_seed_delta=diff)
        result[scenario]=dict(by_condition=by,paired=paired)
    return result


def run_suite(out, stage, checkpoint_root, seeds=(0, 1, 2), conditions=CONDITIONS,
              scenarios=tuple(SCENARIOS), resume=False, stop=False, verify_resume=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    lock = dict(protocol=protocol, code_sha256=code_digest(), stage=stage,
                seeds=list(seeds), conditions=list(conditions), scenarios=list(scenarios),
                python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                device="cpu")
    if stage=="confirmation":
        freeze=json.loads((ROOT/"docs/v08_confirmation_freeze.json").read_text())
        if freeze["code_sha256"]!=lock["code_sha256"]:raise ValueError("Confirmation policy not frozen")
    lock_file = out / "execution_lock.json"
    if not lock_file.exists():
        write_json(out/"seed_registry.json",dict(stage=stage,rows=[dict(scenario=name,seed_index=i,
            seed=evaluation_seed(stage,list(SCENARIOS).index(name),i)) for name in scenarios for i in seeds]))
    if lock_file.exists():
        if json.loads(lock_file.read_text(encoding="utf-8")) != lock:
            raise ValueError("Existing output lock differs; use a new output directory")
        if not (resume or stop):
            raise FileExistsError("Output already exists; use explicit --resume")
    else:
        write_json(lock_file, lock)
    rows, resume_checks = [], []
    started = perf_counter()
    for name in scenarios:
        sc_idx = list(SCENARIOS).index(name)
        schedule = SCENARIOS[name]
        for seed_index in seeds:
            seed = evaluation_seed(stage, sc_idx, seed_index)
            for condition in conditions:
                rid = f"{name}_seed{seed_index}_{condition}"
                result_file = out / "runs" / (rid + ".json")
                ckpt = out / "checkpoints" / (rid + ".pt")
                result_file.parent.mkdir(exist_ok=True)
                if resume and result_file.exists():
                    res = json.loads(result_file.read_text(encoding="utf-8"))
                else:
                    def make_loop():
                        model, cells, edges, path, sha = load_v05_frozen_checkpoint(seed_index, Path(checkpoint_root))
                        cls=MechanismLoop if condition in ("D","I") else AdaptiveLoop
                        return cls(condition, model, cells, edges, path, sha, seed,
                            validate_every_episodes=4, static_warmup_episodes=16,
                            probe_budget=4)
                    loop = make_loop()
                    res = loop.run_schedule(schedule, checkpoint_path=ckpt,
                        stop_after_episodes=sum(n for _, n in schedule)//2 if stop else None,
                        resume=resume)
                    if stop:
                        print(rid + " STOPPED", flush=True)
                        continue
                    res=evaluate(loop,res)
                    res.update(scenario=name, seed_index=seed_index, eval_seed=seed, stage=stage,
                               code_sha256=lock["code_sha256"])
                    res["integrity"]["trajectory_sha256"] = trajectory_digest(loop)
                    # Independently replay stop + resume in fresh instances, same CPU/runtime.
                    if verify_resume:
                        verify_file = out / "resume_checkpoints" / (rid + ".pt")
                        partial = make_loop()
                        partial.run_schedule(schedule, checkpoint_path=verify_file,
                                             stop_after_episodes=sum(n for _, n in schedule)//2)
                        restored = make_loop()
                        again = restored.run_schedule(schedule, checkpoint_path=verify_file, resume=True)
                        again = evaluate(restored, again)
                        exact = (trajectory_digest(restored) == res["integrity"]["trajectory_sha256"]
                                 and again["episode_logs"] == res["episode_logs"]
                                 and again["probe"] == res["probe"]
                                 and again["monitor_summary"] == res["monitor_summary"]
                                 and again["mechanism"] == res["mechanism"])
                        check = dict(run=rid, exact=exact)
                        resume_checks.append(check)
                        write_json(out / "resume_verification.json", resume_checks)
                        if not exact:
                            raise AssertionError("Resume mismatch: " + rid)
                    write_json(result_file, res)
                rows.append(res)
                print(f"{rid} success={res['metrics']['goal_success_rate']:.4f} mse={res['metrics']['one_step_mse']:.6f}", flush=True)
    if stop:
        return
    write_json(out / "summary.json", dict(stage=stage, code_sha256=lock["code_sha256"],
        scenarios=aggregate(rows), runs=len(rows), suite_wall_seconds=perf_counter()-started))
    flat = [dict(scenario=r["scenario"], seed=r["seed_index"], eval_seed=r["eval_seed"],
                 condition=r["condition"], **{k: v for k,v in r["metrics"].items()
                   if not isinstance(v, (dict,list))}) for r in rows]
    with (out / "per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=STAGE_OFFSETS, required=True)
    p.add_argument("--checkpoint-root", type=Path, default=ROOT / "evidence/formal")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop", action="store_true")
    p.add_argument("--verify-resume", action="store_true")
    args = p.parse_args()
    run_suite(args.out, args.stage, args.checkpoint_root, tuple(args.seeds), tuple(args.conditions),
              tuple(args.scenarios), args.resume, args.stop, args.verify_resume)


if __name__ == "__main__":
    main()
