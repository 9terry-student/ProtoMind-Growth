"""Staged CPU DEV execution using inherited provenance and atomic-write helpers."""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

from core_sfk import BUS, Child, Parent, parent_loss, scores, sensory_loss, trace_of
from world_sfk import DELAY, INTEGRATOR, MIXED, NULL, READ, STEPS, batch, paired_intervention, seed

SRC = Path(__file__).resolve().parent
STUDY = SRC.parent
REPO = STUDY.parents[1]
sys.path.insert(0, str(REPO / "research/omega_v26/krc001_neon/src"))
from infra_v26 import atomic_write_json, sha256_file

CONTRACT = STUDY / "OMEGA_V30_SFK_DEV_CONTRACT.json"
CONFIG = json.loads(CONTRACT.read_text(encoding="utf-8"))
BUDGET = CONFIG["budget"]
TARGETS = STUDY / "TARGETS_FROZEN.json"
CORE_FILES = ("world_sfk.py", "core_sfk.py", "run_sfk.py")
NATIVE = {
    "TraceParent": "trace", "WideTraceParent": "wide_trace", "OneStepState": "one",
    "PredictiveState": "predictive", "RandomState": "random", "UnrelatedState": "unrelated",
    "ShamState": "sham", "OutputOnly": "output", "Restored": "predictive",
}
COMMON_ARMS = {"PredictiveState", "OneStepState", "RandomState", "UnrelatedState", "ShamState", "Blocked", "Restored"}


def check_dev(family, root):
    roots = CONFIG["roots"]
    if "confirm" in family.lower() or any(lo <= root <= hi for lo, hi in roots["confirm_never_execute"]):
        raise ValueError("Protected confirmation boundary")
    if root not in roots["calibration"] + roots["exploration"] + roots["replication"]:
        raise ValueError("Unregistered root")


def byte_hash(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def size(model):
    return sum(param.numel() for param in model.parameters())


def train_parent(family, root, label, src, unrelated_src):
    model = Parent(label if label in ("trace", "wide_trace") else "state", root)
    choice = "unrelated" if label == "unrelated" else "source"
    examples = unrelated_src if choice == "unrelated" else src
    opt = torch.optim.Adam(model.parameters(), lr=0.009)
    start = time.process_time()
    if label != "random":
        for obs, act, trace in examples:
            opt.zero_grad()
            parent_loss(model, obs, act, label in ("predictive", "unrelated"), trace).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
    cost = time.process_time() - start
    test = batch(family, root, 131, 0, 48, domain=choice)
    with torch.no_grad():
        direct = scores(model.forecast(model.state(*test), test[1]), test[0])
    model.eval().requires_grad_(False)
    return model, {"parameters": size(model), "fit_cpu_seconds": cost, "source_test": direct,
                   "source_transitions": 0 if label == "random" else len(examples) * 16 * STEPS}


def warm_child(root, src):
    model = Child("state", root)
    opt = torch.optim.Adam(model.parameters(), lr=0.008)
    start = time.process_time()
    for obs, act, trace in src:
        opt.zero_grad()
        sensory_loss(model(obs, act, trace=trace), obs[:, 1:], act).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    return model, time.process_time() - start


@torch.no_grad()
def feature(parents, label, item, ident):
    obs, act, trace = item
    if label == "blocked":
        return None, 0.0
    parent = parents["predictive" if label in ("sham", "output") else label]
    start = time.process_time()
    state = parent.state(obs, act, trace)
    if label == "sham":
        g = torch.Generator().manual_seed(seed("sham", ident, obs.shape[0]))
        shape = state.shape
        # Normalize directions to the trained parent's global batch RMS, removing row identity.
        state_noise = torch.randn(shape, generator=g)
        state = state_noise * (state.square().mean().sqrt() / state_noise.square().mean().sqrt().clamp_min(1e-12))
    elif label == "output":
        state = torch.cat((parent.forecast(state, act), torch.zeros_like(state[..., 4:])), dim=-1)
    return state.detach(), time.process_time() - start


def prepared(pair):
    return *pair, trace_of(*pair)


def run_arm(arm, root, parents, datasets, target, warm=None):
    kind = {"TraceOnly": "trace", "Window32": "window", "MonoWide": "wide"}.get(arm, "state")
    model = copy.deepcopy(warm) if arm == "WarmGRU" else Child(kind, root)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
    train, valid, test, pair_lo, pair_hi, pair_target = datasets
    native = NATIVE.get(arm, "blocked")
    cache = {}

    def bus(mode, item, ident):
        if mode == "blocked":
            return None, 0.0
        key = (mode, ident)
        if key not in cache:
            cache[key] = feature(parents, mode, item, (root, ident))
        return cache[key]

    train_cpu = parent_cpu = 0.0
    observed = []
    restoration = None
    after_four = None
    for b in range(len(train) + 1):
        mode = "blocked" if arm == "Restored" and b < 4 else native
        if arm in ("Restored", "Blocked") and b == 4:
            after_four = byte_hash(model.state_dict().values())
            if arm == "Restored":
                restoration = {"before_update": 5, "unchanged_state_sha256": after_four,
                               "adam_steps": [int(st["step"]) for st in optimizer.state.values()]}
        with torch.no_grad():
            valid_bus, _ = bus(mode, valid, -1)
            test_bus, _ = bus(mode, test, -2)
            out = model(valid[0], valid[1], valid_bus, valid[2])
            row = {"block": b, "validation": scores(out, valid[0]),
                   "native": scores(model(test[0], test[1], test_bus, test[2]), test[0]),
                   "process_cpu_seconds": train_cpu + parent_cpu}
            if arm in COMMON_ARMS:
                real, _ = bus("predictive", test, -2)
                row["common_real"] = scores(model(test[0], test[1], real, test[2]), test[0])
                row["common_blocked"] = scores(model(test[0], test[1], None, test[2]), test[0])
        if b == len(train):
            observed.append(row)
            break
        obs, act, trace = train[b]
        routing, fetch_cpu = bus(mode, train[b], b)
        parent_cpu += fetch_cpu
        with torch.no_grad():
            row["prequential"] = scores(model(obs, act, routing, trace), obs)
        observed.append(row)
        start = time.process_time()
        for _ in range(BUDGET["target_updates_per_block"]):
            optimizer.zero_grad()
            sensory_loss(model(obs, act, routing, trace), obs[:, 1:], act).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        train_cpu += time.process_time() - start
    with torch.no_grad():
        low = model(pair_lo[0], pair_lo[1], bus(native, pair_lo, -3)[0], pair_lo[2])
        high = model(pair_hi[0], pair_hi[1], bus(native, pair_hi, -4)[0], pair_hi[2])
        delta = high[:, READ[0]] - low[:, READ[0]]
        effect = float((delta - pair_target).square().mean())
    costs = {}
    if target is not None:
        for name in ("midpoint", "strict"):
            hit = None if target[name] is None else next((i for i in range(1, len(observed))
                       if observed[i-1]["validation"]["nll"] <= target[name] and observed[i]["validation"]["nll"] <= target[name]), None)
            stop = len(train) if hit is None else hit
            costs[name] = {"time": stop, "censored": hit is None, "transitions": stop * len(train[0][0]) * STEPS,
                           "process_cpu_seconds": observed[stop]["process_cpu_seconds"]}
    record = {"curve": observed, "cost": costs, "intervention_mse": effect,
              "train_cpu_seconds": train_cpu, "training_parent_call_cpu_seconds": parent_cpu,
              "parent_feature_cache_bytes": sum(v.numel() * v.element_size() for v, _ in cache.values()),
              "child_parameters": size(model), "child_live_state_bytes_per_episode": (36 if kind == "wide" else 20)*4 if kind in ("wide","state") else (32*7*4 if kind=="window" else 2*4*4),
              "target_transitions": len(train) * len(train[0][0]) * STEPS, "restoration": restoration}
    if arm == "Restored" or arm == "Blocked":
        record["after_four_updates_state_sha256"] = after_four
    return record, model


def bundle(family, root, stage, threshold, out):
    train = [prepared(batch(family, root, 211, i, BUDGET["target_episodes_per_block"])) for i in range(BUDGET["target_blocks"])]
    valid = prepared(batch(family, root, 229, 0, 48))
    test = prepared(batch(family, root, 249, 0, 64))
    lo, hi, effect = paired_intervention(family, root)
    datasets = (train, valid, test, prepared(lo), prepared(hi), effect)
    parents, parent_rows, arms, state_files = {}, {}, {}, {}
    warm = None
    if stage != "calibration":
        source = [prepared(batch(family, root, 113, i, 16, "source")) for i in range(BUDGET["source_updates"])]
        unrelated = [prepared(batch(family, root, 127, i, 16, "unrelated")) for i in range(BUDGET["source_updates"])]
        for name in ("trace", "wide_trace", "one", "predictive", "random", "unrelated"):
            parents[name], parent_rows[name] = train_parent(family, root, name, source, unrelated)
        warm, spent = warm_child(root, source)
        parent_rows["WarmGRU"] = {"fit_cpu_seconds": spent, "source_transitions": len(source) * 16 * STEPS,
                                  "parameters": size(warm)}
    models = {}
    for arm in (("HistoryGRU",) if stage == "calibration" else CONFIG["transfer_arms"]):
        arms[arm], final = run_arm(arm, root, parents, datasets, threshold, warm)
        if arm in ("PredictiveState", "Blocked", "Restored", "HistoryGRU"):
            models[arm] = final.state_dict()
    if stage == "replication":
        path = out / f"{family}__{root}.pt"
        torch.save({"initial_rule": "zero_state_each_episode", "parents": {k: p.state_dict() for k, p in parents.items()},
                    "children": models, "torch_rng": torch.random.get_rng_state(), "root": root}, path)
        state_files = {"file": path.name, "sha256": sha256_file(path)}
    if "HistoryGRU" in arms and "Blocked" in arms:
        if arms["Blocked"]["after_four_updates_state_sha256"] != arms["Restored"]["after_four_updates_state_sha256"]:
            raise RuntimeError("Blocked and restoration weight states differ at switch")
        if [r["native"] for r in arms["HistoryGRU"]["curve"]] != [r["native"] for r in arms["Blocked"]["curve"]]:
            raise RuntimeError("Identical blocked/control paths diverged")
        for b in range(4):
            x, y = arms["Blocked"]["curve"][b], arms["Restored"]["curve"][b]
            if any(x[k] != y[k] for k in ("native", "prequential", "common_real", "common_blocked")):
                raise RuntimeError("Blocked and restoration paths diverged before switch")
    return {"arms": arms, "parents": parent_rows, "checkpoint": state_files, "test_hash": byte_hash(test[:2]),
            "train_hash": byte_hash(t for row in train for t in row[:2])}


def execute(stage, root, family, thresholds, out, prov):
    torch.set_num_threads(1)
    check_dev(family, root)
    start = time.perf_counter()
    row = {"stage": stage, "root": root, "family": family, "provenance": prov}
    try:
        if stage == "life":
            from life_sfk import life_bundle
            row.update(life_bundle(family, root, out))
        else:
            row.update(bundle(family, root, stage, thresholds.get(family), out))
    except Exception:
        row["error"] = traceback.format_exc()
    row["wall_seconds"] = time.perf_counter() - start
    atomic_write_json(out / f"{family}__{root}.json", row)
    return family, root, row.get("error")


def freeze(out):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in out.glob("*__*.json")]
    freeze_map = {}
    for family in CONFIG["families"]:
        curves = [j["arms"]["HistoryGRU"]["curve"] for j in rows if j["family"] == family]
        initial = statistics.median(row[0]["validation"]["nll"] for row in curves)
        final = statistics.median(row[-1]["validation"]["nll"] for row in curves)
        freeze_map[family] = {"initial": initial, "final": final,
                              "midpoint": (initial + final) / 2 if initial > final else None,
                              "strict": final + 0.25 * (initial-final) if initial > final else None}
    if TARGETS.exists():
        raise FileExistsError(TARGETS)
    atomic_write_json(TARGETS, {"calibration": out.name, "thresholds": freeze_map,
                               "calibration_provenance": sha256_file(out / "provenance.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibration", "exploration", "replication", "life"))
    parser.add_argument("run_id")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    if not args.run_id.isalnum():
        parser.error("Use an alphanumeric run ID")
    thresholds = {} if args.stage in ("calibration", "life") else json.loads(TARGETS.read_text(encoding="utf-8"))["thresholds"]
    if args.stage == "life":
        from life_sfk import life_jobs
        jobs = life_jobs()
    else:
        jobs = [(f, r) for f in CONFIG["families"] for r in CONFIG["roots"][args.stage]]
    for f, r in jobs:
        check_dev(f, r)
    out = STUDY / "runs" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    paths = [*(SRC / p for p in CORE_FILES), CONTRACT, Path(sys.modules["infra_v26"].__file__)]
    if args.stage == "life":
        paths.append(SRC / "life_sfk.py")
        paths.extend([STUDY / "LIFECYCLE_CONTRACT.json", REPO / "research/omega_v29_kro_neon/src/world_kro.py",
                      REPO / "research/omega_v26/krc001_neon/src/envs_v26_krc.py",
                      REPO / "research/omega_v26/krc001_neon/src/omega_v26_krc_core.py"])
    if args.stage in ("exploration", "replication"):
        paths.append(TARGETS)
    prov = {"run_id": args.run_id, "stage": args.stage, "torch": str(torch.__version__),
            "numpy": np.__version__, "python": platform.python_version(), "device": "cpu",
            "inputs": {p.relative_to(REPO).as_posix(): sha256_file(p) for p in paths}}
    atomic_write_json(out / "provenance.json", prov)
    start = time.perf_counter()
    failures = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, task in enumerate(concurrent.futures.as_completed([
            pool.submit(execute, args.stage, r, f, thresholds, out, prov) for f, r in jobs
        ]), 1):
            family, root, error = task.result()
            print(f"{idx}/{len(jobs)} {family} {root}: {'ERROR' if error else 'OK'}", flush=True)
            if error:
                failures.append({"family": family, "root": root, "error": error})
    atomic_write_json(out / "completion.json", {"stage": args.stage, "jobs": len(jobs),
                                               "failed": failures, "wall_seconds": time.perf_counter() - start})
    if failures:
        raise SystemExit(1)
    if args.stage == "calibration":
        freeze(out)


if __name__ == "__main__":
    main()
