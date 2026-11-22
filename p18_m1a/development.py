"""Run development suites into new, append-only experiment directories."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from threadpoolctl import threadpool_info, threadpool_limits

from .causal_experiment import run_world
from .depth_experiment import run_depth
from .legacy_experiment import SETTINGS, mixed, ordinary


def write(path, value):
    data = json.dumps(value, sort_keys=False, allow_nan=False, separators=(",", ":")).encode()
    tmp = path.with_suffix(path.suffix + ".partial")
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    with tmp.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.rename(path)
    return hashlib.sha256(data).hexdigest()


def jobs(suite):
    if suite == "causal":
        for j in range(12):
            for k, regime in enumerate(("DIRECT_2D", "STEERABLE_PROXY", "PASSIVE_PROXY")):
                yield run_world, (18_310_000 + 100 * k + j, regime)
    elif suite == "depth":
        for j in range(12):
            yield run_depth, (18_320_000 + j,)
    elif suite == "revision":
        for j in range(8):
            yield run_depth, (18_340_000 + j, False, False)
    elif suite == "revision-replay":
        for j in range(12):
            yield run_depth, (18_320_000 + j, False, False)
    elif suite == "legacy":
        for j in range(8):
            for k, label in enumerate(("ADV_SELECTION_BIAS", "HN5_CONFOUNDED_PRED_VS_CAUSAL", "POS_XOR")):
                yield ordinary, (18_330_000 + 100 * k + j, label)
            yield mixed, (18_331_000 + j, "REFERENCE", "NO_SHIFT")
            for label in SETTINGS:
                shift = "SHIFT_AND_TO_XOR" if j % 2 == 0 else "SHIFT_XOR_TO_AND"
                yield mixed, (18_332_000 + j, label, shift)


def protected_seed_audit(seeds):
    roots = ("p18_self_inquiry", "p18_v6", "p18_v7", "p18_v8", "p18_v9_e2", "p18_m0_unified", "p18_m01_safety")
    receipt = {}
    for root in roots:
        inputs = sorted(Path(root, "artifacts").glob("CONFIRMATION_FREEZE*.json"))
        if len(inputs) != 1:
            raise ValueError(f"expected a frozen seed manifest for {root}")
        raw = inputs[0].read_bytes()
        stack = [json.loads(raw)]
        integers = set()
        while stack:
            value = stack.pop()
            if isinstance(value, int) and not isinstance(value, bool):
                integers.add(value)
            elif isinstance(value, list):
                stack.extend(value)
            elif isinstance(value, dict):
                stack.extend(value.values())
        overlap = sorted(seeds & integers)
        receipt[str(inputs[0])] = {"sha256": hashlib.sha256(raw).hexdigest(), "overlap": overlap}
        if overlap:
            raise ValueError(f"development seed intersects frozen data in {inputs[0]}")
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=("causal", "depth", "revision", "revision-replay", "legacy"))
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    tasks = list(jobs(opts.suite))
    seeds = {args[0] for _, args in tasks}
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    opts.out.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        write(opts.out / "intent.json", {
            "label": "DEVELOPMENT_ONLY", "suite": opts.suite, "tasks": [args for _, args in tasks],
            "seed_audit": protected_seed_audit(seeds), "workers": 1, "library_threads": threadpool_info(),
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {p: importlib.metadata.version(p) for p in ("numpy", "scipy", "scikit-learn", "psutil")},
            "base": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "source_sha256": source,
        })
        ledger = {}
        try:
            for idx, (run, args) in enumerate(tasks):
                start, cpu = time.perf_counter(), time.process_time()
                result = run(*args)
                result["wall_seconds"] = time.perf_counter() - start
                result["cpu_seconds"] = time.process_time() - cpu
                path = opts.out / f"{idx:03d}-{args[0]}.json.gz"
                ledger[path.name] = write(path, result)
                print(path, flush=True)
        except BaseException:
            (opts.out / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            write(opts.out / "ledger.json", ledger)


if __name__ == "__main__":
    main()
