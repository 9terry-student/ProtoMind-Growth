"""CPU DEV runner using pinned environment, intervention, and atomic result helpers."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

from core_v27 import LEGACY_SRC, OmegaV27
from envs_v26_krc import LOCKED_CONFIRM_ROOTS, LOCKED_CONFIRM_WORLDS, trajectory_sha256
from infra_v26 import atomic_write_json, sha256_file
from krc_interventions_v26 import run_krc_probe_intervention
from lineage_v27 import lineage_effects
from world_v27 import INTERLEAVED, K1, K1_MATCHED, K1_UNSEEN, collect

HERE = Path(__file__).resolve().parent
CONTRACT_PATH = HERE.parent / "OMEGA_V27_DEV_CONTRACT.json"
ARMS = {
    "single36": (36, 1, None, "KRC_Unified", "aux"),
    "single108": (108, 1, None, "KRC_Unified", "aux"),
    "parallel36": (36, 2, None, "KRC_Unified", "aux"),
    "parallel108": (108, 2, None, "KRC_Unified", "aux"),
    "parallel_budget108": (108, 2, 5, "KRC_Unified", "aux"),
    "nocomp108": (108, 1, None, "KRC_NoComposition", "aux"),
    "mono108": (108, 1, None, "Monolithic_ActiveMatched", "aux"),
    "direct36": (36, 1, None, "KRC_Unified", "direct"),
    "orthogonal36": (36, 1, None, "KRC_Unified", "orthogonal"),
    "convex36": (36, 1, None, "KRC_Unified", "convex"),
    "mono36": (36, 1, None, "Monolithic_ActiveMatched", "aux"),
    "witness36": (36, 1, None, "KRC_Unified", "aux"),
}
TIMING_FILES = ["run_v27.py", "core_v27.py", "world_v27.py", "lifecycle_v27.py", "lineage_v27.py"]


def assert_dev(family, root, contract):
    lower, upper = contract["sealed_confirm_range_inclusive"]
    if (root in LOCKED_CONFIRM_ROOTS or lower <= root <= upper or family in LOCKED_CONFIRM_WORLDS
        or family in contract["sealed_confirm_worlds"] or "confirm" in family.lower()):
        raise ValueError("Sealed DEV boundary")
    if root not in set(contract["new_dev"] + contract["legacy_dev"]):
        raise ValueError("Unregistered root")


def metrics(model, batch):
    return model.evaluate_batch(batch["obs"], batch["act"])


def run_passive(root, family, arm, *, isolate_probe_rng=False):
    blocks, slots, cap, base, mechanism = ARMS[arm]
    model = OmegaV27(root, base, hold_slots=slots, hold_cap=cap, mechanism=mechanism, witness=arm == "witness36")
    fixed = {"native": collect(family, root, 501, 0, n_episodes=8)}
    if family == K1:
        fixed.update(
            matched=collect(K1_MATCHED, root, 851, 0, n_episodes=8),
            unseen=collect(K1_UNSEEN, root, 861, 0, n_episodes=8, mode="eval_c13_c24"),
            late=collect(family, root, 504, 24, n_episodes=8)
        )
    if family == INTERLEAVED:
        fixed.update(
            matched=collect(family, root, 851, 0, n_episodes=8, eval_context=3),
            unseen=collect(family, root, 861, 0, n_episodes=8, eval_context="unseen")
        )
    if family == "E3_counterexample_local":
        fixed.update(
            unchanged=collect(family, root, 513, 0, n_episodes=8, eval_context="eval_m2", mode="eval_m2"),
            changed=collect(family, root, 512, 18, n_episodes=8, eval_context="eval_m1_post", mode="eval_m1")
        )

    curves = []
    trajectories = []
    checkpoints = {}
    for block in range(blocks + 1):
        if block == 0 or block % 12 == 0:
            curves.append({"block": block, "evaluations": {k: metrics(model, v) for k, v in fixed.items()}})
        if family == K1 and block in (0, 36, blocks):
            modes = ("Normal", "Knowledge_Blocked") if model.cfg.enable_mediation else ("Normal",)
            with torch.random.fork_rng(devices=[]) if isolate_probe_rng else nullcontext():
                checkpoints[str(block)] = run_krc_probe_intervention(
                    model, K1_MATCHED, root, n_probe_blocks=8, probe_stream=801, eval_stream=851, modes=modes,
                )
        if block == blocks:
            break
        train = collect(family, root, 101, block)
        val = collect(family, root, 151, block, n_episodes=3)
        trajectories.append([trajectory_sha256([train]), trajectory_sha256([val])])
        model.train_lifetime_block(train["obs"], train["act"], val["obs"], val["act"])

    first = next((e["block"] for e in model.event_log if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE"
                  and e["depth"] >= 2), None)
    return {
        "blocks": blocks, "trajectory_per_block": trajectories, "fixed_sha": {k: trajectory_sha256([v]) for k, v in fixed.items()},
        "curve": curves, "adaptation": checkpoints, "hold_trace": model.hold_trace, "hold_updates": model.hold_updates,
        "time_to_depth2": first if first is not None else blocks, "depth2_censored": first is None,
        "event_counts": model.event_counts, "event_log": model.event_log, "witness_trace": model.witness_trace,
        "components": {k: model.evaluate_components(v["obs"], v["act"]) for k, v in fixed.items()},
        "lineage": {k: lineage_effects(model, v) for k, v in fixed.items()},
        "resources": model.get_resource_accounting(),
        "witness_anchor_bytes": 4 * sum(p.numel() for modules in model.witness_anchors.values() for m in modules for p in m.parameters()),
    }


def jobs_for(stage, contract):
    roots = contract["new_dev"]
    if stage == "single":
        return [(f, a, r) for f in (K1, INTERLEAVED) for a in ("single36", "single108") for r in roots]
    if stage == "rng":
        return [(K1, "single108", r) for r in roots]
    if stage == "timing":
        return [(f, a, r) for f in (K1, INTERLEAVED)
                for a in ("parallel36", "parallel108", "parallel_budget108", "nocomp108", "mono108") for r in roots]
    if stage == "combine":
        return [(K1, a, r) for a in ("direct36", "orthogonal36", "convex36", "mono36") for r in roots]
    if stage == "regression":
        return [(f, a, r) for f in ("E1_dense_monolithic", "V3_chaotic_unlearnable", "E5_null_noise")
                for a in ("single36", "orthogonal36", "convex36", "mono36") for r in contract["legacy_dev"]]
    if stage == "witness":
        return [("E3_counterexample_local", a, r) for a in ("single36", "witness36") for r in roots]
    if stage == "audit":
        return [(K1, "audit", r) for r in contract["legacy_dev"]]
    if stage == "inquiry":
        return [(f, "inquiry", r) for f in contract["inquiry"]["families"] for r in roots]
    raise ValueError(stage)


def work(spec):
    stage, family, arm, root, output, provenance = spec
    torch.set_num_threads(1)
    start = time.perf_counter()
    result = {"stage": stage, "family": family, "arm": arm, "root": root, "provenance": provenance}
    try:
        if stage == "audit":
            from audit_v27 import run_audit
            result.update(run_audit(root))
        elif stage == "inquiry":
            from inquiry_v27 import run_inquiry
            result.update(run_inquiry(family, root))
        else:
            result.update(run_passive(root, family, arm, isolate_probe_rng=stage == "rng"))
    except Exception:
        result["error"] = traceback.format_exc()
    result["wall_seconds"] = time.perf_counter() - start
    atomic_write_json(output, result)
    return (family, arm, root, result.get("error"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("single", "timing", "combine", "regression", "witness", "audit", "inquiry", "rng"))
    parser.add_argument("run_id")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    if not args.run_id.isalnum():
        parser.error("run_id must be alphanumeric")
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    jobs = jobs_for(args.stage, contract)
    for family, _, root in jobs:
        assert_dev(family, root, contract)
    inputs = list(TIMING_FILES)
    if args.stage == "audit":
        inputs.append("audit_v27.py")
    if args.stage == "inquiry":
        inputs.append("inquiry_v27.py")
    files = [HERE / name for name in inputs] + sorted(LEGACY_SRC.glob("*.py")) + [CONTRACT_PATH]
    if args.stage == "rng":
        files.append(HERE.parent / "OMEGA_V27_RNG_FOLLOWUP_CONTRACT.json")
    hashes = {p.name: sha256_file(p) for p in files}
    joined = json.dumps(hashes, sort_keys=True).encode()
    provenance = {"run_id": args.run_id, "device": "cpu", "torch": str(torch.__version__), "numpy": np.__version__,
                  "python": platform.python_version(), "sha256": hashes, "bundle_sha256": hashlib.sha256(joined).hexdigest()}
    directory = HERE.parent / "runs" / args.run_id
    directory.mkdir(parents=True, exist_ok=False)
    specs = [(args.stage, f, a, r, directory / f"{f}__{a}__{r}.json", provenance) for f, a, r in jobs]
    atomic_write_json(directory / "provenance.json", provenance)
    failures = []
    start = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, spec) for spec in specs]
        for i, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            family, arm, root, error = future.result()
            if error:
                failures.append({"family": family, "arm": arm, "root": root, "error": error})
            print(f"{i}/{len(specs)} {family} {arm} {root} {'ERROR' if error else 'OK'}", flush=True)
    atomic_write_json(directory / "completion.json", {
        "stage": args.stage, "jobs": len(specs), "failed": failures, "wall_seconds": time.perf_counter() - start,
    })
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
