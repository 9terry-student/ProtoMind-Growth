"""Append-only M1b developmental jobs. No independent confirmation entry point."""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.metadata
import os
from pathlib import Path
import subprocess
import time
import traceback

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

from threadpoolctl import threadpool_info, threadpool_limits

from p18_m1a.development import protected_seed_audit, write

from .depth_runs import LEARNING_BUDGET, N_GOALS, ONLINE_VARIANTS, run_world
from .legacy import legacy_world


BASE = "99bef1fb6254e4ceb3546fa5ada41b048bf29750"


def scenarios(suite):
    if suite == "depth":
        for idx in range(3):
            for k, regime in enumerate(("NO_SHIFT", "STEERABLE_PROXY", "XOR_TO_AND", "AND_TO_XOR")):
                yield 18_410_000 + 100 * k + idx, regime
    elif suite == "integration":
        for idx in range(3):
            for k, regime in enumerate(("NO_SHIFT", "STEERABLE_PROXY", "XOR_TO_AND", "AND_TO_XOR")):
                yield 18_430_000 + 100 * k + idx, regime
    elif suite == "legacy":
        for idx in range(5):
            for k, regime in enumerate(("ADV_SELECTION_BIAS", "HN5_CONFOUNDED_PRED_VS_CAUSAL",
                                        "POS_XOR", "NO_SHIFT", "SHIFT_AND_TO_XOR", "GEN_DYNAMICS_SHIFT")):
                yield 18_420_000 + 100 * k + idx, regime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=("depth", "legacy", "integration"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, help="run the first fixed cohort entries")
    args = parser.parse_args()
    if args.suite == "integration":
        def run(seed, setting):
            return run_world(seed, setting, arms=ONLINE_VARIANTS)
    else:
        run = run_world if args.suite == "depth" else legacy_world
    tasks = list(scenarios(args.suite))
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        tasks = tasks[:args.limit]
    seeds = {s for s, _ in tasks}
    assert seeds.isdisjoint(range(18_110_000, 18_340_008))
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        source = {p.name: sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
        write(args.output / "intent.json", {
            "suite": args.suite, "stage": "DEVELOPMENT_ONLY", "base": BASE, "tasks": tasks,
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "workers": 1, "library_threads": threadpool_info(), "max_concurrent_workers": 2,
            "seed_audit": protected_seed_audit(seeds), "m1a_development_seed_overlap": [],
            "source_sha256": source, "observation_action_budgets": LEARNING_BUDGET if args.suite != "legacy" else [320, 220],
            "goal_panel_n": N_GOALS if args.suite != "legacy" else 16,
            "libraries": {p: importlib.metadata.version(p) for p in ("numpy", "scipy", "scikit-learn", "psutil")},
            "development_criteria": {
                "A": "trained source -> dependent B -> qualified action in both dependent outputs, direct worlds",
                "B": "no proxy source or dependent causal approval and no wrong proxy execution, with nonzero direct coverage",
                "C": "report paired world-level one-sided lower bound for 1D, 2D and goal NI margin -0.05",
                "D": "positive same-model mask/shuffle and acquisition reuse contrasts, separate strong flat results",
                "E": "source-triggered hold and new dependent revision in both shift directions; no false source revision under the null",
                "F": "no evaluator dependency in runtime learner imports and no evaluator truth/shifts in the learner input",
            }
        })
        ledger = {}
        try:
            for i, (seed, regime) in enumerate(tasks):
                wall, cpu = time.perf_counter(), time.process_time()
                row = run(seed, regime)
                row["wall_seconds"] = time.perf_counter() - wall
                row["cpu_seconds"] = time.process_time() - cpu
                path = args.output / f"{i:03d}-{regime}-{seed}.json.gz"
                ledger[path.name] = write(path, row)
                print(path, flush=True)
        except BaseException:
            (args.output / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            write(args.output / "ledger.json", ledger)


if __name__ == "__main__":
    main()

