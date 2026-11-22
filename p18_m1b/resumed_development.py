"""Run the prioritized post-recovery development experiments, never confirmation."""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import time
import traceback

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from threadpoolctl import threadpool_info, threadpool_limits

from p18_m1a.development import protected_seed_audit, write

from .depth_runs import ONLINE_VARIANTS, run_world
from .interface_runs import run as interface_world
from .legacy_matched import run as legacy_world


def schedule():
    for j in range(6):
        yield "E1", interface_world, (18_441_000 + j,)
    for j in range(3):
        for k, regime in enumerate(("NO_SHIFT", "SHIFT_AND_TO_XOR", "STRESS")):
            yield "E2", legacy_world, (18_451_000 + 100 * k + j, regime)
    for j, regime in enumerate(("NO_SHIFT", "STEERABLE_PROXY", "XOR_TO_AND", "AND_TO_XOR")):
        yield "E3", integration, (18_461_000 + j, regime)


def integration(seed, regime):
    return run_world(seed, regime, arms=ONLINE_VARIANTS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    jobs = list(schedule())
    seed_set = {a[0] for _, _, a in jobs}
    assert len(seed_set) == len(jobs) and min(seed_set) > 18_430_302
    scout = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    ledger = {}
    with threadpool_limits(limits=1):
        write(args.out / "intent.json", {"stage": "DEVELOPMENT_ONLY", "independent_confirmation": "HOLD",
              "tasks": [[category, *values] for category, _, values in jobs], "source_sha256": scout,
              "workers": 1, "numerical_library_threads": threadpool_info(),
              "protected_freeze_seed_overlap": protected_seed_audit(seed_set)})
        try:
            for i, (category, run, values) in enumerate(jobs):
                now, clock = time.perf_counter(), time.process_time()
                row = run(*values)
                row.update(experiment=category, wall_seconds=time.perf_counter() - now, cpu_total=time.process_time() - clock)
                path = args.out / f"{i:03d}-{category}-{values[0]}.json.gz"
                ledger[path.name] = write(path, row)
                print(path, flush=True)
        except BaseException:
            (args.out / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            write(args.out / "ledger.json", ledger)


if __name__ == "__main__":
    main()
