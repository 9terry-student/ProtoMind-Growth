"""Write one independently recoverable ledger per development world."""
import argparse
import os
from pathlib import Path
import traceback

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

from threadpoolctl import threadpool_info, threadpool_limits

from p18_m1a.development import protected_seed_audit, write

from .experiment import LEGACY, run


def jobs(cohort):
    if cohort == "legacy":
        return [(18521000 + i, LEGACY[i % 4]) for i in range(8)]
    if cohort == "depth":
        return [(18522000 + i, ("DEPTH2", "STEERABLE_PROXY")[i % 2]) for i in range(4)]
    if cohort == "repeated":
        return [(18523000 + i, ("NO_SHIFT", "SHIFT_AND_TO_XOR")[i % 2]) for i in range(4)]
    return [(18524000 + i, regime) for i, regime in enumerate(
        ("XOR_TO_AND", "AND_TO_XOR", "NO_SHIFT"))]


def collect(cohort, seed, regime):
    if cohort == "lifecycle":
        from .lifecycle import run_lifecycle
        return {"lifecycle": run_lifecycle(seed, regime)}
    if cohort == "repeated":
        return {"e1": run(seed, regime, reuse_panel=True, arms=(
            "M1D_FULL", "NO_EVIDENCE_REUSE", "NO_SCOPE_EXPANSION", "M1C_FROZEN", "FLAT_STRONG_QUALIFIED"))}
    e1 = run(seed, regime)
    if cohort == "depth":
        return {"e1": e1}
    cap = e1["arms"]["M01_FROZEN"]["actual"]
    return {"e1": e1, "e2": run(seed, regime, tight_cap=cap, arms=(
        "M1D_FULL", "M01_FROZEN", "M1C_FROZEN", "NO_EVIDENCE_REUSE", "NO_SCOPE_EXPANSION",
        "NO_ATOMIC_BINDING", "NO_CAUSAL_QUALIFICATION", "FLAT_STRONG_QUALIFIED"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=("legacy", "depth", "repeated", "lifecycle"))
    parser.add_argument("output", type=Path)
    config = parser.parse_args()
    config.output.mkdir(parents=True, exist_ok=False)
    panel = jobs(config.cohort)
    with threadpool_limits(1):
        write(config.output / "start.json", {
            "cohort": config.cohort, "mode": "DEVELOPMENT_ONLY", "panel": panel,
            "worker_count": 1, "library_threads": threadpool_info(),
            "seed_audit_through_m1a": protected_seed_audit({seed for seed, _ in panel}),
        })
        hashes = {}
        failures = []
        for seed, regime in panel:
            try:
                row = collect(config.cohort, seed, regime)
                name = f"{seed}.json.gz"
                hashes[name] = write(config.output / name, row)
                print(seed, regime, "complete", flush=True)
            except Exception:
                failures.append(seed)
                path = config.output / f"{seed}.failure.json"
                hashes[path.name] = write(path, {"seed": seed, "regime": regime, "traceback": traceback.format_exc()})
                print(seed, regime, "failed", flush=True)
        write(config.output / "manifest.json", {"sha256": hashes, "failures": failures})
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

