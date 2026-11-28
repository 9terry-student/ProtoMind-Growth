"""Paths, registered roots, receipts and root-level statistics for v3.8 AKT."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[1]
MDI = REPO / "research/omega_v37_mdi_neon"
CONTRACT = STUDY / "OMEGA_V38_AKT_DEV_CONTRACT.json"
SPEC = json.loads(CONTRACT.read_bytes()) if CONTRACT.exists() else None
sys.path.insert(0, str(MDI / "src"))


def seed(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "little")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, default=float, separators=(",", ":"))
        f.write("\n")


def roots(stage):
    a, b = SPEC["roots"][stage]
    for lo, hi in SPEC["sealed"] + [SPEC["roots"]["reserved_confirmation_not_run"]] + SPEC["used_dev_not_for_replication"]:
        if stage != "audit_v37" and a <= hi and b >= lo:
            raise ValueError("stage overlaps protected roots")
    return range(a, b + 1)


def run_path(run, scope, files):
    out = STUDY / "runs" / run
    out.mkdir(parents=True, exist_ok=False)
    srcs = [CONTRACT, *[STUDY / "src" / f for f in files], *sorted((STUDY / "contracts").glob("*.json"))]
    dump(out / "provenance.json", {"run": run, "scope": scope, "numpy": np.__version__, "python": sys.version,
                                   "platform": sys.platform, "device": "cpu", "blas_threads": 1,
                                   "started_kst": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                                   "sha256": {p.relative_to(REPO).as_posix(): sha(p.read_bytes()) for p in srcs if p.exists()}})
    return out


def paired(values, seed_=114351):
    if not values:
        return {"n": 0}
    a = np.array(list(values.values()), float)
    n = len(a); mu = float(a.mean())
    rng = np.random.default_rng(seed_)
    boot = rng.choice(a, (10000, n), replace=True).mean(1)
    signs = np.array(list(itertools.product((-1., 1.), repeat=n))) if n <= 16 else rng.choice((-1., 1.), (200000, n))
    p = float(np.mean(np.abs(signs @ a / n) >= abs(mu) - 1e-15))
    return {"n": n, "mean": mu, "ci95": np.quantile(boot, [.025, .975]).tolist(), "sign_p": p,
            "positive": int((a > 1e-12).sum()), "negative": int((a < -1e-12).sum())}


def holm(tests):
    trial = sorted([t for t in tests if t.get("n")], key=lambda t: t["sign_p"])
    run = 0.
    for i, t in enumerate(trial):
        run = max(run, min(1., (len(trial) - i) * t["sign_p"]))
        t["holm"] = run
    return tests


def beta_upper(k, n, level=.95):
    from scipy.stats import beta
    return 1. if k >= n else float(beta.ppf(level, k + 1, n - k))
