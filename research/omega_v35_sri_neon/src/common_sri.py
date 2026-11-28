"""Paths, registered DEV roots, receipts. Imports the frozen v3.4 CSI layer unchanged."""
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
CSI = REPO / "research/omega_v34_csi_neon"
BKU = REPO / "research/omega_v33_bku_neon"
LUK = REPO / "research/omega_v32_luk_neon"
CONTRACT = STUDY / "OMEGA_V35_SRI_DEV_CONTRACT.json"
SPEC = json.loads(CONTRACT.read_bytes())
sys.path.insert(0, str(CSI / "src"))
from common_csi import dump, sha, seed  # noqa: E402  (frozen v3.4 helpers)


def roots(stage):
    a, b = SPEC["roots"][stage]
    for lo, hi in SPEC["roots"]["sealed"]:
        if a <= hi and b >= lo:
            raise ValueError("sealed roots overlap")
    r = SPEC["roots"]["reserved_confirmation_not_run"]
    if a <= r[1] and b >= r[0]:
        raise ValueError("reserved confirmation roots are not run")
    return range(a, b + 1)


def check_root(stage, root):
    if root not in roots(stage):
        raise ValueError(f"root {root} not registered for {stage}")


def run_path(run, scope, files, extra=()):
    out = STUDY / "runs" / run
    out.mkdir(parents=True, exist_ok=False)
    srcs = [CONTRACT, *extra, *[STUDY / "src" / p for p in files],
            CSI / "src/common_csi.py", CSI / "src/core_csi.py", CSI / "src/world_csi.py"]
    dump(out / "provenance.json", {
        "run": run, "scope": scope, "numpy": np.__version__, "python": sys.version,
        "platform": sys.platform, "device": "cpu", "blas_threads": 1,
        "started_kst": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "sha256": {f.relative_to(REPO).as_posix(): sha(f.read_bytes()) for f in srcs}})
    return out


def array_hash(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ root-level statistics
def paired(values, seed_=110351):
    """values: dict root -> paired effect (positive favours the treatment)."""
    if not values:
        return {"n": 0}
    a = np.array(list(values.values()), dtype=float)
    n = len(a)
    mu = float(a.mean())
    rng = np.random.default_rng(seed_)
    boot = rng.choice(a, (10000, n), replace=True).mean(1)
    if n <= 16:
        signs = np.array(list(itertools.product((-1., 1.), repeat=n)))
    else:
        signs = rng.choice((-1., 1.), (200000, n))
    p = float(np.mean(np.abs(signs @ a / n) >= abs(mu) - 1e-12))
    return {"n": n, "mean": mu, "ci95": np.quantile(boot, [.025, .975]).tolist(), "sign_p": p,
            "positive": int((a > 1e-12).sum()), "negative": int((a < -1e-12).sum()),
            "effects": {str(k): float(v) for k, v in values.items()}}


def holm(tests):
    trial = sorted([t for t in tests if t.get("n")], key=lambda t: t["sign_p"])
    largest = 0.
    for i, t in enumerate(trial):
        largest = max(largest, min(1., (len(trial) - i) * t["sign_p"]))
        t["holm"] = largest
    return tests


def beta_upper(k, n, level=.95):
    """One-sided Clopper-Pearson upper bound."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(level, k + 1, n - k))
