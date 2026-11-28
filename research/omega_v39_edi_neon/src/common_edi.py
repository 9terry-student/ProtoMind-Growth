"""v3.9 EDI shared utilities. Imports the unchanged v3.8 AKT (and through it v3.7 MDI) sources."""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
from pathlib import Path
import sys
import time

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[1]
AKT = REPO / "research/omega_v38_akt_neon"
sys.path.insert(0, str(AKT / "src"))
import common_akt  # noqa: E402  (adds the v3.7 MDI src to the path)
from common_akt import dump, holm, paired, seed, sha  # noqa: E402,F401

CONTRACT = STUDY / "OMEGA_V39_EDI_DEV_CONTRACT.json"
SPEC = json.loads(CONTRACT.read_bytes())


def roots(stage):
    a, b = SPEC["roots"][stage]
    for lo, hi in SPEC["sealed"] + SPEC["used_dev_not_for_replication"] + [SPEC["roots"]["reserved_confirmation_not_run"]]:
        assert not (a <= hi and b >= lo), (stage, lo, hi)
    return range(a, b + 1)


def run_path(run, scope, files):
    out = STUDY / "runs" / run
    out.mkdir(parents=True, exist_ok=False)
    srcs = [CONTRACT, *[STUDY / "src" / f for f in files], *sorted((STUDY / "contracts").glob("*.json")),
            *[AKT / "src" / f for f in ("common_akt.py", "learn_akt.py", "world_akt.py", "battery_akt.py", "life_akt.py")],
            REPO / "research/omega_v37_mdi_neon/src/core_mdi.py"]
    dump(out / "provenance.json", {"run": run, "scope": scope, "numpy": np.__version__, "python": sys.version,
                                   "platform": sys.platform, "device": "cpu", "blas_threads": 1,
                                   "started_kst": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                                   "sha256": {p.relative_to(REPO).as_posix(): sha(p.read_bytes()) for p in srcs if p.exists()}})
    return out
