import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[1]
SRI = REPO / "research/omega_v35_sri_neon"
BKU = REPO / "research/omega_v33_bku_neon"
CONTRACT = STUDY / "OMEGA_V36_ACI_DEV_CONTRACT.json"
SPEC = json.loads(CONTRACT.read_bytes())
sys.path.insert(0, str(SRI / "src"))
from common_sri import CSI, np, seed, paired, holm
sys.path.insert(0, str(BKU / "src"))


def roots(stage):
    if stage not in {"calibration", "exploration", "replication", "inquiry"}:
        raise ValueError("Only preregistered DEV stages are executable")
    lo, hi = SPEC["roots"][stage]
    for a, b in [*SPEC["inherited_sealed"], SPEC["roots"]["sealed"]]:
        if lo <= b and a <= hi:
            raise ValueError("Sealed root overlap")
    return range(lo, hi + 1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":")) + "\n", encoding="utf-8")


def run_dir(run, stage, files):
    roots(stage)
    if not run.isalnum():
        raise ValueError("Run ID must be alphanumeric")
    path = STUDY / "runs" / run
    path.mkdir(parents=True, exist_ok=False)
    source = [CONTRACT, *files, *(STUDY / "src").glob("*.py"),
              *(CSI / "src" / f for f in ("core_csi.py", "world_csi.py", "common_csi.py", "resource_csi.py")),
              *(SRI / "src" / f for f in ("active_sri.py", "common_sri.py", "world_sri.py", "scoped_sri.py", "bank_sri.py")),
              BKU / "src/evidence_bku.py"]
    dump(path / "provenance.json", {
        "stage": stage, "roots": list(roots(stage)), "run": run,
        "date_kst": datetime.now(timezone(timedelta(hours=9))).isoformat(),
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "python": sys.version,
        "numpy": np.__version__, "blas_threads": 1, "device": "cpu",
        "sha256": {p.relative_to(REPO).as_posix(): sha(p) for p in sorted(set(source))},
    })
    return path
