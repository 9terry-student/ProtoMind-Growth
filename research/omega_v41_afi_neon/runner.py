"""CPU root allow-list, crash traces, archive and exact deterministic witness."""
import argparse
import gzip
import hashlib
import json
import os
import platform
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy

import formation
import main_study

HERE = Path(__file__).resolve().parent
CONTRACT = HERE / "OMEGA_V41_AFI_DEV_CONTRACT.json"
CODE = ["core.py", "world.py", "main_study.py", "formation.py", "runner.py", "analysis.py", CONTRACT.name]


def date():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat()


def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()


def digest(p):
    return hash_bytes(p.read_bytes())


def cast(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def canon(value):
    return json.dumps(value, default=cast, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf8")


def semantic(tree):
    if isinstance(tree, dict):
        return {k: semantic(v) for k, v in tree.items() if "cpu" not in k.lower()}
    if isinstance(tree, list):
        return [semantic(v) for v in tree]
    return tree


def put(path, obj):
    with path.open("xb") as f:
        f.write(canon(obj) + b"\n")


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def process(root):
    return {"root": root, "dynamics": main_study.battery(root), "formation": formation.battery(root)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("cal", "exp", "rep"))
    p.add_argument("id")
    p.add_argument("output", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--witness", action="store_true")
    args = p.parse_args()
    if not re.fullmatch("[A-Za-z][0-9A-Za-z_-]{2,60}", args.id):
        p.error("unique run ID required")
    c = json.loads(CONTRACT.read_bytes())
    lo, hi = c["roots"][args.stage]
    roots = [lo, hi] if args.witness else list(range(lo, hi+1))
    assert not any(a <= r <= b for r in roots for a, b in [*c["protected"], c["roots"]["sealed"]])
    path = args.output / args.id
    provenance = {"id": args.id, "stage": args.stage, "roots": roots, "started_kst": date(),
                  "witness": args.witness, "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                  "platform": platform.platform(), "threads": 1, "freeze": {f: digest(HERE / f) for f in CODE}}
    if args.stage != "cal":
        lock = HERE / "CALIBRATION_LOCK.json"
        lock_record = json.loads(lock.read_bytes())
        assert lock_record["freeze"] == provenance["freeze"]
        provenance["calibration_lock_sha256"] = digest(lock)
    if args.resume:
        old = json.loads((path / "PROVENANCE.json").read_bytes())
        assert not (path / "COMPLETE.json").exists()
        assert all(old[key] == provenance[key] for key in
                   ("stage", "roots", "freeze", "python", "numpy", "scipy", "witness"))
        put(path / ("RESUME-%03d.json" % len(list(path.glob("RESUME-*")))), {"at": date()})
    else:
        path.mkdir(parents=True)
        put(path / "PROVENANCE.json", provenance)
    checks = {}
    for root in roots:
        target = path / f"root-{root}.json.gz"
        pending = target.with_suffix(".pending")
        try:
            if not target.exists():
                if pending.exists():
                    spare = len(list(path.glob(f"INCOMPLETE-{root}-*.bin")))
                    pending.rename(path / f"INCOMPLETE-{root}-{spare:03d}.bin")
                row = process(root)
                with pending.open("xb") as f:
                    f.write(gzip.compress(canon(row), compresslevel=4, mtime=0))
                pending.rename(target)
            raw = read(target)
            checks[str(root)] = {"raw": digest(target), "semantic": hash_bytes(canon(semantic(raw)))}
            print(args.id, root, checks[str(root)]["semantic"], flush=True)
        except BaseException:
            trial = len(list(path.glob(f"FAILURE-{root}-*.json")))
            put(path / f"FAILURE-{root}-{trial:03d}.json", {"time": date(), "trace": traceback.format_exc()})
            raise
    put(path / "COMPLETE.json", {"id": args.id, "root_count": len(checks), "finished_kst": date(), "witnesses": checks})


if __name__ == "__main__":
    main()
