"""CPU DEV execution with immutable per-root output and restartable root boundaries."""
import argparse
import gzip
import hashlib
import io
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

import dynamic
import linear
import monitor
import novel

HERE = Path(__file__).resolve().parent
CONTRACT = HERE / "OMEGA_V40_DKI_DEV_CONTRACT.json"
CODE = ["core.py", "linear.py", "dynamic.py", "novel.py", "monitor.py", "runner.py", "analyze.py"]
CLOCKS = {"cpu", "env_cpu", "eval_cpu", "source_cpu", "generation_cpu", "curve"}


def kst():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canon(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def semantic(value):
    if isinstance(value, dict):
        return {k: semantic(v) for k, v in value.items() if k not in CLOCKS}
    if isinstance(value, list):
        return [semantic(v) for v in value]
    return value


def write_new(path, payload):
    with path.open("xb") as f:
        f.write(payload)


def write_json_new(path, payload):
    write_new(path, (canon(payload) + "\n").encode("utf-8"))


def read_root(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def frozen():
    return {name: digest(HERE / name) for name in [*CODE, CONTRACT.name]}


def run_root(root, stage):
    return {"root": root, "stage": stage, "linear": linear.battery(root), "dynamics": dynamic.battery(root),
            "novelty": novel.battery(root), "operations": linear.operations(root, verify_resume=True),
            "monitor": monitor.battery(root)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("cal", "exp", "rep"))
    p.add_argument("id")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--witness-only", action="store_true", help="re-execute the first and last roots of the named DEV stage")
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{2,60}", args.id):
        p.error("use a unique plain run identifier")
    contract = json.loads(CONTRACT.read_text(encoding="utf8"))
    lo, hi = contract["roots"][args.stage]
    roots = [lo, hi] if args.witness_only else list(range(lo, hi + 1))
    reserved = [contract["roots"]["sealed"], *contract["previous_protected"]]
    assert not any(l <= root <= h for l, h in reserved for root in roots)
    output = args.output / args.id
    provenance = dict(id=args.id, stage=args.stage, code=frozen(), roots=roots, started=kst(),
                      platform=platform.platform(), python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                      blas_threads=1, timing="CPU process nanoseconds, primitive clocks",
                      witness_only=args.witness_only)
    if args.resume:
        old = json.loads((output / "PROVENANCE.json").read_text(encoding="utf8"))
        assert all(old[k] == provenance[k] for k in ("roots", "stage", "code", "python", "numpy", "scipy"))
        if (output / "COMPLETE.json").exists():
            p.error("run already completed")
        stamp = len(list(output.glob("RESUME-*.json")))
        write_json_new(output / f"RESUME-{stamp:03}.json", {"accepted": kst()})
    else:
        output.mkdir(parents=True)
        write_json_new(output / "PROVENANCE.json", provenance)
    witness = {}
    for root in roots:
        target = output / f"root-{root}.json.gz"
        try:
            if target.exists():
                data = read_root(target)
            else:
                data = run_root(root, args.stage)
                compressed = gzip.compress(canon(data).encode("utf8"), compresslevel=5, mtime=0)
                pending = target.with_suffix(".pending")
                write_new(pending, compressed)
                pending.rename(target)
            witness[str(root)] = {"semantic_sha256": hashlib.sha256(canon(semantic(data)).encode()).hexdigest(),
                                  "raw_sha256": digest(target)}
            print(args.id, root, witness[str(root)]["semantic_sha256"], flush=True)
        except BaseException:
            number = len(list(output.glob(f"FAILURE-{root}-*.txt")))
            write_new(output / f"FAILURE-{root}-{number:03}.txt", (kst() + "\n" + traceback.format_exc()).encode("utf8"))
            raise
    write_json_new(output / "COMPLETE.json", {"id": args.id, "finished": kst(), "root_count": len(roots), "witness": witness})


if __name__ == "__main__":
    main()
