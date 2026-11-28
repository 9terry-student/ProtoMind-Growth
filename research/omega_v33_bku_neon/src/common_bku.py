"""Paths, deterministic DEV scope and the inherited LUK CPU layer."""
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable] = "1"

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[1]
LUK = REPO/"research/omega_v32_luk_neon"
RSL = REPO/"research/omega_v31_rsl_neon"
CONTRACT = STUDY/"OMEGA_V33_BKU_DEV_CONTRACT.json"
SPEC = json.loads(CONTRACT.read_bytes())
sys.path.insert(0,str(LUK/"src"))

from world_luk import DELAY, HYBRID, INTEGRATOR, MIXED, NULL, make


def roots(stage):
    a,b=SPEC["roots"][stage]
    if any(a<=hi and b>=lo for lo,hi in SPEC["roots"]["sealed"]):
        raise ValueError("Sealed roots")
    return range(a,b+1)


def check(stage,root,family=None):
    declared=(NULL,MIXED) if stage=="null" else SPEC["families"]
    if root not in roots(stage) or (family is not None and family not in declared):
        raise ValueError("Unregistered DEV unit")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+"\n",encoding="utf8")
    temp.replace(path)


def provenance(run,scope,files=()):
    import numpy as np
    src=[CONTRACT,*files]
    return {"run":run,"scope":scope,"python":sys.version,"numpy":np.__version__,"platform":sys.platform,
            "device":"cpu","blas_threads":1,"inputs":{f.relative_to(REPO).as_posix():sha(f.read_bytes()) for f in src}}
