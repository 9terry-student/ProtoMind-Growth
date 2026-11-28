"""Paths, inherited stable CPU seeds, and exact run receipts."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import hashlib
import json
from pathlib import Path
import sys

STUDY=Path(__file__).resolve().parents[1]
REPO=STUDY.parents[1]
BKU=REPO/"research/omega_v33_bku_neon"
LUK=REPO/"research/omega_v32_luk_neon"
CONTRACT=STUDY/"OMEGA_V34_CSI_DEV_CONTRACT.json"
SPEC=json.loads(CONTRACT.read_bytes())
sys.path.insert(0,str(BKU/"src"))
from common_bku import dump, sha
from nn_np import seed


def roots(stage):
    a,b=SPEC["roots"][stage]
    if any(a<=hi and b>=lo for lo,hi in SPEC["roots"]["sealed"]):
        raise ValueError("Sealed roots")
    return range(a,b+1)


def run_path(run,scope,files,extra=()):
    import numpy
    out=STUDY/"runs"/run
    out.mkdir(parents=True,exist_ok=False)
    sources=[CONTRACT,*extra,*[STUDY/"src"/p for p in files],BKU/"src/common_bku.py",LUK/"src/nn_np.py"]
    dump(out/"provenance.json",{"run":run,"scope":scope,"numpy":numpy.__version__,"python":sys.version,
         "platform":sys.platform,"device":"cpu","sha256":{f.relative_to(REPO).as_posix():sha(f.read_bytes()) for f in sources}})
    return out


def array_hash(arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes(order="C"))
    return h.hexdigest()
