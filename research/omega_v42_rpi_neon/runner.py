"""Immutable RPI experiment records and frozen CPU DEV entry points."""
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

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
import scipy
import torch
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

import growth
import state
import transfer

HERE=Path(__file__).resolve().parent
CONTRACT=HERE/"OMEGA_V42_RPI_DEV_CONTRACT.json"
FREEZE=[CONTRACT.name,"world.py","state.py","growth.py","transfer.py","runner.py","analyze.py"]


def stamp():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(p):
    return sha(p.read_bytes())


def encode(obj):
    return json.dumps(obj,default=lambda o:o.item(),sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf8")


def put(path,data):
    with path.open("xb") as f:
        f.write(encode(data)+b"\n")


def read(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)


def semantics(tree):
    if isinstance(tree,dict):
        return {k:semantics(v) for k,v in tree.items() if "cpu" not in k}
    if isinstance(tree,list):
        return [semantics(v) for v in tree]
    return tree


def trial(root):
    return {"root":root,"state":state.battery(root),"growth":growth.battery(root),"transfer":transfer.battery(root)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("cal","exp","rep"))
    p.add_argument("id")
    p.add_argument("output",type=Path)
    p.add_argument("--witness",action="store_true")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not re.fullmatch("[A-Za-z][0-9A-Za-z_-]{2,60}",a.id):
        p.error("unique run ID required")
    spec=json.loads(CONTRACT.read_bytes())
    first,last=spec["roots"][a.stage]
    roots=[first,last] if a.witness else list(range(first,last+1))
    assert not any(b<=r<=e for r in roots for b,e in [*spec["protected"],spec["roots"]["sealed"]])
    directory=a.output/a.id
    files={name:digest(HERE/name) for name in FREEZE}
    files["../omega_v41_afi_neon/core.py"]=digest(HERE.parent/"omega_v41_afi_neon/core.py")
    runtime={"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,
             "torch":torch.__version__,"platform":platform.platform(),"device":"cpu","threads":1}
    prov={"id":a.id,"stage":a.stage,"roots":roots,"date_kst":stamp(),"freeze":files,"runtime":runtime,"witness_only":a.witness}
    if a.stage!="cal":
        lock=HERE/"CALIBRATION_LOCK_V2.json"
        assert files==json.loads(lock.read_bytes())["freeze"]
        prov["cal_sha256"]=digest(lock)
    if a.resume:
        old=json.loads((directory/"PROVENANCE.json").read_bytes())
        assert all(old[k]==prov[k] for k in ("id","stage","roots","freeze","runtime","witness_only"))
        assert not (directory/"COMPLETE.json").exists()
        put(directory/("RESUME-%03d.json"%len(list(directory.glob("RESUME-*")))),{"at":stamp()})
    else:
        directory.mkdir(parents=True)
        put(directory/"PROVENANCE.json",prov)
    witness={}
    for root in roots:
        path=directory/f"root-{root}.json.gz"
        pending=path.with_suffix(".pending")
        try:
            if not path.exists():
                if pending.exists():
                    pending.rename(directory/f"INCOMPLETE-{root}-{len(list(directory.glob(f'INCOMPLETE-{root}*'))):03d}.bin")
                ret=trial(root)
                with pending.open("xb") as f:
                    f.write(gzip.compress(encode(ret),compresslevel=4,mtime=0))
                pending.rename(path)
            loaded=read(path)
            witness[root]={"raw":digest(path),"meaning":sha(encode(semantics(loaded)))}
            print(a.id,root,witness[root]["meaning"],flush=True)
        except BaseException:
            serial=len(list(directory.glob(f"FAILURE-{root}-*")))
            put(directory/f"FAILURE-{root}-{serial:03d}.json",{"at":stamp(),"trace":traceback.format_exc()})
            raise
    put(directory/"COMPLETE.json",{"id":a.id,"n":len(roots),"finished_kst":stamp(),"witness":witness})


if __name__=="__main__":
    main()
