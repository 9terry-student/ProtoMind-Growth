"""Append-only fresh developmental cohorts, one CPU worker per invocation."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import time
import traceback

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from p18_m1a.development import protected_seed_audit, write
from threadpoolctl import threadpool_info, threadpool_limits

from .experiment import ARMS, run


def tasks(suite):
    if suite == "legacy":
        return [(18511000+100*k+j, mode) for j in range(3)
                for k,mode in enumerate(("NO_SHIFT","SHIFT_AND_TO_XOR","SHIFT_XOR_TO_AND","GEN_DYNAMICS_SHIFT"))]
    return [(18512000+100*k+j, mode) for j in range(2)
            for k,mode in enumerate(("DEPTH2","STEERABLE_PROXY"))]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("suite", choices=("legacy","depth"))
    ap.add_argument("folder",type=Path)
    args=ap.parse_args()
    listed=tasks(args.suite)
    args.folder.mkdir(exist_ok=False,parents=True)
    ledger={}
    with threadpool_limits(limits=1):
        write(args.folder/"intent.json", {"state":"DEVELOPMENT_ONLY","suite":args.suite,"tasks":listed,
            "arms":ARMS,"world_unit_inference":True,"confirmation_seeds":[],
            "source":{p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")},
            "seed_check":protected_seed_audit({s for s,_ in listed}), "threads":threadpool_info()})
        try:
            for i,(seed,regime) in enumerate(listed):
                start=time.perf_counter()
                result=run(seed,regime,n_goals=12)
                result["elapsed"]=time.perf_counter()-start
                path=args.folder/f"{i:02d}-{regime}-{seed}.json.gz"
                ledger[path.name]=write(path,result)
                print(path, flush=True)
        except BaseException:
            (args.folder/"failure.log").write_text(traceback.format_exc(),encoding="utf-8")
            raise
        finally:
            write(args.folder/"ledger.json",ledger)


if __name__ == "__main__":
    main()
