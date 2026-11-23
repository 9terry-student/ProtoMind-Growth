"""Focused fresh interface and concept lifecycle tests."""
import os
from pathlib import Path
from hashlib import sha256
import traceback
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

from p18_m1a.development import write
from threadpoolctl import threadpool_limits, threadpool_info

from .accumulation import run as accumulate
from .interface_trials import run as interface


if __name__=="__main__":
    folder=Path("dev-out/extra-v3")
    folder.mkdir(exist_ok=False)
    items=[("INTERFACE",18513000),("INTERFACE",18513001),("XOR_TO_AND",18513100),
           ("AND_TO_XOR",18513101),("NO_SHIFT",18513102)]
    ledger={}
    with threadpool_limits(limits=1):
        write(folder/"intent.json", {"classification":"DEVELOPMENT_ONLY","tasks":items,
              "source_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")},
              "workers":1,"threads":threadpool_info()})
        try:
            for i,(regime,seed) in enumerate(items):
                result=interface(seed) if regime=="INTERFACE" else accumulate(seed,regime)
                path=folder/f"{i:02d}-{regime}-{seed}.json.gz"
                ledger[path.name]=write(path,result)
                print(path,flush=True)
        except BaseException:
            (folder/"failure.log").write_text(traceback.format_exc(),encoding="utf-8")
            raise
        finally:
            write(folder/"ledger.json",ledger)
