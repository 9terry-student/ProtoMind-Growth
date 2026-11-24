"""Reuse bounded JSONL/bubblewrap. The only writable host mount is learner evidence."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile

from wdg01a.common import check
from wdg01b.session import Session, command
from wdg_c0.run import mounts

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=Path(sys.prefix).parent
SCIPY=Path.home()/".local/state/wdg-c2-deps"


@contextmanager
def launch(track, output, source=None, prior=None, restore=None):
    output.mkdir(parents=True,exist_ok=False)
    if track=="tb":
        binds=mounts("learner","tb",None)
        local=["wdg_c1/learner.py","wdg_c3/tb_learner.py","wdg_c4/tb_worker.py"]
    else:
        binds={RUNTIME:"/runtime",SCIPY:"/deps",source:"/payload",prior:"/config/learner_prior.json"}
        local=["wdg01a/common.py","wdg_multicore/__init__.py","wdg_multicore/contract.py",
               "wdg_multicore/isolation.py","wdg_c4/p18_worker.py"]
    binds.update({ROOT/name:"/repo/"+name for name in local})
    if restore is not None:
        binds[restore]="/incoming/state.bin"
    args=command(binds)[:-3]+[
        "--bind",str(output.resolve()),"/export","--setenv","USER","wdg","--setenv","LOGNAME","wdg",
        "--setenv","HOME","/tmp","--setenv","OMP_NUM_THREADS","1","--setenv","MKL_NUM_THREADS","1",
        "--setenv","OPENBLAS_NUM_THREADS","1","/runtime/portable/bin/python3.13","-IBu",
        f"/repo/wdg_c4/{track}_worker.py"]
    with TemporaryFile() as err, subprocess.Popen(args,stdin=subprocess.PIPE, stdout=subprocess.PIPE,stderr=err) as p:
        s=Session(p,err)
        stats={}
        def ask(op,**kw):
            record=s.call({"operation":op,**kw})
            if "error" in record:
                raise RuntimeError(record["error"])
            stats.update(record["cost"])
            return record["result"]
        try:
            yield ask,stats
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def file_stamp(path):
    return sha256(path.read_bytes()).hexdigest()


def validate_export(path, row):
    check(path.stat().st_size==row["bytes"] and file_stamp(path)==row["sha256"],"checkpoint export mismatch")
