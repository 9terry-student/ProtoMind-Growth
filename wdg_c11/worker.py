"""Cold-start learner role. The world, evaluator and secret key are unmounted."""
import json
import os
from pathlib import Path
import resource
import sys
from time import process_time

sys.path[:0]=["/repo","/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check,digest,encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
install_learner_import_guard()
from wdg_c11.learner import Learner

model=None


def dispatch(op,r):
    global model
    if op=="boundary":
        check(sys.flags.isolated and not Path("/mnt/c").exists() and not Path("/vault").exists()
              and not Path("/repo/wdg_c11/world.py").exists() and len(Path("/proc/net/route").read_text().splitlines())==1,
              "world visibility")
        return {"ns":os.readlink("/proc/self/ns/mnt"),"no_world":True,"no_network":True}
    if op=="init":
        model=Learner(r["seed"])
        return model.state()["revision"]
    if op=="restore":
        model=Learner.restore(r["stamp"])
        return digest(model.state())
    if op=="state":
        return model.state()
    if op in ("fit","predict"):
        return getattr(model,op)(**r)
    raise ValueError(op)


for msg in sys.stdin.buffer:
    try:
        r=json.loads(msg)
        op=r.pop("op")
        audit_core_ingress(r)
        val=dispatch(op,r)
        ans={"value":val,"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as e:
        ans={"error":type(e).__name__+": "+str(e)}
    sys.stdout.buffer.write(encode(ans)+b"\n")
