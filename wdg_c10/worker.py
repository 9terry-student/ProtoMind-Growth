"""Isolated learner reveals only model state, candidate traces and forecasts."""
from hashlib import sha256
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
from wdg_c10.graph import Growth
from wdg_c10.policy import predict

model=None


def dispatch(op,r):
    global model
    if op=="boundary":
        check(sys.flags.isolated and not Path("/mnt/c").exists() and not Path("/vault").exists()
              and not Path("/repo/wdg_c10/world.py").exists() and len(Path("/proc/net/route").read_text().splitlines())==1,
              "evaluator boundary")
        return {"namespace":os.readlink("/proc/self/ns/mnt"),"no_evaluator_mount":True,"no_network":True}
    if op=="init":
        model=Growth(r["seed"])
        return model.state()["revision"]
    if op=="restore":
        model=Growth.restore(r["sha"])
        return digest(model.state())
    if op=="state":
        return model.state()
    if op=="learn":
        return model.learn(r["fit"],r["validation"])
    if op=="policy":
        return predict(r["packet"],r["seed"])
    raise ValueError(op)


for line in sys.stdin.buffer:
    try:
        r=json.loads(line)
        op=r.pop("op")
        audit_core_ingress(r)
        val=dispatch(op,r)
        ans={"value":val,"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as e:
        ans={"error":type(e).__name__+": "+str(e)}
    sys.stdout.buffer.write(encode(ans)+b"\n")
