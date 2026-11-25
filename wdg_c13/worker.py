"""Run earned-observation learner without access to the environment implementation."""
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
from wdg_c13.learner import Agent

model=None
times={}


def dispatch(op,r):
    global model
    if op=="boundary":
        check(sys.flags.isolated and not Path("/mnt/c").exists()
              and not Path("/repo/wdg_c13/world.py").exists()
              and not Path("/vault").exists() and len(Path("/proc/net/route").read_text().splitlines())==1,
              "isolation boundary")
        return {"ns":os.readlink("/proc/self/ns/mnt"),"no_world":True,"no_network":True}
    if op=="init":
        model=Agent(r["seed"])
        return digest(model.state())
    if op=="restore":
        model=Agent.restore(r["stamp"])
        return digest(model.state())
    if op=="state":
        return model.state()
    if op=="cost":
        return times
    if op in ("warmup","choose","current","acquire","representation","fit_receivers","future","fit_memory","memory"):
        return getattr(model,op)(**r)
    raise ValueError(op)


for line in sys.stdin.buffer:
    start=process_time()
    try:
        req=json.loads(line)
        op=req.pop("op")
        audit_core_ingress(req)
        val=dispatch(op,req)
        times[op]=times.get(op,0.)+process_time()-start
        ans={"value":val,"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as e:
        ans={"error":type(e).__name__+": "+str(e)}
    sys.stdout.buffer.write(encode(ans)+b"\n")
