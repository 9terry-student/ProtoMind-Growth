"""Evaluator-isolated predictive-state learner."""
import json
import os
from pathlib import Path
import resource
import sys
from time import process_time

sys.path[:0]=["/repo","/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check,encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
install_learner_import_guard()
from wdg_c12.learner import Agent

agent=None


def handle(op,r):
    global agent
    if op=="boundary":
        check(sys.flags.isolated and not Path("/mnt/c").exists() and not Path("/vault").exists()
              and not Path("/repo/wdg_c12/world.py").exists() and len(Path("/proc/net/route").read_text().splitlines())==1,
              "isolation")
        return {"ns":os.readlink("/proc/self/ns/mnt"),"no_world":True,"no_network":True}
    if op=="init":
        agent=Agent(r["seed"])
        return agent.restore_key()
    if op=="restore":
        agent=Agent.restore(r["stamp"])
        return agent.restore_key()
    if op=="state":
        return agent.state()
    if op=="predict_all":
        return {p:agent.predictions(p,v,r["full"]) for p,v in r["rows"].items()}
    if op in ("proposals","update"):
        return getattr(agent,op)(**r)
    raise ValueError(op)


for line in sys.stdin.buffer:
    try:
        r=json.loads(line)
        op=r.pop("op")
        audit_core_ingress(r)
        ans={"value":handle(op,r),"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as e:
        ans={"error":type(e).__name__+": "+str(e)}
    sys.stdout.buffer.write(encode(ans)+b"\n")
