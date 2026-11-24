
"""No evaluator files or-world parameters are mounted in this process."""
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import process_time

sys.path[:0]=["/repo","/runtime/venv/lib/python3.13/site-packages","/payload"]
from wdg01a.common import check, encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
install_learner_import_guard()
from wdg_c7.model import Learner

m=None


def handle(op, req):
    global m
    if op == "boundary":
        check(sys.flags.isolated and not Path("/mnt/c").exists() and not Path("/repo/wdg_c7/world.py").exists()
              and not Path("/vault").exists() and len(Path("/proc/net/route").read_text().splitlines())==1,
              "learner isolation missing")
        return {"mount":os.readlink("/proc/self/ns/mnt"),"no_evaluator_files":True,"no_network":True}
    if op == "initialize":
        m=Learner(req["seed"])
        m.initialize(req["rows"])
        return True
    if op == "restore":
        raw=Path("/state/input.json").read_bytes()
        check(sha256(raw).hexdigest()==req["sha256"],"state byte mismatch")
        m=Learner.restore(json.loads(raw))
        return m.state()["revision"]
    if op == "propose":
        return m.propose(req["rows"])
    if op == "preview":
        return m.preview(req["obs"])
    if op == "decide":
        return m.decide(req["obs"],req["forecast"],req["outcomes"])
    if op == "predict":
        return m.predict(req["obs"])
    if op == "state":
        return m.state()
    raise ValueError("unknown operation")


for line in sys.stdin.buffer:
    try:
        r=json.loads(line)
        op=r.pop("op")
        audit_core_ingress(r)
        payload={"value":handle(op,r),"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as e:
        payload={"error":type(e).__name__+": "+str(e)}
    sys.stdout.buffer.write(encode(payload)+b"\n")
