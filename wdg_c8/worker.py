
"""Narrow numeric interface running in the WDG bubblewrap learner."""
from hashlib import sha256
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
from wdg_c8.model import ScopeLearner

m=None


def handle(op,r):
    global m
    if op=="boundary":
        check(sys.flags.isolated and not Path("/mnt/c").exists() and not Path("/repo/wdg_c8/world.py").exists()
              and not Path("/vault").exists() and len(Path("/proc/net/route").read_text().splitlines())==1,
              "learner separation")
        return {"mount":os.readlink("/proc/self/ns/mnt"),"no_evaluator_files":True,"no_network":True}
    if op=="init":
        m=ScopeLearner(r["seed"])
        m.init(r["rows"])
        return True
    if op=="restore":
        raw=Path("/state/input.json").read_bytes()
        check(sha256(raw).hexdigest()==r["sha256"],"state checksum")
        m=ScopeLearner.restore(json.loads(raw))
        return m.state()["revision"]
    if op not in ("propose","validation","decide","predict","state"):
        raise ValueError("unknown operation")
    return getattr(m,op)(**r)


for line in sys.stdin.buffer:
    try:
        req=json.loads(line)
        op=req.pop("op")
        audit_core_ingress(req)
        ans={"value":handle(op,req),"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as e:
        ans={"error":type(e).__name__+": "+str(e)}
    sys.stdout.buffer.write(encode(ans)+b"\n")
