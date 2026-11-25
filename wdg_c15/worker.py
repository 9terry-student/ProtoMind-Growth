"""Transport for the isolated relationship learner."""
import json
import os
from pathlib import Path
import resource
import sys
from time import process_time

sys.path[:0] = ["/repo", "/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check, digest, encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard

install_learner_import_guard()
from wdg_c15.learner import Agent

agent = None
times = {}


def dispatch(op, request):
    global agent
    if op == "boundary":
        check(sys.flags.isolated and not Path("/mnt/c").exists()
              and not Path("/repo/wdg_c15/world.py").exists()
              and not Path("/vault").exists() and len(Path("/proc/net/route").read_text().splitlines()) == 1,
              "isolation boundary")
        return {"ns": os.readlink("/proc/self/ns/mnt"), "no_world": True, "no_network": True}
    if op == "init":
        agent = Agent(request["seed"])
        return digest(agent.state())
    if op == "restore":
        agent = Agent.restore(request["stamp"])
        return digest(agent.state())
    if op == "cost":
        return times
    if op in ("learn", "prior", "forecast", "update", "state"):
        return getattr(agent, op)(**request)
    raise ValueError(op)


for line in sys.stdin.buffer:
    start = process_time()
    try:
        request = json.loads(line)
        op = request.pop("op")
        audit_core_ingress(request)
        val = dispatch(op, request)
        times[op] = times.get(op, 0.) + process_time() - start
        answer = {"value": val, "cpu": process_time(), "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as exc:
        answer = {"error": type(exc).__name__ + ": " + str(exc)}
    sys.stdout.buffer.write(encode(answer) + b"\n")
