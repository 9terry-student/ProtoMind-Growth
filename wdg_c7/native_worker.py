
"""Calls unmodified upstream implementations with numeric evidence only."""
import os
from pathlib import Path
import resource
import sys
import json
from time import process_time

sys.path[:0]=["/repo","/runtime/venv/lib/python3.13/site-packages","/payload"]
from wdg01a.common import check,encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
install_learner_import_guard()
import numpy as np

tb={}
h10={}


def handle(op, a):
    if op=="boundary":
        check(sys.flags.isolated and not Path("/mnt/c").exists() and not Path("/repo/wdg_c7/native.py").exists()
              and len(Path("/proc/net/route").read_text().splitlines())==1,"boundary missing")
        return {"mount":os.readlink("/proc/self/ns/mnt"),"no_evaluator_files":True,"no_network":True}
    if op=="tb_init":
        from inquiry_010.core import Learner
        for arm in a["arms"]:
            tb[arm]=Learner(arm,a["live"],a["gates"])
        return True
    if op=="tb_block":
        out={}
        for arm,l in tb.items():
            if not a["validation"]:
                l.begin(0,a["action"])
            out[arm]=l.batch(len(a["xs"]),a["xs"],a["validation"])
        return out
    if op=="tb_feed":
        for l in tb.values():
            l.observe(a["ys"])
        if a["validation"]:
            return {arm:l.close() for arm,l in tb.items()}
        return {arm:l.freeze() for arm,l in tb.items()}
    if op=="tb_predict":
        for l in tb.values():
            l.checkpoint("end")
        return {k:l.readout(a["xs"]) for k,l in tb.items()}
    if op=="h_init":
        from p18_wdg02_h010.core import Core
        for arm in ("recursive","static"):
            h10[arm]=Core(a["seed"])
        return True
    if op=="h_predict":
        res={}
        for arm,m in h10.items():
            if a["stage"]+".0" not in m.nodes:
                res[arm]=[[0.,0.]]*len(a["xs"])
            else:
                res[arm]=m.predict(a["stage"],a["xs"],a["actions"]).tolist()
                if arm=="recursive":
                    res["flattened"]=m.predict(a["stage"],a["xs"],a["actions"],flat=True).tolist()
                    c=type(m).restore(m.seal())
                    if "C.0" in c.nodes:
                        c.blocked.add("C.0")
                    res["blocked_C"]=c.predict(a["stage"],a["xs"],a["actions"]).tolist()
        return res
    if op=="h_learn":
        for arm,m in h10.items():
            m.learn(a["stage"],a["rows"],mode=arm)
        return {arm:m.events[-2:] for arm,m in h10.items()}
    if op=="h_revise":
        return {arm:m.selective_revision(a["challenge"],a["downstream"]) for arm,m in h10.items()}
    if op=="h_states":
        return {arm:m.seal() for arm,m in h10.items()}
    raise ValueError(op)


for line in sys.stdin.buffer:
    try:
        req=json.loads(line)
        op=req.pop("op")
        audit_core_ingress(req)
        r={"value":handle(op,req),"cpu":process_time(),"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as e:
        r={"error":type(e).__name__+": "+str(e)}
    sys.stdout.buffer.write(encode(r)+b"\n")
