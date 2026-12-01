"""R12-K2: experiment K re-run with the D12-03 core (one LTI operator per (target, source), revision move), the core
version shared with Q and L. Same universes, groups, arms and data as K (exp_k.py); job ids k2_*."""
import exp_k
from exp_k import run as _run


def run(job):
    r = _run(dict(job, id=job["id"])); r["experiment"] = "K2 (D12-03 core)"; return r


def jobs():
    return [dict(j, id="k2" + j["id"][1:]) for j in exp_k.jobs()]
