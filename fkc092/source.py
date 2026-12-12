"""Strict schedule and private research branch guards."""
import json
import os
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
BASE="f3d53bb319979d3877083f7a74ecb7611c98af5c"
BRANCH="research/protomind-fkc-092-endogenous-joint-review"
ARMS=("C","resume","N","observed","R","Q")
COHORT={"pilot":([92003,92009],24),"confirmatory":([92101,92113,92123,92131,92143,92153],48)}


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT.parent)


def canonical(c):
    seeds,end=COHORT[c]
    return dict(cohort=c,parent=BASE,seeds=seeds,periods=end,review_stride=4,visits=96,
                allocs_per_period=22500,boundary=0,fork_period=0,probe_periods=[],blocks=[end],
                stages=list(ARMS),minimum=2,states=4096,term_limit=80)


def check_arrangement():
    if (not __debug__ or sys.version_info[:2]!=(3,13) or os.getenv("PYTHONHASHSEED")!="0"
            or git("branch","--show-current").decode().strip()!=BRANCH
            or git("diff","--name-only",BASE,"--",".",":(exclude)fkc092")
            or git("rev-parse","HEAD:protomind_core").decode().strip()!="dd1e3f572f408dff9a76d6fb5723de435820b9b5"):
        raise RuntimeError("unexpected branch/runtime or established source change")


def plan_for(c):
    check_arrangement()
    registry=ROOT/"registry"/(c.upper()+".json")
    p=json.loads(registry.read_bytes())
    if any(p[k]!=v for k,v in canonical(c).items()):raise ValueError("changed operational schedule")
    if c=="confirmatory":
        if (p["status"]!="PREREGISTERED" or not p["pins"] or
            git("show","HEAD:fkc092/registry/CONFIRMATORY.json")!=registry.read_bytes() or
            set(p["seeds"])&set(COHORT["pilot"][0])):
            raise ValueError("uncommitted design")
        for n,h in p["pins"].items():
            if sha256((ROOT.parent/n).read_bytes()).hexdigest()!=h:raise ValueError("changed source "+n)
    return p
