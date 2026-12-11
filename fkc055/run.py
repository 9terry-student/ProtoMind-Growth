"""Resume FKC-055 from a verified archived FKC-054 checkpoint, not the archived findings."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
from time import process_time, perf_counter
from hashlib import sha256

from fkc047.observe import digest
from fkc049.run import Recorder
from fkc054.live import Side, native_taps
from fkc054.policy import Scheduled
from fkc054.run import block as locked_block
from .coverage import SharedScheduled, rebind
from .source import ROOT, PARENT, operational, extend

ENGINES = ("uncached", "shared")


def plan_for(cohort):
    if cohort not in ("pilot","confirmatory"):
        raise ValueError("unregistered cohort")
    p = json.loads((ROOT/"registry"/(cohort.upper()+".json")).read_bytes())
    if (p["cohort"] != cohort or p["parent"] != PARENT or p["review_stride"] != 4 or
            p["comparison"] != p["boundary"]+8 or p["blocks"][0] != p["comparison"] or
            sorted(set(p["blocks"])) != p["blocks"] or p["blocks"][-1] != p["periods"]
            or not all(t % 4 == 0 for t in [p["boundary"], *p["blocks"]]) or len(set(p["seeds"])) != len(p["seeds"])):
        raise ValueError("invalid registration")
    if cohort == "confirmatory":
        if p["status"] != "PREREGISTERED_CONFIRMATORY" or not p["code_sha256"] or set(p["seeds"]) & set(plan_for("pilot")["seeds"]):
            raise ValueError("unlocked or overlapping cohort")
        for f, h in p["code_sha256"].items():
            if sha256((ROOT.parent/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest() != h:
                raise ValueError("changed registered source: "+f)
    return p


def acquire(core, previous, ident, plan, engine, end):
    c0, w0 = process_time(), perf_counter()
    trace_rows = {}
    side = Side(core, previous)
    rec = Recorder(core, plan, "relational", ident["seed"])
    rec.setup = {"pre_core": digest(core.checkpoint()), "pre_side": digest(side.checkpoint()),
                 "start_period": core.completed_periods, "previous_state": core.state_digest()}
    T = SharedScheduled if engine == "shared" else Scheduled
    core.revise_knowledge_state = T(core, side, "relational", plan, trace_rows.__setitem__)
    with native_taps(side):
        trace = rec.series(end, ident)
    op = side.checkpoint()
    cp = {"identity": ident, "arm": engine, "start_period": trace["setup"]["start_period"], "end_period": end,
          "final_checkpoint": trace.pop("final_checkpoint"), "side_checkpoint": op,
          "state_digest": trace["state_digest"], "side_digest": digest(op)}
    trace.update(relations=trace_rows, engine=engine, maxrss_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 acquisition={"cpu_s":process_time()-c0,"wall_s":perf_counter()-w0})
    return cp, trace


def run(cohort, box, seed):
    plan = plan_for(cohort)
    if seed not in plan["seeds"]:
        raise ValueError("unregistered seed")
    origin, cph = operational(plan, seed)
    start = extend(origin, plan)
    ident = {"cohort": cohort, "seed": seed, "plan_digest": digest(plan), "fkc054_checkpoint_sha256": cph}
    out = box/str(seed)
    out.mkdir(parents=True, exist_ok=True)
    # Reuse the verified FKC-054 atomic two-file sealing protocol with only the acquirer relinked.
    block = rebind(locked_block, acquire=acquire)
    control = block(out, ident, plan, "uncached", start, plan["comparison"])
    previous = block(out, ident, plan, "shared", start, plan["comparison"])
    if any(previous[k] != control[k] for k in ("state_digest", "side_digest")):
        raise RuntimeError("exact substitution diverged; withhold extended trajectories")
    for end in plan["blocks"][1:]:
        previous = block(out, ident, plan, "shared", previous, end)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("cohort", choices=("pilot","confirmatory")); a.add_argument("dest", type=Path)
    a.add_argument("seeds", type=int, nargs="*")
    p = a.parse_args()
    if sys.version_info[:2] != (3,13) or os.getenv("PYTHONHASHSEED") != "0":
        raise RuntimeError("use Python 3.13 with PYTHONHASHSEED=0")
    for s in p.seeds or plan_for(p.cohort)["seeds"]:
        run(p.cohort,p.dest,s)


if __name__ == "__main__":
    main()
