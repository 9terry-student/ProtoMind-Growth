"""Run one or more registered FKC-054 seeds; resume only exact operational blocks.

PYTHONHASHSEED=0 python3.13 -B -m fkc054.run <cohort> <fresh-destination> [seed ...]
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import process_time, perf_counter

from fkc046.run import blob, config, elapsed
from fkc047.observe import digest
from fkc047.run import load, save
from fkc049.run import Recorder
from protomind_core.core import ProtoMindCore, _strip_wall_clock
from .live import Side, native_taps
from .policy import Scheduled

ROOT = Path(__file__).resolve().parent
BASE = "2d847ee32606813d7c6b4547c54a24e687938d89"
BRANCH = "research/protomind-fkc-054-continued-knowledge-development"
ARMS = ("native", "reset", "relational", "combined")


def checksum(path):
    with path.open("rb") as f:
        from hashlib import file_digest
        return file_digest(f, "sha256").hexdigest()


def plan_for(cohort):
    if cohort not in ("pilot", "confirmatory"):
        raise ValueError("unknown cohort")
    plan = json.loads((ROOT / "registry" / (cohort.upper() + ".json")).read_bytes())
    if (plan["parent"] != BASE or plan["review_stride"] != 4 or tuple(plan["arms"]) != ARMS
            or any(p % 4 for p in (plan["boundary"], *plan["blocks"]))
            or sorted(set(plan["blocks"])) != plan["blocks"] or plan["blocks"][0] <= plan["boundary"]
            or plan["blocks"][-1] != plan["periods"] or len(set(plan["seeds"])) != len(plan["seeds"])):
        raise ValueError("misconfigured registration")
    if cohort == "confirmatory":
        pilot = json.loads((ROOT / "registry" / "PILOT.json").read_bytes())
        if (plan["status"] != "PREREGISTERED_CONFIRMATORY" or not plan["code_sha256"]
                or set(plan["seeds"]) & set(pilot["seeds"]) or plan["cohort"] != cohort):
            raise ValueError("unlocked or overlapping registration")
        for n, h in plan["code_sha256"].items():
            if sha256((ROOT.parent / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != h:
                raise ValueError("changed preregistered source: " + n)
    return plan


def acquire(core, prior, ident, plan, arm, end):
    start_cpu, start_wall = process_time(), perf_counter()
    rows = {}
    recorder = Recorder(core, plan, arm, ident["seed"])
    side = Side(core, prior)
    recorder.setup = {"pre_core": digest(core.checkpoint()), "pre_side": digest(side.checkpoint()),
                      "start_period": core.completed_periods, "previous_state": core.state_digest()}
    core.revise_knowledge_state = Scheduled(core, side, arm, plan, rows.__setitem__)
    with native_taps(side):
        full = recorder.series(end, ident)
    side_cp = side.checkpoint()
    cp = {"identity": ident, "arm": arm, "start_period": full["setup"]["start_period"], "end_period": end,
          "final_checkpoint": full.pop("final_checkpoint"), "side_checkpoint": side_cp,
          "state_digest": full["state_digest"], "side_digest": digest(side_cp)}
    full.update(relations=rows, maxrss_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                acquisition={"cpu_s": process_time()-start_cpu, "wall_s": perf_counter()-start_wall})
    return cp, full


def validate_checkpoint(cp, ident, arm, start, end):
    if (cp["identity"] != ident or cp["arm"] != arm or cp["start_period"] != start
            or cp["end_period"] != end or cp["final_checkpoint"]["completed_periods"] != end
            or cp["state_digest"] != digest(_strip_wall_clock(cp["final_checkpoint"]))
            or cp["side_digest"] != digest(cp["side_checkpoint"])):
        raise ValueError("invalid operational snapshot identity or digest")


def block(folder, ident, plan, arm, prev, end):
    start = prev["end_period"] if prev else 0
    name = f"{arm}-P{end:02d}"
    path = folder / (name + ".checkpoint.json.gz")
    trace_path = folder / (name + ".trace.json.gz")
    ready = folder / (name + ".prepared.json.gz")
    staged_trace = folder / (name + ".prepared-trace.json.gz")
    for label in (path, ready):
        if label.is_file():
            cp = load(label)
            validate_checkpoint(cp, ident, arm, start, end)
            if trace_path.is_file() and checksum(trace_path) == cp["trace_sha256"]:
                if label == ready:
                    ready.replace(path)
                print(ident["seed"], name, "reused exact block", flush=True)
                return cp
            if label == path:
                raise ValueError(f"completed research block has a missing or altered trace: {name}")
            if not trace_path.exists() and staged_trace.is_file() and checksum(staged_trace) == cp["trace_sha256"]:
                staged_trace.replace(trace_path)
                ready.replace(path)
                print(ident["seed"], name, "completed exact interrupted seal", flush=True)
                return cp
            # The process stopped before all bytes were present.
            if trace_path.is_file():
                raise ValueError(f"interrupted trace has unexpected bytes: {name}")
    if trace_path.exists():
        raise ValueError(f"unpaired science record: {name}")
    if prev is None:
        core = ProtoMindCore(config(plan, ident["seed"], "ERE"))
        prior = None
    else:
        core = ProtoMindCore.from_checkpoint(prev["final_checkpoint"])
        prior = prev["side_checkpoint"]
        if core.state_digest() != prev["state_digest"] or digest(core.checkpoint()) != digest(prev["final_checkpoint"]):
            raise ValueError("native snapshot is not exactly restored")
    cp, trace = acquire(core, prior, ident, plan, arm, end)
    validate_checkpoint(cp, ident, arm, start, end)
    save(staged_trace, trace)
    cp["trace_sha256"] = checksum(staged_trace)
    save(ready, cp)
    staged_trace.replace(trace_path)
    ready.replace(path)
    print(ident["seed"], name, "sealed", flush=True)
    return cp


def run(cohort, destination, seed):
    plan = plan_for(cohort)
    if seed not in plan["seeds"]:
        raise ValueError("seed not registered")
    ident = {"cohort": cohort, "seed": seed, "plan_digest": digest(plan)}
    d = destination / str(seed)
    d.mkdir(parents=True, exist_ok=True)
    prefix = block(d, ident, plan, "prefix", None, plan["boundary"])
    for arm in ARMS:
        prior = prefix
        for end in plan["blocks"]:
            prior = block(d, ident, plan, arm, prior, end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("pilot", "confirmatory"))
    parser.add_argument("dest", type=Path)
    parser.add_argument("seeds", type=int, nargs="*")
    a = parser.parse_args()
    if sys.version_info[:2] != (3, 13) or os.getenv("PYTHONHASHSEED") != "0":
        raise RuntimeError("acquisition requires PYTHONHASHSEED=0 and Python 3.13")
    for s in a.seeds or plan_for(a.cohort)["seeds"]:
        run(a.cohort, a.dest, s)


if __name__ == "__main__":
    main()
