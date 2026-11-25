"""Run a source-only prediction seal, physical action evaluation, and adaptation."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import monotonic, process_time

import numpy as np

from wdg01a.common import check, digest, encode
from wdg_c2.run_successor import Evaluation, rejected
from wdg_c4.runtime import ROOT, RUNTIME
from wdg_c7.run import launch, read
from wdg_c13.run import guard, h, save, seal
from wdg_c14.world import FAMILIES, ORDERS, ROOTS, World, certificate, design, lineage


HERE = Path(__file__).resolve().parent
BINDS = ("wdg_c14/worker.py", "wdg_c14/learner.py")


def freeze():
    files = (*BINDS, "wdg_c14/run.py", "wdg_c14/world.py", "wdg_c14/PREREGISTRATION_KO.md",
             "wdg_c13/run.py", "wdg_c7/run.py", "wdg01a/common.py", "wdg01a/registry.py",
             "wdg_c2/run_successor.py", "wdg01b/session.py", "wdg_multicore/isolation.py",
             "wdg_multicore/contract.py", "wdg_c4/runtime.py")
    return {"source": {f: h((ROOT/f).read_bytes()) for f in files}, "roots": ROOTS, "runtime": {
        "python": h((RUNTIME/"portable/bin/python3.13").read_bytes()), "numpy": np.__version__,
        "numpy_bin": h(Path(np._core._multiarray_umath.__file__).read_bytes()), "bwrap": h(Path("/usr/bin/bwrap").read_bytes())}}


def obtain(ev, world, tag, starts, paths, twin=0):
    check(len(starts) == len(paths), "records length")
    traces = seal(ev, tag, {"starts": starts, "planned_actions": paths}, lambda: [
        world.run(x, path, twin) for x, path in zip(starts, paths, strict=True)])
    return [{"start": trace[0], "path": list(path), "end": trace[-1]}
            for trace, path in zip(traces, paths, strict=True)]


def assess(ev, world, tag, starts, goals, forecasts, twins):
    def collect():
        observations = []
        for twin in twins:
            for i, (x, goal) in enumerate(zip(starts, goals, strict=True)):
                witnesses = [world.run(x, p, twin) for p in ORDERS]
                target = np.array(goal)
                costs = [float(np.mean((np.array(t[-1])-target)**2)) for t in witnesses]
                actual = {}
                for arm, f in forecasts.items():
                    choose = f["decision"][i]
                    path = ORDERS[choose]
                    trace = world.run(x, path, twin)
                    check(trace == witnesses[choose], "selected execution mismatch")
                    error = float(np.mean((np.array(trace[-1])-target)**2))
                    actual[arm] = {"choice": choose, "path": list(path), "trace": trace, "cost": error,
                                   "regret": error-min(costs)}
                observations.append({"case": i, "twin": twin, "witnesses": witnesses, "actual": actual})
        return observations

    actual = seal(ev, tag, {"starts": starts, "goals": goals, "predictions": forecasts}, collect)
    return {k: {"mse": float(np.mean([
                    np.mean((np.array(m["terminal"][d["case"]])-np.array([w[-1] for w in d["witnesses"]]))**2)
                    for d in actual])),
                "regret": float(np.mean([d["actual"][k]["regret"] for d in actual])),
                "cost": float(np.mean([d["actual"][k]["cost"] for d in actual]))} for k, m in forecasts.items()}


def trial(i, path, stamp):
    s = design(i)
    w = World(s)
    ev = Evaluation("experience_relations", stamp, asdict(s), path)
    ev.evaluator_sha = stamp
    t, c = monotonic(), process_time()
    null = s.family == "interaction_null"
    with launch(BINDS, BINDS[0]) as (call, cost):
        boundary = guard(call)
        call("init", seed=int(digest(["c14", i, s.root])[:15], 16))
        source = obtain(ev, w, "source_single", w.starts(33100, 72), [(j,) for j in range(3) for _ in range(24)])
        source_state_sha = call("learn", rows=source)
        start = w.starts(35700, 16)
        goals = w.goals(16)
        zero = call("forecast", starts=start, goals=goals, adapted=False)
        check(zero["graph"] == zero["restored"] == zero["sham"], "sham or original restore parity")
        first = assess(ev, w, "zero_shot", start, goals, zero, (-1, 1) if null else (0,))
        if i == 0:
            checkpoint = call("state")
            ck = save(path/"checkpoint.json", checkpoint)
        cal = obtain(ev, w, "new_pairs", w.starts(38100, 8), [p for p in ORDERS for _ in range(4)], -1 if null else 0)
        updated = call("update", rows=cal)
        after = call("forecast", starts=start, goals=goals, adapted=True)
        second = assess(ev, w, "few_shot", start, goals, after, (-1,) if null else (0,))
        state_data = call("state")
        restoration = None
        if i == 0:
            with launch(BINDS, BINDS[0], state=path/"checkpoint.json") as (other, _):
                guard(other)
                bad = rejected(lambda: other("restore", stamp="0"*64), "checkpoint hash mismatch")
                check(bad and other("restore", stamp=ck["sha256"]) == source_state_sha and
                      other("state") == checkpoint, "restored state or digest")
                check(other("forecast", starts=start, goals=goals, adapted=False) == zero, "restored zero shot")
                check(other("update", rows=cal) == updated and other("state") == state_data, "restored next update")
                check(other("forecast", starts=start, goals=goals, adapted=True) == after, "restored continuation")
            restoration = {"checkpoint": ck, "identity": True, "rng_order_next_state": True,
                           "forecast_and_action": True, "damaged_hash_rejected": bad}
        graph = state_data["graphs"]
        state = save(path/"state.json", state_data)
        phases = call("cost")
    executed_steps = w.steps
    audit = [certificate(w, x) for x in start]
    check(monotonic()-t < 90 and cost["rss"] <= 256*1024 and state["bytes"] <= 1024**2, "resource ceiling")
    return {"root": s.root, "index": i, "family": s.family, "lineage": lineage(s), "status": "COMPLETED",
            "zero": first, "adapted": second, "state": state, "restoration": restoration, "analysis_audit": audit,
            "graph": {"supports": [[n["parents"] for n in a["nodes"]] for a in graph],
                      "source_stamp": source_state_sha, "swap_non_equivalent": zero["graph"]["terminal"] != zero["swapped"]["terminal"],
                      "action_changes": {k:sum(a != b for a,b in zip(zero["graph"]["decision"],zero[k]["decision"],strict=True))
                                         for k in ("blocked","swapped")}},
            "boundary": boundary, "bad_receipt_rejected": ev.probes["bad_receipt_rejected"],
            "physical_steps": executed_steps, "audit_steps": w.steps-executed_steps, "journal": ev.registry.history(),
            "telemetry": cost | {"evaluator_cpu": process_time()-c, "operations_cpu": phases, "wall_s": monotonic()-t}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--family", choices=FAMILIES)
    p.add_argument("--output", type=Path)
    p.add_argument("--recover-from", type=Path)
    a = p.parse_args()
    code = freeze()
    if a.freeze:
        print(encode(code).decode())
        return
    check(digest(code) == digest(read(HERE/"frozen.json")), "frozen code mismatch")
    a.output.mkdir(parents=True, exist_ok=False)
    for i, root in enumerate(ROOTS):
        if design(i).family != a.family:
            continue
        if a.recover_from:
            old = a.recover_from/str(root)/"result.json"
            if old.is_file() and read(old)["status"] == "COMPLETED":
                continue
        target = a.output/str(root)
        target.mkdir()
        try:
            result = trial(i, target, digest(code))
        except Exception as exc:
            result = {"root": root, "index": i, "status": "TECHNICAL_FAILURE", "error": type(exc).__name__ + ": " + str(exc)}
        save(target/"result.json", result)
        print(root, result["status"], result.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
