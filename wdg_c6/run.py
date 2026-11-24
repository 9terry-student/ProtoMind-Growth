
"""Run the preregistered cold-start study with learner/evaluator separation."""
import argparse
import json
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile
from time import monotonic, process_time

import numpy as np
from wdg01a.common import check, digest, encode
from wdg01b.session import Session, command
from wdg_c2.run_successor import Evaluation, rejected
from wdg_c4.runtime import ROOT, RUNTIME
from wdg_c6.world import World

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def stamp():
    sources = [*sorted(HERE.glob("*.py")), HERE/"design.json", HERE/"PREREGISTRATION_KO.md",
               HERE/"knowledge.json", ROOT/"wdg01b/session.py", ROOT/"wdg01a/common.py",
               ROOT/"wdg_c2/run_successor.py", ROOT/"wdg_multicore/contract.py", ROOT/"wdg_multicore/isolation.py",
               ROOT/"wdg01a/preregister.py"]
    sources = [p for p in sources if p.is_file() and p.name in (
        "learner.py", "world.py", "run.py", "discovery.py", "design.json", "knowledge.json", "PREREGISTRATION_KO.md",
        "session.py", "common.py", "run_successor.py", "contract.py", "isolation.py", "preregister.py")]
    manifest = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sources}
    runtime = [Path("/usr/bin/bwrap"), RUNTIME/"portable/bin/python3.13"]
    extras = {"numpy_version": np.__version__, "numpy_core": sha256(
        Path(np._core._multiarray_umath.__file__).read_bytes()).hexdigest()}
    return {"code": manifest, "runtime": {str(p): sha256(p.read_bytes()).hexdigest() for p in runtime}, **extras}


@contextmanager
def worker(previous=None):
    bound = {RUNTIME: "/runtime"}
    for name in ("wdg_c6/learner.py", "wdg01a/common.py", "wdg_multicore/__init__.py",
                 "wdg_multicore/contract.py", "wdg_multicore/isolation.py"):
        bound[ROOT/name] = "/repo/"+name
    if previous is not None:
        bound[previous] = "/incoming/state.json"
    args = command(bound)[:-3]+["--setenv", "HOME", "/tmp", "--setenv", "OPENBLAS_NUM_THREADS", "1",
                               "/runtime/portable/bin/python3.13", "-IBu", "/repo/wdg_c6/learner.py"]
    with TemporaryFile() as err, subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err) as p:
        pipe = Session(p, err)
        cost = {}
        def rpc(op, **kw):
            rec = pipe.call({"operation": op, **kw})
            if "error" in rec:
                raise ValueError(rec["error"])
            cost.update({n: rec[n] for n in ("cpu", "rss")})
            return rec["value"]
        try:
            yield rpc, cost
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def boundary(call):
    b = call("boundary")
    check(b["mount"] != os.readlink("/proc/self/ns/mnt"), "same mount namespace")
    b["forbidden_ingress_rejected"] = rejected(
        lambda: call("predict", observations=[{"secret_world": 1}]), "InformationLeakageError")
    check(b["forbidden_ingress_rejected"], "forbidden key accepted")
    return b


def measure(ev, call, state, world, scope):
    held = world.rows[scope]
    obs = [r["observation"] for r in held]
    pred = call("predict", observations=obs)
    choice = {k: np.argmax(v, axis=1).tolist() for k,v in pred["values"].items()}
    lock = ev.lock(state, {"scope": scope, "observations": obs, "forecast": pred, "actions": choice})
    truth = ev.release(lock, lambda: [{"expected": world.expected(r), "regime": r["regime"],
                "outcome_by_arm": {k: world.release(r,a[i]) for k,a in choice.items()}} for i,r in enumerate(held)])
    ideal = np.asarray([r["expected"] for r in truth])
    regimes = np.asarray([r["regime"] for r in truth])
    maximum = ideal.max(axis=1)
    out = {}
    for arm,value in pred["values"].items():
        forecasts = np.asarray(value)
        achieved = ideal[np.arange(len(held)), np.asarray(choice[arm])]
        regret = maximum-achieved
        out[arm] = {"mse_by_regime": [float(np.mean((forecasts[regimes==c]-ideal[regimes==c])**2)) for c in (0,1)],
                    "regret_by_regime": [float(np.mean(regret[regimes==c])) for c in (0,1)],
                    "optimal_ties_included": int(np.sum(regret < 1e-10)),
                    "mean_actual_payoff": float(np.mean([r["outcome_by_arm"][arm] for r in truth]))}
    return {"metrics": out, "abstention_flags": sum(pred["abstention_flags"]),
            "abstention_executed": False, "cases": len(held)}


def run_root(cfg, path, spec, ident):
    started, cpu = monotonic(), process_time()
    root = spec["root"]
    world = World(root, spec["condition"], spec["family"])
    ev = Evaluation("edison", ident, ["wdg01c6", spec], path)
    ev.evaluator_sha = ident
    with worker() as (call,cost):
        b = boundary(call)
        call("start", seed=root+11)
        state = {"revision": 0}
        scores, revisions = {}, []
        for t,r in enumerate(world.rows["training"]):
            obs = r["observation"]
            a = t % 2 if t < 48 else (t//2) % 2
            p = call("predict", observations=[obs])
            request = ev.lock(state, {"observation": obs, "forecasts": p, "action": a,
                                       "selection_origin": "EXTERNAL_RESEARCH_AGENT"})
            y = ev.release(request, lambda: world.release(r,a))
            state = call("observe", row=[obs,a,y])
            revisions.append(state)
            if state["revision"] in cfg["checkpoints"]:
                scores[str(state["revision"])] = measure(ev,call,state,world,"holdout")
        scores["changed_sensor"] = measure(ev,call,state,world,"changed_sensor")
        snapshot = call("snapshot")
        check(snapshot["revision"]==cfg["training_rows"], "missing learning rows")
        file = path/"state.json"
        with file.open("xb") as f:
            f.write(encode(snapshot))
        state_id = sha256(file.read_bytes()).hexdigest()
        receipt = None
        if root == cfg["restore_root"]:
            next_row = snapshot["history"][-1]
            before = call("predict", observations=[next_row[0]])
            next1 = call("observe", row=next_row)
            with worker(file) as (restored, restore_cost):
                boundary(restored)
                bad = rejected(lambda: restored("restore", sha256="0"*64), "state checksum mismatch")
                check(bad and state_id == restored("restore", sha256=state_id), "restore receipt mismatch")
                after = restored("predict", observations=[next_row[0]])
                next2 = restored("observe", row=next_row)
                check(before == after and next1 == next2, "restoration behavior mismatch")
                check(call("snapshot") == restored("snapshot"), "next state snapshot mismatch")
                receipt = {"bad_sha_rejected": bad, "state_sha256": state_id, "forecast_matches": True,
                           "argmax_action_matches": True, "next_update_matches": True,
                           "followup_sha256": digest(restored("snapshot")), "resources": restore_cost.copy()}
        costs = cost.copy()
    elapsed = monotonic()-started
    check(elapsed <= cfg["per_root_wall_seconds"] and costs["rss"] <= cfg["rss_kib"], "resource budget exceeded")
    return {**spec, "status": "COMPLETED", "scores": scores, "state": {"sha256": state_id, "bytes": file.stat().st_size,
            "events": snapshot["events"], "branch_sizes": [len(x["rows"]) for x in snapshot["branches"]]},
            "restore": receipt, "revisions": revisions, "journal": ev.registry.history(), "isolation": b,
            "cost": {**costs, "wall_seconds": elapsed, "evaluator_cpu": process_time()-cpu}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    frozen = stamp()
    if args.freeze:
        print(json.dumps(frozen, indent=2))
        return
    check(frozen == read(HERE/"frozen.json"), "preregistration manifest mismatch")
    cfg = read(HERE/"design.json")
    args.output.mkdir(parents=True, exist_ok=False)
    for spec in cfg["roots"]:
        root = spec["root"]
        path = args.output/str(root)
        path.mkdir()
        try:
            record = run_root(cfg,path,spec,digest(frozen))
        except Exception as error:
            record = {**spec, "status": "TECHNICAL_FAILURE", "error": f"{type(error).__name__}: {error}"}
        (path/"result.json").write_bytes(encode(record)+b"\n")
        print(root, record["status"], record.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
