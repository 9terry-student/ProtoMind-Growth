"""Job runner.  python -m fkc002.experiments.runner EXP [--workers N] [--only SUBSTR]

Each module fkc002/experiments/exp_<EXP>.py exposes jobs() and run(job).
Results: runs_fkc002/<EXP>/<id>.json (atomic); failures <id>.FAILED.json (kept).
Jobs already done are skipped, so re-running the same command resumes.
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time
import traceback

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = os.environ.get("FKC2_RUNS", os.path.join(ROOT, "runs_fkc002"))
CODE = ["fkc001/core/bank.py", "fkc001/core/theory.py", "fkc001/core/world.py", "fkc001/core/agent.py",
        "fkc001/core/egraph.py", "fkc001/core/instances.py", "fkc001/evaluator/gt.py",
        "fkc002/core/completion.py", "fkc002/core/knowledge.py", "fkc002/core/models.py",
        "fkc002/core/agent.py", "fkc002/evaluator/assess.py", "fkc002/experiments/common.py",
        "fkc002/experiments/runner.py", "fkc002/experiments/exp_e1.py", "fkc002/experiments/exp_e2.py",
        "fkc002/experiments/exp_e3.py", "fkc002/experiments/exp_e4.py", "fkc002/experiments/exp_e5.py",
        "fkc002/experiments/exp_r1.py"]


def code_hashes():
    out = {}
    for f in CODE:
        with open(os.path.join(ROOT, f), "rb") as fh:
            out[f] = hashlib.sha256(fh.read()).hexdigest()[:16]
    return out


def _one(args):
    exp, job = args
    mod = importlib.import_module(f"fkc002.experiments.exp_{exp}")
    d = os.path.join(RUNS, exp)
    path = os.path.join(d, job["id"] + ".json")
    if os.path.exists(path):
        return job["id"], "skip", 0.0
    t0 = time.time()
    c0 = time.process_time()
    try:
        res = mod.run(job)
        res["job"] = job
        res["run_meta"] = dict(code=code_hashes(), wall=round(time.time() - t0, 1),
                               cpu=round(time.process_time() - c0, 2), python=sys.version.split()[0])
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(res, f, default=str)
        os.replace(tmp, path)
        return job["id"], "ok", time.process_time() - c0
    except Exception:
        with open(os.path.join(d, job["id"] + ".FAILED.json"), "w", encoding="utf-8") as f:
            json.dump(dict(job=job, error=traceback.format_exc(),
                           cpu=round(time.process_time() - c0, 2)), f)
        return job["id"], "FAILED", time.process_time() - c0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    mod = importlib.import_module(f"fkc002.experiments.exp_{a.exp}")
    jobs = mod.jobs()
    if a.only:
        jobs = [j for j in jobs if a.only in j["id"]]
    if a.limit:
        jobs = jobs[: a.limit]
    os.makedirs(os.path.join(RUNS, a.exp), exist_ok=True)
    jobs.sort(key=lambda j: -j.get("cost", 1))
    state = dict(exp=a.exp, n=len(jobs), started=time.strftime("%Y-%m-%dT%H:%M:%S"), done=0,
                 failed=[], cpu_s=0.0)
    st_path = os.path.join(RUNS, "EXECUTION_STATE_" + a.exp + ".json")
    if a.workers <= 1:
        it = map(_one, [(a.exp, j) for j in jobs])
    else:
        from multiprocessing import Pool
        pool = Pool(a.workers, maxtasksperchild=4)
        it = pool.imap_unordered(_one, [(a.exp, j) for j in jobs])
    for jid, status, cpu in it:
        state["done"] += 1
        state["cpu_s"] = round(state["cpu_s"] + cpu, 1)
        if status == "FAILED":
            state["failed"].append(jid)
        print(f"[{state['done']}/{len(jobs)}] {jid} {status} cpu={cpu:.0f}", flush=True)
        with open(st_path, "w", encoding="utf-8") as f:
            json.dump(state, f)
    state["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(st_path, "w", encoding="utf-8") as f:
        json.dump(state, f)


if __name__ == "__main__":
    main()
