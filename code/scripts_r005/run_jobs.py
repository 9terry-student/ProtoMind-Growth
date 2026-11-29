"""Resumable parallel job runner for R005.

usage: python scripts_r005/run_jobs.py EXP [--workers N] [--only SUBSTR] [--limit K]
  EXP is a module scripts_r005/exp_<exp>.py exposing jobs() -> list[dict(id=...)] and run(job) -> dict.
Every job writes runs_r005/<EXP>/<job_id>.json (atomic rename) containing RUN_META, the job, the result and
model states. Jobs whose result file exists are skipped (resume). A job interrupted mid-way is restarted from
scratch with the same seed (jobs are minutes long; partial results are never mixed in).
The parent alone writes runs_r005/EXECUTION_STATE.json (done / failed / pending per experiment)."""
import argparse, importlib, json, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path[:0] = [CODE, HERE]
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from kcloom.common import RUNS_ROOT, jdump, jload, run_meta, utc  # noqa: E402

STATE = os.path.join(RUNS_ROOT, "EXECUTION_STATE.json")


def _work(exp, job):
    import torch
    torch.set_num_threads(1)
    sys.path[:0] = [CODE, HERE]
    mod = importlib.import_module(f"exp_{exp}")
    out = os.path.join(RUNS_ROOT, exp.upper(), job["id"] + ".json")
    t0 = time.time()
    try:
        res = mod.run(job)
        jdump(dict(meta=run_meta(dict(exp=exp, wall=time.time() - t0)), job=job, result=res), out)
        return job["id"], "done", time.time() - t0, None
    except Exception as e:
        err = traceback.format_exc()
        jdump(dict(meta=run_meta(dict(exp=exp)), job=job, error=err), out.replace(".json", ".FAILED.json"))
        return job["id"], "failed", time.time() - t0, err[-2000:]


def update_state(exp, jobs, status):
    st = jload(STATE) if os.path.exists(STATE) else {}
    d = st.setdefault(exp, {})
    d["n_jobs"] = len(jobs); d["updated_utc"] = utc()
    d["done"] = sorted([k for k, v in status.items() if v == "done"])
    d["failed"] = sorted([k for k, v in status.items() if v == "failed"])
    d["pending"] = sorted([j["id"] for j in jobs if status.get(j["id"]) not in ("done",)])
    jdump(st, STATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp"); ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--only", default=None); ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    mod = importlib.import_module(f"exp_{a.exp}")
    jobs = mod.jobs()
    if a.only:
        jobs = [j for j in jobs if a.only in j["id"]]
    if a.limit:
        jobs = jobs[: a.limit]
    odir = os.path.join(RUNS_ROOT, a.exp.upper()); os.makedirs(odir, exist_ok=True)
    status = {}
    todo = []
    for j in jobs:
        if os.path.exists(os.path.join(odir, j["id"] + ".json")):
            status[j["id"]] = "done"
        else:
            todo.append(j)
    print(f"[{utc()}] {a.exp}: {len(jobs)} jobs, {len(jobs) - len(todo)} done, running {len(todo)} on {a.workers} workers", flush=True)
    update_state(a.exp, jobs, status)
    # longest jobs first (declared cost) for better packing
    todo.sort(key=lambda j: -j.get("cost", 1))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_work, a.exp, j): j for j in todo}
        for f in as_completed(futs):
            jid, s, wall, err = f.result()
            status[jid] = s
            print(f"[{utc()}] {jid} {s} {wall:.0f}s" + (f"\n{err}" if err else ""), flush=True)
            update_state(a.exp, jobs, status)
    nd = sum(v == "done" for v in status.values())
    print(f"[{utc()}] {a.exp} finished: {nd}/{len(jobs)} done", flush=True)


if __name__ == "__main__":
    main()
