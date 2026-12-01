"""R010 budget-enforced job runner.
  python scripts_r010/runner10.py EXP [--workers N] [--only S] [--limit K] [--cap S] [--retry]
Each job runs in its own process (jobexec10.py). Before a launch the runner reserves the job's full cap:
    ledger_used + sum(cap of running jobs) + cap_new <= total_cpu_h*3600 - stop_margin
otherwise no new job starts (BUDGET_STOP). A job past its cap is terminated (KILLED_CAP); its CPU is read from the
process handle after the kill and charged. Every outcome goes to the append-only CPU ledger.
Finished jobs (OK json, or SOFTCAP/KILLED/FAILED unless --retry) are skipped."""
import os, sys, json, time, subprocess, argparse, importlib
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
import budget10 as B


def done(exp, jid, retry):
    d = os.path.join(B.RUNS, exp)
    if os.path.exists(os.path.join(d, jid + ".json")):
        return True
    if not retry and any(os.path.exists(os.path.join(d, f"{jid}.{s}.json")) for s in ("SOFTCAP", "FAILED", "KILLED_CAP")):
        return True
    return False


def write_state(exp, counts, t_start):
    st = dict(utc=B.utc(), exp=exp, counts=counts, ledger_cpu_h=B.ledger_used_s() / 3600, runner_started=t_start)
    tmp = os.path.join(B.RUNS, "EXECUTION_STATE.json.tmp"); json.dump(st, open(tmp, "w"), indent=1); os.replace(tmp, tmp[:-4])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--cap", type=float, default=0)
    ap.add_argument("--retry", action="store_true")
    ap.add_argument("--exp-budget-h", type=float, default=0, help="experiment line in the execution contract (CPU-h)")
    a = ap.parse_args()
    bud = B.budget(); total = bud["total_cpu_h"] * 3600 - bud["stop_new_margin_cpu_h"] * 3600
    if os.environ.get("R010_SELFTEST_TOTAL_S"):          # self-test of the budget stop only
        total = float(os.environ["R010_SELFTEST_TOTAL_S"])
    mod = importlib.import_module(f"exp_{a.exp}")
    pats = a.only.split(",")                       # comma = OR of substrings
    js = [j for j in mod.jobs() if any(p in j["id"] for p in pats) and not done(a.exp, j["id"], a.retry)]
    if a.limit:
        js = js[:a.limit]
    os.makedirs(os.path.join(B.RUNS, a.exp), exist_ok=True)
    t_start = B.utc(); counts = {}; running = {}; stop = False
    # freeze the code for this run: jobs execute from a snapshot, so later development cannot leak into running jobs
    import shutil
    snap = os.path.join(B.RUNS, "_snap", f"{a.exp}_{t_start.replace(':', '').replace('-', '')}_{os.getpid()}", "code")
    shutil.copytree(CODE, snap, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pt", "*.zip"))
    env = dict(os.environ, R010_REPO=os.path.dirname(CODE))
    print("code snapshot:", snap, flush=True)
    print(f"{len(js)} jobs; ledger {B.ledger_used_s()/3600:.3f} CPU-h; limit {total/3600:.2f}", flush=True)
    while js or running:
        # launch
        if not stop and os.path.exists(os.path.join(B.RUNS, a.exp + ".STOP")):     # graceful stop: no new launches, caps kept
            stop = True; print("STOP_FILE: no new launches; running jobs finish under their caps", flush=True)
        while js and len(running) < a.workers and not stop:
            j = js[0]; cap = float(a.cap or j.get("cap_s") or bud["default_job_cap_s"])
            reserved = sum(r["cap"] for r in running.values())
            if a.exp_budget_h and B.ledger_used_s(a.exp) + reserved + cap > a.exp_budget_h * 3600:
                stop = True; print(f"EXP_BUDGET_STOP: {a.exp} used {B.ledger_used_s(a.exp)/3600:.3f} h + reserved {reserved/3600:.3f} h + cap > {a.exp_budget_h} h", flush=True)
                break
            if B.ledger_used_s() + reserved + cap > total:
                stop = True; print(f"BUDGET_STOP: used {B.ledger_used_s()/3600:.3f} h + reserved {reserved/3600:.3f} h + cap {cap/3600:.3f} h > {total/3600:.2f} h", flush=True)
                break
            js.pop(0)
            log = open(os.path.join(B.RUNS, a.exp, j["id"] + ".log"), "w")
            p = subprocess.Popen([sys.executable, os.path.join(snap, "scripts_r010", "jobexec10.py"), a.exp, j["id"], str(cap)], stdout=log, stderr=subprocess.STDOUT, cwd=snap, env=env)
            running[j["id"]] = dict(p=p, cap=cap, t0=time.time(), start=B.utc(), log=log, last=0.0)
        if stop and not running:
            break
        time.sleep(0.5)
        for jid in list(running):
            r = running[jid]; p = r["p"]
            cpu = B.handle_cpu_s(p._handle)
            if cpu is not None:
                r["last"] = cpu
            rc = p.poll()
            status = None
            if rc is None and r["last"] >= r["cap"]:
                p.terminate(); p.wait(); status = "KILLED_CAP"
                cpu = B.handle_cpu_s(p._handle) or r["last"]
                json.dump(dict(id=jid, status=status, cpu_s=cpu, cap_s=r["cap"]), open(os.path.join(B.RUNS, a.exp, jid + ".KILLED_CAP.json"), "w"))
            elif rc is not None:
                cpu = B.handle_cpu_s(p._handle) or r["last"]
                status = {0: "OK", 2: "FAILED", 3: "SOFTCAP"}.get(rc, f"EXIT_{rc}")
            if status:
                r["log"].close()
                B.ledger_append(dict(exp=a.exp, id=jid, status=status, cpu_s=cpu, wall_s=time.time() - r["t0"], cap_s=r["cap"], start_utc=r["start"], end_utc=B.utc(), pid=p.pid))
                counts[status] = counts.get(status, 0) + 1
                print(jid, status, f"{cpu:.1f}s", flush=True)
                del running[jid]; write_state(a.exp, counts, t_start)
    import time as _t
    B.ledger_append(dict(exp=a.exp, id="RUNNER_OVERHEAD", status="OK", cpu_s=_t.process_time(), start_utc=t_start, end_utc=B.utc()))
    write_state(a.exp, counts, t_start)
    print("done", counts, f"ledger {B.ledger_used_s()/3600:.3f} CPU-h", flush=True)


if __name__ == "__main__":
    main()
