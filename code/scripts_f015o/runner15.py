"""F015 Track O budget-enforced job runner (copied from R013 runner13).
  python scripts_f015o/runner15.py EXP [--workers N] [--only S] [--limit K] [--cap S] [--retry] [--exp-budget-h H]
- Jobs run from a frozen code snapshot (runs_f015o/_snap/...), so later development never leaks into a running experiment.
- Each job: LAUNCH record (reservation) -> process in a tree Job Object (OS per-job user-time limit = remaining budget)
  and its own Job Object (OS per-process limit = 1.05 cap), both KILL_ON_JOB_CLOSE -> END record with measured CPU.
- A launch needs committed + cap <= total - margin (and the experiment line, if given). STOP file runs_f015o/EXP.STOP:
  no new launches; running jobs finish under their caps. Killing this runner kills its whole job tree (OS)."""
import os, sys, json, time, subprocess, argparse, importlib, shutil, uuid
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
import budget15 as B


def done(exp, jid, retry):
    d = os.path.join(B.RUNS, exp)
    if os.path.exists(os.path.join(d, jid + ".json")):
        return True
    return not retry and any(os.path.exists(os.path.join(d, f"{jid}.{s}.json")) for s in ("SOFTCAP", "FAILED", "KILLED_CAP"))


def write_state(exp, counts, t_start):
    st = dict(utc=B.utc(), exp=exp, counts=counts, committed_cpu_h=B.committed_s() / 3600, runner_started=t_start, runner_pid=os.getpid())
    tmp = os.path.join(B.RUNS, f"STATE_{exp}.json.tmp"); json.dump(st, open(tmp, "w"), indent=1); os.replace(tmp, tmp[:-4])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--cap", type=float, default=0)
    ap.add_argument("--retry", action="store_true"); ap.add_argument("--exp-budget-h", type=float, default=0); ap.add_argument("--line", default="")
    ap.add_argument("--code", default="", help="snapshot this code dir instead of the working code (verification reruns)")
    a = ap.parse_args()
    os.makedirs(B.RUNS, exist_ok=True)
    n_orph = B.reconcile()
    if n_orph:
        print(f"reconciled {n_orph} orphan reservations (charged at cap)", flush=True)
    bud = B.budget(); total = (bud["total_cpu_h"] - bud["stop_new_margin_cpu_h"]) * 3600
    if os.environ.get("F015O_SELFTEST_TOTAL_S"):
        total = float(os.environ["F015O_SELFTEST_TOTAL_S"])
    src = os.path.abspath(a.code) if a.code else CODE
    if a.code:
        sys.path.insert(0, os.path.join(src, "scripts_f015o")); sys.path.insert(0, src)
    mod = importlib.import_module(f"exp_{a.exp}")
    pats = a.only.split(",")
    js = [j for j in mod.jobs() if any(p in j["id"] for p in pats) and not done(a.exp, j["id"], a.retry)]
    if a.limit:
        js = js[:a.limit]
    os.makedirs(os.path.join(B.RUNS, a.exp), exist_ok=True)
    t_start = B.utc(); counts = {}; running = {}; stop = False
    snap = os.path.join(B.RUNS, "_snap", f"{a.exp}_{t_start.replace(':', '').replace('-', '')}_{os.getpid()}", "code")
    shutil.copytree(src, snap, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pt", "*.zip"))
    env = dict(os.environ, F015O_REPO=os.path.dirname(CODE), PYTHONUTF8="1")
    tree = B.make_job(job_user_s=max(total - B.committed_s(), 1.0))      # OS backstop on the whole tree
    print("code snapshot:", snap, flush=True)
    print(f"{len(js)} jobs; committed {B.committed_s()/3600:.3f} CPU-h; limit {total/3600:.2f}", flush=True)
    while js or running:
        if not stop and os.path.exists(os.path.join(B.RUNS, a.exp + ".STOP")):
            stop = True; print("STOP_FILE: no new launches; running jobs finish under their caps", flush=True)
        while js and len(running) < a.workers and not stop:
            j = js[0]; cap = float(a.cap or j.get("cap_s") or bud["default_job_cap_s"])
            line = a.line or a.exp
            if a.exp_budget_h and B.committed_s(line) + cap > a.exp_budget_h * 3600:
                stop = True; print(f"LINE_BUDGET_STOP: {line} committed {B.committed_s(line)/3600:.3f} h + cap > {a.exp_budget_h} h", flush=True); break
            if B.committed_s() + cap > total:
                stop = True; print(f"BUDGET_STOP: committed {B.committed_s()/3600:.3f} h + cap {cap/3600:.3f} h > {total/3600:.2f} h", flush=True); break
            js.pop(0); uid = uuid.uuid4().hex[:12]
            B.ledger_append(dict(kind="LAUNCH", uid=uid, exp=a.exp, id=j["id"], cap_s=cap, runner_pid=os.getpid(), start_utc=B.utc()))
            log = open(os.path.join(B.RUNS, a.exp, j["id"] + ".log"), "w")
            p = subprocess.Popen([sys.executable, os.path.join(snap, "scripts_f015o", "jobexec15.py"), a.exp, j["id"], str(cap)],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=snap, env=env)
            pj = B.make_job(proc_user_s=1.05 * cap)
            try:
                B.assign(tree, p._handle); B.assign(pj, p._handle)
            except OSError as ex:
                p.kill(); p.wait(); print("JOB_OBJECT_FAIL", ex, flush=True)
                B.ledger_append(dict(kind="END", uid=uid, exp=a.exp, id=j["id"], status="JOBOBJ_FAIL", cpu_s=B.handle_cpu_s(p._handle) or 0.0, cap_s=cap, end_utc=B.utc()))
                stop = True; break
            running[j["id"]] = dict(p=p, cap=cap, t0=time.time(), start=B.utc(), log=log, last=0.0, uid=uid, job=pj)
        if stop and not running:
            break
        time.sleep(0.5)
        for jid in list(running):
            r = running[jid]; p = r["p"]
            cpu = B.handle_cpu_s(p._handle)
            if cpu is not None:
                r["last"] = cpu
            rc = p.poll(); status = None
            if rc is None and r["last"] >= r["cap"]:
                p.terminate(); p.wait(); status = "KILLED_CAP"
            elif rc is not None:
                status = {0: "OK", 2: "FAILED", 3: "SOFTCAP"}.get(rc, f"EXIT_{rc}")
                if status.startswith("EXIT") and r["last"] >= 0.95 * r["cap"]:
                    status = "KILLED_CAP_OS"
            if status:
                cpu = B.handle_cpu_s(p._handle) or r["last"]
                if status.startswith("KILLED"):
                    json.dump(dict(id=jid, status=status, cpu_s=cpu, cap_s=r["cap"]), open(os.path.join(B.RUNS, a.exp, jid + ".KILLED_CAP.json"), "w"))
                r["log"].close(); B.k32.CloseHandle(r["job"])
                B.ledger_append(dict(kind="END", uid=r["uid"], exp=a.exp, id=jid, status=status, cpu_s=cpu, wall_s=time.time() - r["t0"],
                                     cap_s=r["cap"], start_utc=r["start"], end_utc=B.utc(), pid=p.pid))
                counts[status] = counts.get(status, 0) + 1
                print(jid, status, f"{cpu:.1f}s", flush=True)
                del running[jid]; write_state(a.exp, counts, t_start)
    B.ledger_append(dict(kind="END", uid="overhead_" + uuid.uuid4().hex[:8], exp=a.exp, id="RUNNER_OVERHEAD", status="OK",
                         cpu_s=time.process_time(), start_utc=t_start, end_utc=B.utc()))
    write_state(a.exp, counts, t_start)
    print("done", counts, f"committed {B.committed_s()/3600:.3f} CPU-h", flush=True)


if __name__ == "__main__":
    main()
