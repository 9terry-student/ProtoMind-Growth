"""Meter any probe/analysis command into the R012 CPU ledger under a Job Object cap:
  python scripts_r012/meter12.py LABEL [--cap S] -- cmd args..."""
import os, sys, time, subprocess, uuid
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import budget12 as B
label = sys.argv[1]; cap = 1200.0
if "--cap" in sys.argv[:sys.argv.index("--")]:
    cap = float(sys.argv[sys.argv.index("--cap") + 1])
cmd = sys.argv[sys.argv.index("--") + 1:]
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")
uid = uuid.uuid4().hex[:12]
B.ledger_append(dict(kind="LAUNCH", uid=uid, exp="PROBE", id=label, cap_s=cap, runner_pid=os.getpid(), start_utc=B.utc()))
t0 = time.time(); start = B.utc()
p = subprocess.Popen(cmd, env=env); job = B.make_job(proc_user_s=1.05 * cap); B.assign(job, p._handle)
rc = p.wait(); cpu = B.handle_cpu_s(p._handle) or 0.0
B.ledger_append(dict(kind="END", uid=uid, exp="PROBE", id=label, status="OK" if rc == 0 else f"EXIT_{rc}", cpu_s=cpu, wall_s=time.time() - t0,
                     cap_s=cap, start_utc=start, end_utc=B.utc(), cmd=" ".join(cmd)[:300]))
print(f"[meter] {label} rc={rc} cpu={cpu:.1f}s wall={time.time()-t0:.1f}s committed={B.committed_s()/3600:.3f}h", file=sys.stderr)
sys.exit(rc)
