"""Meter any probe/analysis command into the R010 CPU ledger: python scripts_r010/meter10.py LABEL -- cmd args..."""
import os, sys, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import budget10 as B
label = sys.argv[1]; cmd = sys.argv[sys.argv.index("--") + 1:]
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
t0 = time.time(); start = B.utc()
p = subprocess.Popen(cmd, env=env); rc = p.wait()
cpu = B.handle_cpu_s(p._handle)
B.ledger_append(dict(exp="PROBE", id=label, status="OK" if rc == 0 else f"EXIT_{rc}", cpu_s=cpu, wall_s=time.time() - t0, start_utc=start, end_utc=B.utc(), cmd=" ".join(cmd)[:300]))
print(f"[meter] {label} rc={rc} cpu={cpu:.1f}s wall={time.time()-t0:.1f}s ledger={B.ledger_used_s()/3600:.3f}h", file=sys.stderr)
sys.exit(rc)
