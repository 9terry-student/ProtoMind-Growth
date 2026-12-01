"""Meter a prototype command under an OS Job Object CPU cap and append LAUNCH/END records to
preresearch_003_opus/results/CPU_LEDGER.jsonl (R011-R013 ledger discipline). python meter_pr003.py LABEL CAP_S -- cmd ..."""
import os, sys, json, time, subprocess, uuid
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "code", "scripts_r013"))
import budget13 as B
LEDGER = os.path.join(os.path.dirname(HERE), "results", "CPU_LEDGER.jsonl"); TOTAL_S = 4.0 * 3600


def spent():
    if not os.path.exists(LEDGER):
        return 0.0
    rs = [json.loads(l) for l in open(LEDGER, encoding="utf-8") if l.strip()]; op = {}; t = 0.0
    for r in rs:
        if r["kind"] == "LAUNCH":
            op[r["uid"]] = r["cap_s"]
        else:
            t += r["cpu_s"]; op.pop(r["uid"], None)
    return t + sum(op.values())


def app(rec):
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


label, cap = sys.argv[1], float(sys.argv[2]); cmd = sys.argv[sys.argv.index("--") + 1:]
if spent() + cap > TOTAL_S:
    sys.exit(f"BUDGET_STOP: spent+reserved {spent()/3600:.3f} h + cap {cap/3600:.3f} h > 4 h")
uid = uuid.uuid4().hex[:12]; t0 = time.time(); start = B.utc()
app(dict(kind="LAUNCH", uid=uid, id=label, cap_s=cap, start_utc=start))
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")
p = subprocess.Popen(cmd, env=env); job = B.make_job(proc_user_s=1.05 * cap); B.assign(job, p._handle)
rc = p.wait(); cpu = B.handle_cpu_s(p._handle) or 0.0
app(dict(kind="END", uid=uid, id=label, status="OK" if rc == 0 else f"EXIT_{rc}", cpu_s=cpu, wall_s=time.time() - t0, cap_s=cap, start_utc=start,
         end_utc=B.utc(), cmd=" ".join(cmd)[:300]))
print(f"[meter] {label} rc={rc} cpu={cpu:.1f}s total={spent()/3600:.3f}h", file=sys.stderr); sys.exit(rc)
