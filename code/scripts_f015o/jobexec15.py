"""Run ONE job of scripts_f015o/exp_<EXP>.py in this process: python jobexec13.py EXP JOB_ID CAP_S.
Writes runs_f015o/<EXP>/<id>.json (OK) | .SOFTCAP.json (state saved) | .FAILED.json; never overwrites a result."""
import os, sys, json, time, importlib, traceback
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
import budget15 as B


def main():
    exp, jid, cap = sys.argv[1], sys.argv[2], float(sys.argv[3])
    B.arm(cap)
    mod = importlib.import_module(f"exp_{exp}")
    job = [j for j in mod.jobs() if j["id"] == jid][0]
    out_dir = os.path.join(B.RUNS, exp); os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, jid + ".json")
    t0 = time.time()
    try:
        r = mod.run(job)
        r["cpu_s"] = time.process_time(); r["wall_s"] = time.time() - t0; r["status"] = "OK"
        tmp = p + ".tmp"; json.dump(r, open(tmp, "w", encoding="utf-8"), indent=1, default=float); os.replace(tmp, p)
        print("OK", flush=True)
    except B.SoftCap as ex:
        json.dump(dict(job=job, status="SOFTCAP", msg=str(ex), state=B.STATE, cpu_s=time.process_time()),
                  open(p.replace(".json", ".SOFTCAP.json"), "w", encoding="utf-8"), indent=1, default=str)
        print("SOFTCAP", flush=True); sys.exit(3)
    except Exception:
        json.dump(dict(job=job, status="FAILED", error=traceback.format_exc(), state=B.STATE, cpu_s=time.process_time()),
                  open(p.replace(".json", ".FAILED.json"), "w", encoding="utf-8"), indent=1, default=str)
        print("FAILED", flush=True); sys.exit(2)


if __name__ == "__main__":
    main()
