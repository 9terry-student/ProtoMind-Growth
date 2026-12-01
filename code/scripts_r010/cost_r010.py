"""CPU cost summary from the append-only ledger -> analysis_r010/COST.json."""
import os, json, collections
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
L = [json.loads(l) for l in open(os.path.join(REPO, "runs_r010", "CPU_LEDGER.jsonl"), encoding="utf-8") if l.strip()]
by = collections.defaultdict(lambda: dict(cpu_h=0.0, status=collections.Counter(), max_job_s=0.0))
for r in L:
    b = by[r["exp"]]; c = float(r.get("cpu_s") or 0); b["cpu_h"] += c / 3600; b["status"][r["status"]] += 1
    if r["id"] != "RUNNER_OVERHEAD": b["max_job_s"] = max(b["max_job_s"], c)
out = dict(total_cpu_h=sum(b["cpu_h"] for b in by.values()), budget_cpu_h=30.0,
           by_exp={k: dict(cpu_h=round(v["cpu_h"], 3), status=dict(v["status"]), max_job_s=round(v["max_job_s"], 1)) for k, v in by.items()},
           over_cap_jobs=[dict(exp=r["exp"], id=r["id"], cpu_s=r["cpu_s"], status=r["status"]) for r in L
                          if r["id"] != "RUNNER_OVERHEAD" and float(r.get("cpu_s") or 0) > 1200 * 1.01])
json.dump(out, open(os.path.join(REPO, "analysis_r010", "COST.json"), "w"), indent=1)
print(round(out["total_cpu_h"], 2), {k: v["cpu_h"] for k, v in out["by_exp"].items()}, "over-cap:", len(out["over_cap_jobs"]))
