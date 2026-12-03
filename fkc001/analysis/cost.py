"""CPU accounting from the run files (agent CPU = summary.t / probe trace; evaluation CPU = eval_cpu)."""
import glob
import json
import os

from fkc001.experiments.runner import RUNS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    out = {}
    for exp in ("p0", "e1", "e2", "e3", "e4"):
        agent = ev = wall = 0.0
        n = 0
        for p in glob.glob(os.path.join(RUNS, exp, "*.json")):
            if p.endswith(".FAILED.json"):
                continue
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
            n += 1
            wall += r["run_meta"]["wall"]
            if "summary" in r:
                agent += r["summary"]["t"]
            elif "probe" in r:
                agent += r["probe"]["trace"][-1][0] if r["probe"]["trace"] else 0.0
            for e in r.get("evals", []) + ([r["eval"]] if "eval" in r else []):
                ev += e.get("eval_cpu", 0.0)
        out[exp] = dict(runs=n, agent_cpu_h=round(agent / 3600, 3), eval_cpu_h=round(ev / 3600, 3),
                        worker_wall_h=round(wall / 3600, 3))
    out["total"] = {k: round(sum(v[k] for v in out.values()), 3) for k in ("agent_cpu_h", "eval_cpu_h", "worker_wall_h")}
    with open(os.path.join(ROOT, "results", "cost.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
