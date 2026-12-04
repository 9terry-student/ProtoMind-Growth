"""Development cost probe (not a result): agent and evaluation CPU of one registered-length
run.  python -m fkc002.tests.cost_probe WORLD COND BUDGET"""
import sys
import time

from fkc002.experiments.common import develop

world, cond, budget = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.process_time()
res = develop(world, cond, 1104993, budget)
ev = res["evals"][-1]
print(world, cond, "agent_t", res["summary"]["t"], "eval_cpu", ev["eval_cpu"],
      "n_theory", ev["n_theory"], "M", ev.get("M"), "total_cpu", round(time.process_time() - t0, 1), flush=True)
