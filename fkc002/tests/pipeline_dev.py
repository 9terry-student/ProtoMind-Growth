"""Development pipeline check (not a result): develop + assess for every agent kind, the
E5 randomised library, and evaluation cost.  python -m fkc002.tests.pipeline_dev"""
import json
import time

from fkc002.experiments.common import develop
from fkc002.experiments.exp_e5 import random_library

for world, cond, budget in [("T3_012120201", "FKC2", 8), ("T3_012120201", "FKC1", 8),
                            ("T3_012120201", "QS", 8), ("IMP", "FKC2", 15), ("IMP", "FKC1", 15),
                            ("NAND", "FKC2", 15)]:
    t0 = time.process_time()
    res = develop(world, cond, 1104997, budget)
    ev = res["evals"][-1]
    keep = {x: ev.get(x) for x in ("n_theory", "n_certified", "R_status", "M", "stop_reason",
                                   "certificate_audit", "rediscovery", "basis", "soundness",
                                   "cert_levels_canonical", "eval_cpu")}
    keep["PC"] = {m: round(c["PC"], 3) if c["PC"] is not None else None for m, c in ev["canon"].items()}
    print(world, cond, "agent_t", res["summary"]["t"], "total_cpu", round(time.process_time() - t0, 1))
    print("  ", json.dumps(keep, default=str))

lib = [(("v", 0), (0, 2, ("v", 1), ("v", 0))), ((0, 2, ("v", 0), (1, 2, ("v", 1), ("v", 2))), ("v", 0))]
print("random_library", random_library(lib, 1104999))
