"""Development end-to-end check (not a result): one job path of every experiment at small
budgets, written to runs_fkc002/<name>.  python -m fkc002.tests.e2e_dev [name]"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["FKC2_RUNS"] = os.path.join(ROOT, "runs_fkc002", sys.argv[1] if len(sys.argv) > 1 else "e2e_dev")

from fkc002.experiments import exp_e1, exp_e2, exp_e3, exp_e4, exp_e5, runner  # noqa: E402

SQUAG = "T3_021210102"
E1_FKC2 = ("AND", "T3_012120201", SQUAG, "T3_010112022")
PLAN = [
    ("e1", exp_e1, 6.0, lambda j: j["id"].endswith("_s0") and (
        (j["world"] == SQUAG and j["cond"] == "FKC1") or (j["world"] in E1_FKC2 and j["cond"] == "FKC2"))),
    ("e3", exp_e3, 3.0, lambda j: j["world"] == SQUAG and j["e1_seed_idx"] == 0),
    ("e4", exp_e4, 3.0, lambda j: j["world"] == SQUAG and j["e1_seed_idx"] == 0),
    ("e5", exp_e5, 3.0, lambda j: j["test"] == "Z3P" and j["e1_seed_idx"] == 0),
    ("e2", exp_e2, 6.0, lambda j: j["id"] == "e2_T3_012120201_NO_DIAG_s0"),
]

assert runner.RUNS == os.environ["FKC2_RUNS"]
for name, mod, budget, keep in PLAN:
    mod.BUDGET = budget
    os.makedirs(os.path.join(runner.RUNS, name), exist_ok=True)
    for job in [j for j in mod.jobs() if keep(j)]:
        jid, status, cpu = runner._one((name, job))
        print(name, jid, status, round(cpu, 1), flush=True)
print("E2E_DONE")
