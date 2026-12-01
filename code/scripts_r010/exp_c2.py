"""R10-C life 2: cost-aware operation units on comp8h (hidden intermediate), small data.
Lineage i: life-1 units from c1_{975401+i}; life-2 world comp8h root 975411+i; 64 episodes drawn then the first ne in
{8, 16}; 32 test episodes. Arms:
  cps0       no units                                  (CPS-0)
  u_r009     R009 top-2 units, uncapped instantiation  (ne 8 only, job cap 600 s: shows the cost tail under the cap)
  u_cost     cost-aware units: all positive-gain templates, value/cost knapsack per round, budget = |base grammar|
  shuf_cost  random templates with the same size / arg counts as the u_cost pool, same budget rule
  rkl        RKL-0 representation path, no units
  rkl_ucost  RKL-0 + cost-aware units
Metrics: functional formation (gen1..gen4, side), NMSE_y, CPU, candidate evaluations, unit choice logs."""
import os, json, ast, time
import numpy as np
import budget10 as B
from common10 import code_hash, geo
from worlds10 import make_world, collect_with_state, hidden_of, functional_formation
from rkl.core import RKL, Config
from rkl.units10 import RKLU, random_like
from rkl.expr import Evaluator, Registry

NTEST = 32


def life1(root):
    r = json.load(open(os.path.join(B.RUNS, "c1", f"c1_{root}.json"), encoding="utf-8"))
    load = lambda us: [(ast.literal_eval(u["tmpl"]), u["poles"], u["info"]) for u in us]
    return r, load(r["r009_units"]), load(r["pool"])


def run(job):
    i, ne, arm = job["i"], job["ne"], job["arm"]
    l1, r009, pool = life1(975401 + i)
    rng = np.random.default_rng(975411 + i); W = make_world("comp8h", rng)
    O, A, S = collect_with_state(W, rng, 64); Ot, At, St = collect_with_state(W, rng, NTEST)
    O, A = O[:ne], A[:ne]
    reg = Registry(); base = dict(seed=975411 + i, check=B.check)
    if arm == "cps0":
        core = RKL(8, 4, Config(latent=False, **base), reg)
    elif arm == "u_r009":
        core = RKL(8, 4, Config(latent=False, units=[(t, p) for t, p, _ in r009], **base), reg)
    elif arm == "u_cost":
        core = RKLU(8, 4, Config(latent=False, unit_pool=pool, **base), reg)
    elif arm == "shuf_cost":
        core = RKLU(8, 4, Config(latent=False, unit_pool=random_like(pool, 975451 + i), **base), reg)
    elif arm == "rkl":
        core = RKL(8, 4, Config(**base), reg)
    elif arm == "rkl_ucost":
        core = RKLU(8, 4, Config(unit_pool=pool, **base), reg)
    t0 = time.process_time()
    B.STATE.update(phase="form", arm=arm)
    core.form(Evaluator(O, A, 4, reg), born=ne)
    evte = Evaluator(Ot, At, 4, reg)
    nm = core.predict_nmse(Evaluator(O, A, 4, reg), evte, range(8))
    form = functional_formation(evte, core.all_structures(), hidden_of("comp8h", W, St, Ot))
    return dict(id=job["id"], i=i, ne=ne, arm=arm, life1_root=975401 + i, root=975411 + i, formation=form,
                nmse={str(j): nm[j] for j in range(8)}, nmse_y_geo=geo(nm[j] for j in (4, 5, 6, 7)), knowledge=core.export(),
                n_cand_evals=int(core.n_cand_evals), unit_log=getattr(core, "unit_log", None), life1_cpu_s=l1["life1_cpu_s"],
                max_r009_size=l1["max_r009_size"], core_cpu_s=time.process_time() - t0,
                code_sha=code_hash(["rkl/core.py", "rkl/units10.py", "rkl/expr.py", "scripts_r010/exp_c2.py"]))


def jobs():
    out = []
    for i in range(8):
        for ne in (16, 8):
            for arm in ("cps0", "u_cost", "shuf_cost", "rkl", "rkl_ucost") + (("u_r009",) if ne == 8 else ()):
                j = dict(id=f"c2_{arm}_ne{ne}_{i}", i=i, ne=ne, arm=arm)
                if arm == "u_r009":
                    j["cap_s"] = 600
                out.append(j)
    return out
