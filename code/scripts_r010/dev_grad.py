"""dev probe (metered): RKL-0 with the gradient latent on one TempWorld10 life + GRU world-model baseline."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE); sys.path.insert(0, HERE)
import numpy as np
from common10 import geo
from worlds10 import make_world, collect_with_state, hidden_of, functional_formation
from rkl.core import RKL, Config
from rkl.expr import Evaluator, Registry
from rkl.grad import gru_world_model
world, root, ne = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(root); W = make_world(world, rng)
O, A, S = collect_with_state(W, rng, 64); Ot, At, St = collect_with_state(W, rng, 32); O, A = O[:ne], A[:ne]
Y = (3, 4, 5, 6) if world == "tw" else (4, 5, 6, 7)
t0 = time.process_time(); reg = Registry()
core = RKL(W.d_o, W.m, Config(seed=root, grad_latent=True), reg).form(Evaluator(O, A, W.m, reg), born=ne)
evte = Evaluator(Ot, At, W.m, reg)
nm = core.predict_nmse(Evaluator(O, A, W.m, reg), evte, range(W.d_o))
print("rkl_g cpu", round(time.process_time() - t0), "y", round(geo(nm[j] for j in Y), 4), "grad_fits", core.grad_fits)
print({k: round(v["corr"], 2) for k, v in functional_formation(evte, core.all_structures(), hidden_of(world, W, St, Ot)).items()})
for e in core.events:
    if "grad_G_cf" in e: print(e["target"], round(e["G_cf"]), "grad", round(e["grad_G_cf"]), e["outcome"], e.get("expr", "")[:90], e.get("grad_distill", {}).get("best", "")[:60], [ (i["status"], i["steps"]) for i in e["grad_info"]])
t0 = time.process_time()
nm2, model, info = gru_world_model(Evaluator(O, A, W.m, reg), evte, W.d_o, W.m, seed=root)
print("gru cpu", round(time.process_time() - t0), "y", round(geo(nm2[j] for j in Y), 4), info["status"], info["steps"], info["best_step"])
