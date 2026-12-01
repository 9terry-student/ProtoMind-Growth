"""development probe (metered): one RKL-0 life on CompWorld8; prints structures, events, cost, functional formation."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE); sys.path.insert(0, HERE)
import numpy as np
from common10 import episodes, geo
from rkl.core import RKL, Config
from rkl.expr import Evaluator, Registry
from kcg.worlds8 import CompWorld8
world, root, ne = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); kw = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
r = np.random.default_rng(root); W = CompWorld8(r, hidden=world == "comp8h")
O, A = episodes(W, r, ne); Ot, At = episodes(W, r, 32)
t0 = time.process_time(); reg = Registry()
core = RKL(8, 4, Config(seed=root, **kw), reg).form(Evaluator(O, A, 4, reg), born=ne)
cpu = time.process_time() - t0
nm = core.predict_nmse(Evaluator(O, A, 4, reg), Evaluator(Ot, At, 4, reg), range(8))
print("roles a b c d", W.a_, W.b_, W.c_, W.d_, "cpu", round(cpu, 1), "cand", core.n_cand_evals, "nmse_y", round(geo(nm[j] for j in range(4, 8)), 5))
for j, fs in core.S.items(): print(j, [repr(f) for f in fs])
for e in core.events: print({k: e[k] for k in ("target", "G_cf", "gate", "outcome") if k in e}, e.get("expr", ""), e.get("sources", "")[:2])
