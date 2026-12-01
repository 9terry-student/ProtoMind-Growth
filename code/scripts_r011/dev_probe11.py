"""Development probe (metered): python scripts_r011/dev_probe11.py WORLD ROOT NE ARM[,ARM...]"""
import os, sys, time, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
from worlds11 import make_world, collect_with_state, functional_formation
from rkl1.core1 import RKL1, Config1
from rkl1.expr1 import Library, episode_ev

world, root, ne, arms = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(",")
ARMS = {"rkl1": {}, "fixed": dict(lift="fixed", gates="fixed"), "nosel": dict(sel=False), "mix": dict(crit="mix", prior="uniform"),
        "cps": dict(latent=False), "uni": dict(prior="uniform")}
rng = np.random.default_rng(root); W = make_world(world, rng)
O, A, S = collect_with_state(W, rng, ne); Ot, At, St = collect_with_state(W, rng, 32)
for arm in arms:
    t0 = time.process_time(); lib = Library()
    core = RKL1(W.d_o, W.m, Config1(seed=root, **ARMS[arm]), lib)
    ev = episode_ev(O, A, W.m, lib); core.form(ev, born=0)
    evte = episode_ev(Ot, At, W.m, lib)
    nm = core.predict_nmse(episode_ev(O, A, W.m, lib), evte, range(3, 7))
    form = functional_formation(evte, core.all_structures(), W.hidden(St, Ot))
    ex = core.export()
    print(f"== {arm} cpu={time.process_time()-t0:.1f}s nmse_y={np.exp(np.mean(np.log(list(nm.values())))):.4f}", {k: round(v, 4) for k, v in nm.items()})
    print("  formation", {k: (round(v['corr'], 3), v['expr'][:60] if v['expr'] else None) for k, v in form.items()})
    print("  structures", ex["structures"])
    print("  ops", list(ex["operators"])[:8], "sel", list(ex["selective_operators"]), "lat", list(ex["latents"]))
    for e in ex["events"]:
        print("   ev t%s G=%.1f thr=%.1f %s %s share_k=%s parents=%s" % (e["target"], e["G"], e["threshold"], e["outcome"], e.get("expr", "")[:70],
              round(e.get("lineage", {}).get("share_knowledge", 0), 2) if e.get("lineage") else None, e.get("parents")))
