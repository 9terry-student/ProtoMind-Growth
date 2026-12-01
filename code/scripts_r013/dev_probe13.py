"""R013 development probe (dev roots 984011-984019 only, excluded from experiments). One hidden-atom chain, 3 lives:
python scripts_r013/dev_probe13.py ROOT LIVES ARM"""
import sys, time, json
import numpy as np
sys.path.insert(0, "scripts_r013"); sys.path.insert(0, ".")
from worlds13 import Universe13, Life, hidden_tree, concept_audit, canon
from common13 import geo
from rkl3.core3 import RKL3, Config3, Library3, consolidate
from rkl2.core2 import RKL2, Config2, Library, Ev

root, lives, arm = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
Y = (3, 4, 5, 6); lib = Library3() if arm != "rkl2" else Library(); meta = dict(gate_counts={})
for g in range(lives):
    r = np.random.default_rng([root, 20, g]); tasks = [hidden_tree(r) for _ in range(4)]
    uni = Universe13(root); L = Life(uni, tasks, root * 100 + g)
    O, A, Z = L.collect(2, 0); Ot, At, Zt = L.collect(16, 1)
    t0 = time.process_time()
    if arm == "rkl2":
        start = lib.carried(0.5) if g else Library()
        core = RKL2(7, 3, Config2(targets=list(Y), meta=meta), start)
    else:
        start = lib.carried(0.5) if (g and arm == "kal") else Library3()
        core = RKL3(7, 3, Config3(targets=list(Y), meta=meta), start)
    core.form(Ev(O, A, 3, core.lib), born=g); cpu = time.process_time() - t0
    nm = core.predict_nmse(O, A, Ot, At, Y)
    hows = [core.lib.mods[e[1]].get("how") for fs in core.S.values() for e in fs]
    print(f"life {g} tasks {[canon(t) for t in tasks]}")
    print(f"  nmse {geo(nm.values()):.4f} {[round(nm[j],3) for j in Y]} cpu {cpu:.1f}s hows {hows}")
    if arm != "rkl2":
        nxt = core.lib.carried(1.0); t1 = time.process_time()
        rep = consolidate(nxt, g, core.proposed, core.cfg)
        print(f"  abduce {core.n_abduce} consolidate {time.process_time()-t1:.1f}s events {[e['event'] for e in rep['events']]}")
        print("  code", {k: round(v, 1) for k, v in rep["code_before"].items()}, "->", {k: round(v, 1) for k, v in rep["code_after"].items()})
        au = concept_audit(nxt.K, uni)
        print("  audit", au["true_found"], "false", au["false_revs"], "chunkR", au["chunk_R"], "n", au["n_concepts"])
        for d in au["rev_detail"]:
            print("    ", d)
        lib = nxt
    else:
        lib = core.lib
    for k, v in core.gate_use.items():
        meta["gate_counts"][k] = meta["gate_counts"].get(k, 0.0) + v
