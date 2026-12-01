"""R13-X (registered in a design-log addendum before launch): knowledge-generated nonlinear constructs. Universes
984631-984638. Parent: 16 episodes of depth-1 physics (as T). Child: child_x tasks (product K(x_a) D(x_b), latch gated by
the event K(x_a) > c, product R(x_c) x_a, control D.R(x_b)), n in {2, 4}. Arms: kalx_know / kalx_fresh / kalx_rand (RKL-3X
with event gates and products), kal_know / kal_fresh (RKL-3, no constructs)."""
import time, copy
import numpy as np
import budget13 as B
from common13 import geo
from worlds13 import Universe13, Life, child_x, formation
from rkl3.core3 import RKL3, Config3, Library3
from rkl3.nonlin import RKL3X, Config3X, EvX
from chain13 import twin3
from exp_t import parent

ROOTS = list(range(984631, 984639)); Y = (3, 4, 5, 6); M = 3; NS = (2, 4)
ARMS = ("kalx_know", "kalx_fresh", "kalx_rand", "kal_know")


def run(job):
    root, arm = job["root"], job["arm"]; out = dict(id=job["id"], root=root, arm=arm, children={})
    B.STATE["phase"] = "parent"
    if arm.endswith("fresh"):
        plib = Library3()
    else:
        plib, _ = parent(root, True)
        if arm.endswith("rand"):
            plib = twin3(plib, np.random.default_rng([root, 5]), "rand")
    C = Life(Universe13(root), child_x(np.random.default_rng([root, 4])), root * 10 + 2); Ot, At, Zt = C.collect(16, 1)
    for n in NS:
        B.STATE["phase"] = f"n{n}"; O, A, Z = C.collect(n, 0); lib = copy.deepcopy(plib); t0 = time.process_time()
        if arm.startswith("kalx"):
            core = RKL3X(7, M, Config3X(targets=list(Y), check=B.check), lib); core.form(EvX(O, A, M, core.lib), born=1)
        else:
            core = RKL3(7, M, Config3(targets=list(Y), check=B.check), lib); core.form(EvX(O, A, M, core.lib), born=1)
        cpu = time.process_time() - t0; nm = core.predict_nmse(O, A, Ot, At, Y); fm = formation(core, Ot, At, Zt)
        out["children"][str(n)] = dict(nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), formation=fm, cpu_s=cpu,
                                       structures={str(j): [repr(e) for e in fs] for j, fs in core.S.items()},
                                       hows=[core.lib.mods[e[1]].get("how") if isinstance(e[1], str) else e[0] for fs in core.S.values() for e in fs])
    out["provenance"] = dict(world="EVALUATOR (worlds13)", knowledge="CORE_GENERATED", combinators="HUMAN_SPECIFIED_PRIOR (event threshold, product)")
    return out


def jobs():
    return [dict(id=f"x_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
