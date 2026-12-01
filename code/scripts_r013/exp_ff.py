"""R13-FF (registered in design-log addendum before launch): FULLY FORWARD learning at episode granularity. For every
child episode e = 2..NE the WHOLE learning procedure (structure search, quantisation, concept formation, parameters) is
run on episodes < e only and episode e is predicted; prequential code = sum_e (T/2) log(MSE_e). No structure choice
sees the predicted episode; knowledge formed from episodes < e is the only knowledge used for e (formation time explicit).
Universes 984611-984622 (T design: parent 16 episodes depth-1 -> child depth-2 tasks). Arms kal_know, kal_fresh,
kal_rand. NE = 5 child episodes (4 predicted)."""
import time, copy
import numpy as np
import budget13 as B
from common13 import geo
from worlds13 import Universe13, Life, task_set
from rkl2.core2 import RKL2, Config2, Library, Ev
from rkl3.core3 import RKL3, Config3, Library3
from chain13 import twin3
from exp_t import parent
import exp_k_shim as KSHIM

ROOTS = list(range(984611, 984623)); Y = (3, 4, 5, 6); M = 3; NE = 5
ARMS = ("kal_know", "kal_fresh", "kal_rand")


def run(job):
    root, arm = job["root"], job["arm"]; kal = arm.startswith("kal"); out = dict(id=job["id"], root=root, arm=arm, steps=[])
    B.STATE["phase"] = "parent"
    if arm.endswith("fresh"):
        plib = Library3() if kal else Library()
    else:
        plib, _ = parent(root, kal)
        if arm == "kal_rand":
            plib = twin3(plib, np.random.default_rng([root, 5]), "rand")
    C = Life(Universe13(root), task_set("child", np.random.default_rng([root, 4])), root * 10 + 2)
    O, A, Z = C.collect(NE, 0)
    for e in range(1, NE):
        B.STATE["phase"] = f"e{e}"; lib = copy.deepcopy(plib); t0 = time.process_time()
        core = RKL3(7, M, Config3(targets=list(Y), check=B.check), lib) if kal else RKL2(7, M, Config2(targets=list(Y), check=B.check), lib)
        core.form(Ev(O[:e], A[:e], M, core.lib), born=1)
        nm = core.predict_nmse(O[:e], A[:e], O[e:e + 1], A[e:e + 1], Y)
        out["steps"].append(dict(train_episodes=e, nmse_next={str(j): nm[j] for j in Y}, nmse_next_geo=geo(nm.values()), cpu_s=time.process_time() - t0,
                                 structures={str(j): [repr(x) for x in fs] for j, fs in core.S.items()}))
    out["ff_code_nats"] = float(sum(0.5 * 64 * np.log(max(s["nmse_next_geo"], 1e-12)) for s in out["steps"]))
    out["provenance"] = dict(world="EVALUATOR (worlds13)", knowledge="CORE_GENERATED", controls="RANDOM twins (experimenter)")
    return out


def jobs():
    return [dict(id=f"ff_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
