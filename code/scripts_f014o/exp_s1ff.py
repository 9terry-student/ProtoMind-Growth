"""S1-FF (R013-FF direct comparison, DEV data replay): FULLY FORWARD learning at episode granularity. For every child
episode e = 2..5 the WHOLE LCN-0 procedure (structure, cells, joint estimation) is run on episodes < e only (from the parent
library copy) and episode e is predicted; prequential code = sum_e (T/2) log(MSE_e). Universes 984611-984622."""
import time, copy
import numpy as np
import budgetf as B
from chainf import twin_lcn, cfg_for, geo, Y
from worlds_f014o import Universe13, Life, task_set
from exp_s1t import parent
from lcn0.learner import LCN0
from lcn0.cells import Library

ROOTS = list(range(984611, 984623)); NE = 5
ARMS = ("lcn_know", "lcn_fresh", "lcn_rand")


def run(job):
    root, arm = job["root"], job["arm"]; out = dict(id=job["id"], root=root, arm=arm, steps=[])
    B.STATE["phase"] = "parent"
    if arm == "lcn_fresh":
        plib = Library()
    else:
        plib, _ = parent(root, arm)
        if arm == "lcn_rand":
            plib = twin_lcn(plib, np.random.default_rng([root, 5]), "rand")
    C = Life(Universe13(root), task_set("child", np.random.default_rng([root, 4])), root * 10 + 2)
    O, A, Z = C.collect(NE, 0)
    for e in range(1, NE):
        B.STATE["phase"] = f"e{e}"; core = LCN0(cfg_for(arm), copy.deepcopy(plib)); t0 = time.process_time()
        core.learn(O[:e], A[:e], 1)
        nm = core.predict_nmse(O[:e], A[:e], O[e:e + 1], A[e:e + 1])
        out["steps"].append(dict(train_episodes=e, nmse_next={str(j): nm[j] for j in Y}, nmse_next_geo=geo(nm.values()), cpu_s=time.process_time() - t0,
                                 structures=core.structures()))
    out["ff_code_nats"] = float(sum(0.5 * 64 * np.log(max(s["nmse_next_geo"], 1e-12)) for s in out["steps"]))
    out["provenance"] = dict(world="EVALUATOR (worlds13, R013 DEV data replay)", knowledge="CORE_GENERATED (independent prototype)", controls="RANDOM twins (experimenter)")
    return out


def jobs():
    return [dict(id=f"s1ff_{arm}_{root}", root=root, arm=arm, cap_s=600) for arm in ARMS for root in ROOTS]
