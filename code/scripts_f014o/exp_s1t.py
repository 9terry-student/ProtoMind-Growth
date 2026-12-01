"""S1-T (R013-T direct comparison, DEV data replay): calibrated trust at small experience. Universes 984501-984512.
Parent life: 16 episodes of depth-1 physics tasks (worlds12 task_set 'parent') -> LCN-0 library (one context).
Child life: depth-2 tasks ('child'), n in {1, 2, 4} episodes, 16 test episodes (identical data to R13-T).
Arms: lcn_know / lcn_fresh / lcn_rand (random twin) / lcn_corrupt (corrupted twin: values shifted with the R013
'corrupt' rule, the library CLAIMS own evidence for them) / lcn_irr (parent of another universe) / lcn_know_nolineage.
Utilisation = share of child targets whose structures use parent cells."""
import time, copy
import numpy as np
import budgetf as B
from chainf import twin_lcn, cfg_for, geo, oracle_nmse, Y, _clean
from worlds_f014o import Universe13, Life, task_set
from lcn0.learner import LCN0
from lcn0.cells import Library

ROOTS = list(range(984501, 984513)); NS = (1, 2, 4)
ARMS = ("lcn_know", "lcn_fresh", "lcn_rand", "lcn_corrupt", "lcn_irr", "lcn_know_nolineage")


def parent(root, arm, phys_root=None):
    uni = Universe13(root, phys_root=phys_root)
    P = Life(uni, task_set("parent", np.random.default_rng([root, 3])), root * 10 + 1); O, A, Z = P.collect(16, 0)
    core = LCN0(cfg_for(arm), Library()); t0 = time.process_time(); core.learn(O, A, 0)
    return core.lib, dict(cpu_s=time.process_time() - t0, structures=core.structures(), n_cells=len(core.lib.cells))


def run(job):
    root, arm = job["root"], job["arm"]; out = dict(id=job["id"], root=root, arm=arm, children={})
    B.STATE["phase"] = "parent"
    if arm == "lcn_fresh":
        plib, pinfo = Library(), dict(cpu_s=0.0)
    else:
        plib, pinfo = parent(root, arm, phys_root=root * 100 + 50 if arm == "lcn_irr" else None)
        if arm == "lcn_rand":
            plib = twin_lcn(plib, np.random.default_rng([root, 5]), "rand")
        elif arm == "lcn_corrupt":
            plib = twin_lcn(plib, np.random.default_rng([root, 5]), "corrupt")
    out["parent"] = pinfo
    uni = Universe13(root); C = Life(uni, task_set("child", np.random.default_rng([root, 4])), root * 10 + 2)
    Ot, At, Zt = C.collect(16, 1)
    for n in NS:
        B.STATE["phase"] = f"n{n}"; O, A, Z = C.collect(n, 0)
        lib = copy.deepcopy(plib); core = LCN0(cfg_for(arm), lib); t0 = time.process_time()
        rec = core.learn(O, A, 1); cpu = time.process_time() - t0
        nm = core.predict_nmse(O, A, Ot, At); orc = oracle_nmse(O, A, Z, Ot, At, Zt)
        use = {str(j): any(core.lib.cells[c]["born"] == 0 for f in fs for c, _ in f["word"]) or
               any(bool(f.get("gate")) and core.lib.cells[f["gate"][0]]["born"] == 0 for f in fs) for j, fs in core.S.items()}
        out["children"][str(n)] = dict(nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), oracle_geo=geo(orc.values()), cpu_s=cpu,
                                       uses_parent=use, structures=core.structures(), kinds={str(j): v.get("kind") for j, v in rec["targets"].items()},
                                       events=_clean(rec["events"]))
    out["provenance"] = dict(world="EVALUATOR (worlds13/worlds12, R013 DEV data replay)", knowledge="CORE_GENERATED (independent prototype)",
                             controls="RANDOM / CORRUPTED twins (experimenter)")
    return out


def jobs():
    return [dict(id=f"s1t_{arm}_{root}", root=root, arm=arm, cap_s=600) for arm in ARMS for root in ROOTS]
