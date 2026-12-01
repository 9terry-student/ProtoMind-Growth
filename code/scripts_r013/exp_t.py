"""R13-T (pre-registered): calibrated trust at small experience. Can the Core use correct knowledge AND refuse wrong
knowledge at n = 1 (R012 F12-10: rand/fresh 2.10 INFERIOR)? Universes 984501-984512. Parent life: 16 episodes of depth-1
physics tasks (worlds12 task_set 'parent') -> library (RKL-3: + consolidation). Child life: depth-2 tasks ('child'),
n in {1, 2, 4} episodes, 16 test episodes. Arms (one job per root x arm, all n inside):
  kal_know / kal_fresh / kal_rand / kal_corrupt / kal_irr (parent of another universe) / kal_know_noincl / kal_rand_noincl
  rkl2_know / rkl2_fresh / rkl2_rand (R012 learner and R012 twins)
Utilisation: share of child targets whose admitted structures use parent knowledge (concepts / operators born in the parent)."""
import time
import numpy as np
import budget13 as B
from common13 import geo
from worlds13 import Universe13, Life, task_set, formation
from rkl2.core2 import RKL2, Config2, Library, Ev
from rkl3.core3 import RKL3, Config3, Library3, consolidate
from chain13 import twin3
import exp_k_shim as KSHIM

ROOTS = list(range(984501, 984513)); Y = (3, 4, 5, 6); M = 3; NS = (1, 2, 4)
ARMS = ("kal_know", "kal_fresh", "kal_rand", "kal_corrupt", "kal_irr", "kal_know_noincl", "kal_rand_noincl", "rkl2_know", "rkl2_fresh", "rkl2_rand")


def parent(root, kal, phys_root=None):
    uni = Universe13(root, phys_root=phys_root)
    P = Life(uni, task_set("parent", np.random.default_rng([root, 3])), root * 10 + 1); O, A, Z = P.collect(16, 0)
    t0 = time.process_time()
    if kal:
        core = RKL3(7, M, Config3(targets=list(Y), check=B.check)); core.form(Ev(O, A, M, core.lib), born=0)
        lib = core.lib.carried(1.0); rep = consolidate(lib, 0, core.proposed, core.cfg); ev = [e["event"] for e in rep["events"]]
        lib = lib.carried(0.5)
    else:
        core = RKL2(7, M, Config2(targets=list(Y), check=B.check)); core.form(Ev(O, A, M, core.lib), born=0); lib = core.lib.carried(); ev = []
    return lib, dict(cpu_s=time.process_time() - t0, n_mods=len(lib.mods), consolidate=ev,
                     concepts=None if not kal else {c: dict(type=C["type"], mu=[list(map(float, r["mu"])) if r["mu"] is not None else None for r in C["revs"].values()])
                                                    for c, C in lib.K.c.items()})


def run(job):
    root, arm = job["root"], job["arm"]; kal = arm.startswith("kal"); out = dict(id=job["id"], root=root, arm=arm, children={})
    B.STATE["phase"] = "parent"
    if arm.endswith("fresh"):
        plib, pinfo = (Library3() if kal else Library()), dict(cpu_s=0.0)
    else:
        plib, pinfo = parent(root, kal, phys_root=root * 100 + 50 if arm == "kal_irr" else None)
        if "rand" in arm:
            plib = twin3(plib, np.random.default_rng([root, 5]), "rand") if kal else KSHIM.twin_library(plib, np.random.default_rng([root, 5]), "rand")
        elif "corrupt" in arm:
            plib = twin3(plib, np.random.default_rng([root, 5]), "corrupt")
    out["parent"] = pinfo
    uni = Universe13(root); C = Life(uni, task_set("child", np.random.default_rng([root, 4])), root * 10 + 2)
    Ot, At, Zt = C.collect(16, 1)
    for n in NS:
        B.STATE["phase"] = f"n{n}"; O, A, Z = C.collect(n, 0)
        import copy
        lib = copy.deepcopy(plib); t0 = time.process_time()
        if kal:
            cfg = Config3(targets=list(Y), check=B.check, incl_prior=not arm.endswith("noincl")); core = RKL3(7, M, cfg, lib)
        else:
            core = RKL2(7, M, Config2(targets=list(Y), check=B.check), lib)
        core.form(Ev(O, A, M, core.lib), born=1); cpu = time.process_time() - t0
        nm = core.predict_nmse(O, A, Ot, At, Y); fm = formation(core, Ot, At, Zt)
        use = {}
        for j, fs in core.S.items():
            u = False
            for e in fs:
                Mm = core.lib.mods.get(e[1], {})
                if kal:
                    u |= any(c in core.K.c and core.K.c[c]["born"] == 0 for c in (Mm.get("concept_parents") or []))
                u |= Mm.get("born") in (0, "parent") or any(core.lib.mods.get(p, {}).get("born") in (0, "parent") for p in Mm.get("parents", []) or [])
            use[str(j)] = bool(u)
        out["children"][str(n)] = dict(nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), formation=fm, cpu_s=cpu, n_cand=core.n_cand,
                                       uses_parent=use, hows=[core.lib.mods[e[1]].get("how") for fs in core.S.values() for e in fs])
    out["provenance"] = dict(world="EVALUATOR (worlds13/worlds12)", knowledge="CORE_GENERATED", controls="RANDOM / CORRUPTED twins (experimenter)")
    return out


def jobs():
    return [dict(id=f"t_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
