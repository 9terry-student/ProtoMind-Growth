"""R12-LRF (extension, D12-07): multi-life chains of L with LIBRARY REFACTORING after every life (rkl2.refactor: shared
delay / pole / pole-pair factors of stored operators become new primitive operators), optionally with minimal-realisation
candidates (D12-05) so that approximate kernels become factorable rational operators. Same roots, lives, tasks and data as
exp L; compared pairwise with L carry / fresh. Records the new primitives and the EVALUATOR_ONLY library audit (ldiag)."""
import time
import numpy as np
import budget12 as B
from common12 import code_hash, geo
from worlds12 import Universe, Life, formation
from rkl2.core2 import RKL2, Config2, Library, Ev
from rkl2.refactor import refactor
from exp_l import life_tasks, ROOTS, Y, M, LIVES, N_EP
from exp_ldiag import truth_bank, audit

ARMS = ("carry_rf", "carry_real_rf")
CODE_FILES = ["rkl2/core2.py", "rkl2/kse.py", "rkl2/refactor.py", "rkl2/realize.py", "scripts_r012/exp_lrf.py", "scripts_r012/exp_l.py", "scripts_r012/worlds12.py"]


def run(job):
    root, arm = job["root"], job["arm"]; out = dict(id=job["id"], root=root, arm=arm, lives=[], code_sha=code_hash(CODE_FILES))
    lib = Library(); meta = dict(gate_counts={}); bank = truth_bank(Universe(root))
    for g in range(LIVES):
        B.STATE["phase"] = f"life{g}"
        uni = Universe(root); L = Life(uni, life_tasks(root, g), root * 100 + g)
        O, A, Z = L.collect(N_EP, 0); Ot, At, Zt = L.collect(16, 1)
        start = lib.carried(0.5) if g else Library(); n_start = len(start.mods)
        t0 = time.process_time()
        core = RKL2(7, M, Config2(targets=list(Y), check=B.check, meta=meta, realize=(arm == "carry_real_rf")), start)
        core.form(Ev(O, A, M, core.lib), born=g)
        new = refactor(core.lib, born=g); cpu = time.process_time() - t0
        nm = core.predict_nmse(O, A, Ot, At, Y); fm = formation(core, Ot, At, Zt)
        out["lives"].append(dict(life=g, nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), formation=fm, cpu_s=cpu, n_cand=core.n_cand,
                                 lib_start=n_start, new_primitives=[dict(mid=k, b={str(t): v for t, v in core.lib.mods[k]["b"].items()},
                                                                         a=list(core.lib.mods[k]["a"]), parents=core.lib.mods[k]["parents"]) for k in new],
                                 hows=[core.lib.mods[e[1]].get("how") for fs in core.S.values() for e in fs],
                                 used_factor_ops=sum(1 for fs in core.S.values() for e in fs
                                                     if any(core.lib.mods.get(p, {}).get("how") == "factor" for p in core.lib.mods[e[1]].get("parents", []) or [])
                                                     or core.lib.mods[e[1]].get("how") == "factor"),
                                 audit=audit(core.lib, bank)))
        lib = core.lib
        for k, v in core.gate_use.items():
            meta["gate_counts"][k] = meta["gate_counts"].get(k, 0.0) + v
    out["provenance"] = dict(audit="EVALUATOR_ONLY", knowledge="CORE_GENERATED (primitives formed by refactoring)", world="EVALUATOR (worlds12)")
    return out


def jobs():
    return [dict(id=f"lrf_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
