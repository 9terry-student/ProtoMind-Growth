"""R12-L: multi-life accumulation. Does carried knowledge lower the experience and computation each new life needs, and
does the learning RULE itself change with experience?

Chains 981301-981310 (one universe each, PhysWorld12). 5 lives; each life draws new drivers / roles / gains and 4 tasks
from the grammar random_tree (depth 1-3 LTI compositions of the physics, or latches with (delayed) press gates; depth
uniform per target, no curriculum). n = 2 training episodes per life, 16 test episodes.
Arms (one job per chain x arm)
  carry        library carried (stored knowledge, usage x 0.5) + learned learning rule (gate-group Dirichlet counts ->
               proposal costs and the lazy primitive-gate search policy)
  carry_nometa library carried, fixed proposal mixture, full search                    (knowledge without the learned rule)
  fresh        every life starts empty                                                   (no accumulation)
  rand         the carried library is replaced by reach-matched random twins at every life start (content control)
  nosnap       carry without quantisation (continuous knowledge accumulates)            (exactness across generations)
  switch_carry / switch_fresh  lives 1-2 in the chain's universe, lives 3-5 in another universe (root + 50)
Metrics per life: NMSE_y (geo over 4 targets), functional formation, CPU, candidates / fits, library size, generation depth
and reuse of admitted operators, stage-2 searches, learned gate-group weights."""
import time
import numpy as np
import budget12 as B
from common12 import code_hash, geo
from worlds12 import Universe, Life, random_tree, formation
from rkl2.core2 import RKL2, Config2, Library, Ev
from exp_k import twin_library

ROOTS = list(range(981301, 981311)); Y = (3, 4, 5, 6); M = 3; LIVES = 5; N_EP = 2
ARMS = ("carry", "carry_nometa", "fresh", "rand", "nosnap", "switch_carry", "switch_fresh")
CODE_FILES = ["rkl2/core2.py", "rkl2/kse.py", "scripts_r012/exp_l.py", "scripts_r012/exp_k.py", "scripts_r012/worlds12.py"]


def life_tasks(root, g):
    r = np.random.default_rng([root, 20, g])
    return [random_tree(r, int(r.integers(1, 4))) for _ in range(4)]


def run(job):
    root, arm = job["root"], job["arm"]
    out = dict(id=job["id"], root=root, arm=arm, lives=[], code_sha=code_hash(CODE_FILES))
    lib = Library(); meta = dict(gate_counts={}) if arm in ("carry", "switch_carry", "rand", "nosnap") else None
    for g in range(LIVES):
        B.STATE["phase"] = f"life{g}"
        uroot = root + 50 if (arm.startswith("switch") and g >= 2) else root
        uni = Universe(uroot); tasks = life_tasks(root, g)
        L = Life(uni, tasks, root * 100 + g)
        O, A, Z = L.collect(N_EP, 0); Ot, At, Zt = L.collect(16, 1)
        if arm in ("fresh", "switch_fresh"):
            start = Library()
        elif arm == "rand":
            start = twin_library(lib, np.random.default_rng([root, 21, g]), "rand") if lib.mods else Library()
        else:
            start = lib.carried(0.5) if g else Library()
        n_start = len(start.mods); cfg = dict(targets=list(Y), check=B.check, meta=meta)
        if arm == "nosnap":
            cfg["snap"] = False
        t0 = time.process_time(); core = RKL2(7, M, Config2(**cfg), start); core.form(Ev(O, A, M, core.lib), born=g)
        cpu = time.process_time() - t0
        nm = core.predict_nmse(O, A, Ot, At, Y); fm = formation(core, Ot, At, Zt)
        stored = [k for k, Mm in core.lib.mods.items() if Mm.get("status") == "admitted" and Mm.get("born") == g]
        reused = sorted({e[1] for fs in core.S.values() for e in fs if core.lib.mods[e[1]].get("born") != g})
        out["lives"].append(dict(life=g, universe=uroot, tasks=[repr(t) for t in tasks], nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()),
                                 formation=fm, cpu_s=cpu, n_cand=core.n_cand, n_fit=core.n_fit, lib_start=n_start,
                                 new_stored=len(stored), reused_ops=len(reused),
                                 max_gen=max([core.lib.gen(k) for k in stored] or [0]),
                                 hows=[core.lib.mods[e[1]].get("how") for fs in core.S.values() for e in fs],
                                 stage2=sum(1 for e in core.events if e.get("stage2")), lazy=sum(1 for e in core.events if e.get("lazy")),
                                 gate_use=dict(core.gate_use), meta=None if meta is None else dict(meta["gate_counts"])))
        if arm not in ("fresh", "switch_fresh"):
            lib = core.lib if arm != "rand" else core.lib            # rand: its own new knowledge is carried, then twinned again next life
        if meta is not None:
            for k, v in core.gate_use.items():
                meta["gate_counts"][k] = meta["gate_counts"].get(k, 0.0) + v
    out["provenance"] = dict(world="EVALUATOR (worlds12)", formation="EVALUATOR_ONLY", knowledge="CORE_GENERATED", rand="RANDOM_CONTROL twins (intervention)")
    return out


def jobs():
    return [dict(id=f"l_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
