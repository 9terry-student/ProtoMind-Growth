"""R12-K: does the CONTENT of prior knowledge change the cost of learning at a fixed representable range?

Universes 981101-981112 (PhysWorld12). Per universe: a PARENT life (16 episodes, depth-1 physics tasks) forms the library
(CORE_GENERATED); a CHILD life (new drivers, roles, gains; depth-2 compositions incl. knowledge -> gate -> state) learns
from n in {1, 2, 4, 8, 32} episodes; 16 test episodes. Every child arm has the same span (FIR 48 on every source,
latch with any delayed-action gate); arms differ only in what the learner starts with.
Arms
  know          RKL-2 with the parent library (carried: stored knowledge only, usage x 0.5)
  fresh         RKL-2 with an empty library                                                  (no content)
  direct        wide fixed model: evidence-regularised FIR 48 on all sources jointly (EXTERNAL)  (no structure learning)
  rand          parent library replaced by reach-matched random twins (same class, taps within the library reach) (content control)
  corrupt       parent library with perturbed content (delay +-2, pole angle x(1 +- 0.25), leak +-0.08, latch -> (0.9, 0))
  abl_D/R/K/latch  parent library minus the operator implementing that mechanism (matched by EVALUATOR_ONLY impulse corr)
  noprior / nogate / nosnap   know without the KSE prior (proposals kept) / without knowledge gates / without child quantisation
  approx        library of a parent formed WITHOUT quantisation (continuous FIR operators)       (exactness, C)
  irr_*         child tasks with ANOTHER universe's physics (know vs fresh)                        (irrelevant knowledge)
  part_*        child tasks with delta + 2 (know vs fresh)                                         (partially shared)
Metrics: test NMSE per target (y3..y6) and geo-mean, functional formation (EVALUATOR_ONLY), admitted forms and lineage,
CPU, candidates / fits (search and estimation cost). Parent library hash recorded per job (determinism)."""
import time, hashlib, json
import numpy as np
import budget12 as B
from common12 import code_hash, geo, direct_wide
from worlds12 import Universe, Life, task_set, formation, mechanism_modules
from rkl2.core2 import RKL2, Config2, Library, Ev

ROOTS = list(range(981101, 981113)); Y = (3, 4, 5, 6); M = 3
CODE_FILES = ["rkl2/core2.py", "rkl2/kse.py", "scripts_r012/exp_k.py", "scripts_r012/worlds12.py", "scripts_r012/common12.py"]
GROUPS = {"a1": (("know", "fresh", "direct"), (1, 2, 4)), "a2": (("know", "fresh", "direct"), (8, 32)),
          "a3": (("rand", "corrupt"), (1, 2, 4)), "b1": (("abl_D", "abl_R", "abl_K", "abl_latch"), (1, 2)),
          "b2": (("noprior", "nogate", "nosnap"), (1, 2)), "c1": (("approx",), (1, 2, 4)),
          "c2": (("irr_know", "irr_fresh"), (1, 2, 4)), "c3": (("part_know", "part_fresh"), (1, 2, 4))}


def parent(root, snap=True):
    uni = Universe(root)
    P = Life(uni, task_set("parent", np.random.default_rng([root, 3])), root * 10 + 1)
    O, A, Z = P.collect(16, 0); Ot, At, Zt = P.collect(16, 1)
    t0 = time.process_time(); core = RKL2(7, M, Config2(targets=list(Y), snap=snap, check=B.check)); core.form(Ev(O, A, M, core.lib), born="parent")
    nm = core.predict_nmse(O, A, Ot, At, Y); fm = formation(core, Ot, At, Zt)
    lib = core.lib.carried()
    h = hashlib.sha256(json.dumps({k: {kk: str(v) for kk, v in sorted(M_.items()) if kk not in ("W", "sd")} for k, M_ in sorted(lib.mods.items())}).encode()).hexdigest()[:16]
    return uni, lib, dict(nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), formation=fm, cpu_s=time.process_time() - t0,
                          structures={str(j): [repr(e) for e in fs] for j, fs in core.S.items()}, lib_hash=h, n_mods=len(lib.mods),
                          mech=mechanism_modules(lib, uni) if snap else None)


def twin_library(lib, rng, mode):
    """RANDOM_CONTROL (reach-matched twins) or CORRUPTED_CONTROL copies of a library (experimenter intervention)."""
    L2 = lib.carried(1.0)
    dl = [max(Mm["b"]) for Mm in L2.mods.values() if Mm["kind"] == "lti" and Mm["b"] and Mm["level"] != "approx"]
    reach = max(dl + [2])
    for k, Mm in L2.mods.items():
        Mm["provenance"] = "RANDOM_CONTROL" if mode == "rand" else "CORRUPTED_CONTROL"
        if Mm["kind"] == "sel":
            po, pn, w = Mm["sel"]
            if mode == "rand":
                from rkl1.expr1 import SEL_COLS
                opts = [c for c in SEL_COLS if c[2] == w and (abs(c[0] - po) + abs(c[1] - pn)) > 1e-6]; c = opts[int(rng.integers(len(opts)))]
                Mm["sel"] = (float(c[0]), float(c[1]), int(w))
            else:
                Mm["sel"] = (0.9 if po > 0.5 else 0.1, pn, w)
            continue
        if Mm["kind"] == "lats":                       # selective latent: random mixture over the same SEL columns
            Mm["W"] = rng.permutation(Mm["W"]) if mode == "rand" else Mm["W"] * (1 + 0.25 * rng.choice([-1, 1], size=len(Mm["W"])))
            continue
        if Mm["level"] == "approx":
            taps = np.array([Mm["b"].get(i, 0.0) for i in range(lib.L)])
            sh = int(rng.integers(3, max(reach, 4) + 1)) if mode == "rand" else int(rng.choice([-2, 2]))
            taps = np.roll(taps, sh); Mm["b"] = {i: float(v) for i, v in enumerate(taps) if v != 0}
            continue
        if len(Mm["b"]) == 1 and not Mm["a"]:
            d = min(Mm["b"]); c = Mm["b"][d]
            if mode == "rand":
                d2 = int(rng.choice([x for x in range(1, reach + 1) if x != d]))
            else:
                d2 = max(1, d + int(rng.choice([-2, 2])))
            Mm["b"] = {d2: c}; continue
        a = list(Mm["a"])
        if len(a) == 1:
            p = a[0]
            a = [float(rng.uniform(0.5, 0.95))] if mode == "rand" else [float(np.clip(p + rng.choice([-0.08, 0.08]), 0.05, 0.97))]
            while mode == "rand" and abs(a[0] - p) < 0.1:
                a = [float(rng.uniform(0.5, 0.95))]
        elif len(a) == 2:
            r = np.sqrt(max(-a[1], 1e-6)); th = np.arccos(np.clip(a[0] / (2 * r), -1, 1))
            th2 = float(rng.uniform(0.2, 1.2)) if mode == "rand" else th * (1 + rng.choice([-0.25, 0.25]))
            while mode == "rand" and abs(th2 - th) < 0.15:
                th2 = float(rng.uniform(0.2, 1.2))
            a = [2 * r * np.cos(th2), -r * r]
        if mode == "rand":
            Mm["b"] = {int(rng.integers(0, max(reach - len(Mm["b"]), 1))) + i: v for i, v in enumerate(Mm["b"].values())}
        Mm["a"] = tuple(float(x) for x in a)
    return L2


def child_data(root, kind):
    if kind == "child":
        uni = Universe(root); seed = root * 10 + 2; rs = [root, 4]
    elif kind == "part":
        uni = Universe(root, delta_shift=2); seed = root * 10 + 3; rs = [root, 5]
    else:
        uni = Universe(root + 50); seed = root * 10 + 4; rs = [root, 6]
    C = Life(uni, task_set("child", np.random.default_rng(rs)), seed)
    O, A, Z = C.collect(32, 0); Ot, At, Zt = C.collect(16, 1)
    return dict(O=O, A=A, Ot=Ot, At=At, Zt=Zt, physics=dict(delta=uni.delta, rho=uni.rho, theta=uni.theta, p=uni.p), tasks=[repr(t) for t in C.tasks])


def child_life(dat, n, lib, **cfg):
    O, A = dat["O"][:n], dat["A"][:n]
    t0 = time.process_time(); core = RKL2(7, M, Config2(targets=list(Y), check=B.check, **cfg), lib if lib is not None else Library())
    core.form(Ev(O, A, M, core.lib), born="child")
    cpu = time.process_time() - t0
    nm = core.predict_nmse(O, A, dat["Ot"], dat["At"], Y); fm = formation(core, dat["Ot"], dat["At"], dat["Zt"])
    forms = {}
    for j, fs in core.S.items():
        forms[str(j)] = [dict(expr=repr(e), how=core.lib.mods[e[1]].get("how"), status=core.lib.mods[e[1]].get("status"),
                              level=core.lib.mods[e[1]].get("level"), parents=core.lib.mods[e[1]].get("parents"), gen=core.lib.mods[e[1]].get("gen"))
                         for e in fs]
    return dict(nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), formation=fm, cpu_s=cpu, n_cand=core.n_cand, n_fit=core.n_fit, forms=forms)


def run(job):
    root, grp = job["root"], job["group"]; arms, ns = GROUPS[grp]
    out = dict(id=job["id"], root=root, group=grp, lives={}, code_sha=code_hash(CODE_FILES))
    B.STATE["phase"] = "parent"
    uni, plib, pinfo = parent(root, snap=(grp != "c1")); out["parent"] = pinfo
    kind = {"c2": "irr", "c3": "part"}.get(grp, "child")
    dat = child_data(root, kind); out.update(physics=dat["physics"], tasks=dat["tasks"])
    mech = pinfo["mech"] or {}
    for arm in arms:
        for n in ns:
            B.STATE["phase"] = f"{arm}_n{n}"
            if arm in ("know", "irr_know", "part_know", "approx"):
                r = child_life(dat, n, plib.carried(1.0))
            elif arm in ("fresh", "irr_fresh", "part_fresh"):
                r = child_life(dat, n, None)
            elif arm == "direct":
                t0 = time.process_time(); nm, info = direct_wide(dat["O"][:n], dat["A"][:n], dat["Ot"], dat["At"], M, Y)
                r = dict(nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), cpu_s=time.process_time() - t0, info=info)
            elif arm in ("rand", "corrupt"):
                r = child_life(dat, n, twin_library(plib, np.random.default_rng([root, 7, n]), arm))
            elif arm.startswith("abl_"):
                mid = mech.get(arm[4:])
                if mid is None:
                    out["lives"][f"{arm}_n{n}"] = dict(skipped="mechanism operator not formed by the parent"); continue
                L2 = plib.carried(1.0); del L2.mods[mid]
                r = child_life(dat, n, L2); r["ablated"] = mid
            elif arm == "noprior":
                r = child_life(dat, n, plib.carried(1.0), knowledge_prior=False)
            elif arm == "nogate":
                r = child_life(dat, n, plib.carried(1.0), knowledge_gates=False)
            elif arm == "nosnap":
                r = child_life(dat, n, plib.carried(1.0), snap=False)
            out["lives"][f"{arm}_n{n}"] = r
    out["provenance"] = dict(world="EVALUATOR (worlds12)", formation="EVALUATOR_ONLY functional corr >= 0.95", ablation_match="EVALUATOR_ONLY impulse corr",
                             knowledge="CORE_GENERATED (parent library)", controls="RANDOM_CONTROL / CORRUPTED_CONTROL libraries are experimenter interventions",
                             direct="EXTERNAL wide fixed model")
    return out


def jobs():
    out = []
    for root in ROOTS:                                   # root-major: an early stop leaves complete designs
        for g in GROUPS:
            out.append(dict(id=f"k_{g}_{root}", root=root, group=g))
    return out
