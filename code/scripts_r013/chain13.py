"""R013 experiment helpers (runner side, NOT Core): multi-life chains for every arm, content controls (twins, corruption,
injection) as EXTERNAL interventions, EVALUATOR_ONLY audits.

Arms (Core / library policy):
  kal          RKL-3, library carried + life-end consolidation (factorisation, chunks, revisions, trust)
  kal_flat     kal with a flat schema (same words, no learned mass)                       (schema content)
  kal_norev    kal without revision memory: no refutation-based revision hypotheses; a replaced revision is deleted
  kal_noincl   kal without the inclusion prior on knowledge directions                    (calibrated refusal)
  kal_rand     kal whose carried library is replaced at every life start by a reach-matched random twin (concept values
               and monolithic operators randomised, structure / counts / metadata kept)   (content control)
  fresh        RKL-3 with an empty library in every life (same Core, same span)
  fresh_n4     fresh with twice the episodes per life                                     (experience yardstick)
  rkl2         R012 learner (RKL-2) carried + learned gate rule, as R012 exp L 'carry'
  *_inj        corrupted knowledge (conf 0, CORRUPTED_CONTROL) injected at the start of life INJ_LIFE"""
import time, copy
import numpy as np
import budget13 as B
from common13 import geo
from worlds13 import Universe13, Life, formation, concept_audit, canon
from rkl2.core2 import RKL2, Config2, Library, Ev
from rkl3.core3 import RKL3, Config3, Library3, consolidate
from rkl3.algebra import word_ba
import exp_k_shim as KSHIM

Y = (3, 4, 5, 6); M = 3


def kal_cfg(arm, meta):
    kw = dict(targets=list(Y), check=B.check, meta=meta)
    if arm.startswith("kal_flat"):
        kw["schema_learned"] = False
    if arm.startswith("kal_norev"):
        kw["revise"] = False
    if arm.startswith("kal_noincl"):
        kw["incl_prior"] = False
    if arm.startswith("kal_strict"):
        kw["strict_confirm"] = True
    return Config3(**kw)


def twin3(lib, rng, mode):
    """RANDOM_CONTROL / CORRUPTED_CONTROL copy of an RKL-3 library (experimenter intervention). Concept values are replaced
    (same type, reach-matched), monolithic operators follow R012 twin_library, words are recomputed from the new concepts."""
    L2 = KSHIM.twin_library(lib, rng, mode)
    K = L2.K; reach = max([int(r["mu"][0]) for C in K.c.values() if C["type"] == "delay" for r in C["revs"].values()] + [2])
    for C in K.c.values():
        C["provenance"] = "RANDOM_CONTROL" if mode == "rand" else "CORRUPTED_CONTROL"
        if C["type"] == "chunk":
            continue
        for r in C["revs"].values():
            r["mu"] = perturb(C["type"], r["mu"], rng, mode, reach)
    for k in L2.words():
        L2.refresh(k)
    return L2


def perturb(t, mu, rng, mode, reach):
    mu = np.array(mu, float)
    if t == "delay":
        d = int(mu[0])
        if mode == "rand":
            opts = [x for x in range(1, reach + 1) if x != d] or [d + 1]; return np.array([float(rng.choice(opts))])
        return np.array([float(max(1, d + int(rng.choice([-2, 2]))))])
    if t in ("pole", "zero"):
        p = mu[0]; s = 1.0 if p >= 0 else -1.0
        if mode == "rand":
            q = s * rng.uniform(0.5, 0.95)
            while abs(q - p) < 0.1:
                q = s * rng.uniform(0.5, 0.95)
            return np.array([q])
        return np.array([float(np.clip(p + rng.choice([-0.08, 0.08]), -0.97, 0.97))])
    r_, th = mu[0], mu[1]
    if mode == "rand":
        th2 = rng.uniform(0.2, 1.2)
        while abs(th2 - th) < 0.15:
            th2 = rng.uniform(0.2, 1.2)
    else:
        th2 = th * (1 + rng.choice([-0.25, 0.25]))
    return np.array([r_, float(np.clip(th2, 0.05, np.pi - 0.05))])


def inject_kal(lib, rng, n_inj=3):
    """add corrupted concepts (never confirmed: conf 0) and one word using each; returns the injected cids."""
    K = lib.K; out = []
    reach = max([int(r["mu"][0]) for C in K.c.values() if C["type"] == "delay" for r in C["revs"].values()] + [2])
    srcs = [cid for cid, C in K.c.items() if C["type"] in ("delay", "pole", "pair", "zero") and C["active"] is not None]
    srcs = sorted(srcs, key=lambda c: -K.c[c]["use"])[:n_inj]
    for cid in srcs:
        C = K.c[cid]; mu = perturb(C["type"], C["revs"][C["active"]]["mu"], rng, "corrupt", reach)
        nc, rid = K.new(C["type"], mu, C["revs"][C["active"]]["sd"], "inj", how="injected", provenance="CORRUPTED_CONTROL")
        K.c[nc]["revs"][rid]["conf"] = 0.0; K.c[nc]["revs"][rid]["conf_life"] = {}; K.c[nc]["use"] = C["use"]
        ws = [k for k in lib.words() if any(c == cid for c, _, _ in lib.mods[k]["word"])]
        if ws:
            wd = [((nc, rid, m) if c == cid else (c, r, m)) for c, r, m in lib.mods[ws[0]]["word"]]
            fs = []
            for c, r, m in wd:
                fs += K.factor(c, r) * m
            b, a = word_ba(fs)
            mid = lib._new(dict(kind="lti", b=b, a=a, level="structured", exact=False, status="admitted", how="injected", word=wd,
                                provenance="CORRUPTED_CONTROL", gen=0, born="inj"))
            lib.mods[mid]["usage"] = lib.mods[ws[0]]["usage"]
        out.append(nc)
    return out


def inject_rkl2(lib, rng, n_inj=3):
    L2 = KSHIM.twin_library(lib, rng, "corrupt"); ids = [k for k, Mm in L2.mods.items() if Mm["kind"] == "lti" and Mm["level"] != "approx"]
    out = []
    for k in list(rng.permutation(ids))[:n_inj]:
        rec = copy.deepcopy(L2.mods[k]); rec.pop("mid", None); rec["provenance"] = "CORRUPTED_CONTROL"; rec["how"] = "injected"
        out.append(lib._new(rec))
    return out


def run_chain(job, lives, task_fn, uni_fn, n_ep=2, inj_life=None, audit_every=True):
    root, arm = job["root"], job["arm"]
    base = arm.replace("_inj", "")
    out = dict(id=job["id"], root=root, arm=arm, lives=[])
    is_kal = base.startswith("kal") or base.startswith("fresh")
    lib = Library3() if is_kal else Library()
    meta = dict(gate_counts={}) if base in ("kal", "kal_flat", "kal_norev", "kal_noincl", "kal_rand", "kal_strict", "rkl2") else None
    seen = set(); n_ep = 4 if base == "fresh_n4" else n_ep; injected = []
    for g in range(lives):
        B.STATE["phase"] = f"life{g}"
        tasks = task_fn(root, g); uni = uni_fn(root, g)
        L = Life(uni, tasks, root * 100 + g)
        O, A, Z = L.collect(n_ep, 0); Ot, At, Zt = L.collect(16, 1)
        if base.startswith("fresh"):
            start = Library3()
        elif base == "kal_rand":
            start = twin3(lib, np.random.default_rng([root, 21, g]), "rand") if g else Library3()
        else:
            start = lib.carried(0.5) if g else (Library3() if is_kal else Library())
        if inj_life is not None and g == inj_life and arm.endswith("_inj"):
            injected = inject_kal(start, np.random.default_rng([root, 22, g])) if is_kal else inject_rkl2(start, np.random.default_rng([root, 22, g]))
        n_start = len(start.mods)
        t0 = time.process_time()
        if is_kal:
            core = RKL3(7, M, kal_cfg(base, meta), start)
        else:
            core = RKL2(7, M, Config2(targets=list(Y), check=B.check, meta=meta), start)
        core.form(Ev(O, A, M, core.lib), born=g); cpu_form = time.process_time() - t0
        nm = core.predict_nmse(O, A, Ot, At, Y); fm = formation(core, Ot, At, Zt)
        rec = dict(life=g, universe=dict(delta=uni.delta, rho=uni.rho, theta=uni.theta, p=uni.p), tasks=[repr(t) for t in tasks],
                   canon=[repr(canon(t)) for t in tasks], novel=[repr(canon(t)) not in seen for t in tasks],
                   nmse={str(j): nm[j] for j in Y}, nmse_y_geo=geo(nm.values()), formation=fm, cpu_form_s=cpu_form,
                   n_cand=core.n_cand, n_fit=core.n_fit, lib_start=n_start, n_ep=n_ep,
                   hows=[core.lib.mods[e[1]].get("how") for fs in core.S.values() for e in fs])
        seen.update(repr(canon(t)) for t in tasks)
        if is_kal:
            used_prev = set()
            for fs in core.S.values():
                for e in fs:
                    Mm = core.lib.mods.get(e[1], {})
                    for c in Mm.get("concept_parents", []) or []:
                        if c in core.K.c and core.K.c[c]["born"] != g:
                            used_prev.add(c)
            rec.update(n_abduce=core.n_abduce, used_prev_concepts=len(used_prev),
                       injected_used=sorted(c for c in used_prev if c in injected))
            nxt = core.lib.carried(1.0); t1 = time.process_time()
            if not base.startswith("fresh"):
                rep = consolidate(nxt, g, core.proposed, core.cfg)
                rec["consolidate"] = dict(events=rep["events"], code_before=rep["code_before"], code_after=rep["code_after"],
                                          n_concepts=rep["n_concepts"], n_words=rep["n_words"], n_mono=rep["n_mono"])
            rec["cpu_consol_s"] = time.process_time() - t1
            if audit_every:
                rec["audit"] = concept_audit(nxt.K if not base.startswith("fresh") else core.lib.K, uni)
                rec["injected_status"] = {c: [r["status"] for r in nxt.K.c[c]["revs"].values()] for c in injected if c in nxt.K.c}
            lib = nxt
        else:
            rec["cpu_consol_s"] = 0.0; lib = core.lib
            rec["injected_used"] = sorted({e[1] for fs in core.S.values() for e in fs if e[1] in injected})
        rec["cpu_s"] = rec["cpu_form_s"] + rec["cpu_consol_s"]
        out["lives"].append(rec)
        if meta is not None:
            for k, v in core.gate_use.items():
                meta["gate_counts"][k] = meta["gate_counts"].get(k, 0.0) + v
    out["provenance"] = dict(world="EVALUATOR (worlds13)", audit="EVALUATOR_ONLY", knowledge="CORE_GENERATED",
                             controls="RANDOM_CONTROL / CORRUPTED_CONTROL interventions (experimenter)")
    return out
