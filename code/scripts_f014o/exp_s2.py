"""S2 open-world learner formation (pre-registered in HYPOTHESES_PREREGISTERED_F014O_S2.json).
Chains = OW worlds (roots 988101-988124), 8 eras x (probe on a library COPY, then training 2 episodes).
Arms
  lcn_full       LCN-0 + type templates + unit templates (phi level) + context-shift hierarchy (cell x context)
  lcn_noshift    same without the context-shift hierarchy (single hierarchy over contexts)
  lcn_notemplate same without type / unit templates (cells and units only, no phi-level parameter priors)
  lcn_fresh      probes learned from an empty library (difficulty yardstick; paired by root and era)"""
import time, copy
import numpy as np
import budgetf as B
from chainf import geo, _clean
from worlds_ow import OWUniverse, train_tasks, probe_tasks, ow_life, ow_audit
from lcn0.learner import LCN0, Config
from lcn0.cells import Library

ROOTS = list(range(988101, 988125)); ERAS = 8; Y = (3, 4, 5, 6)
ARMS = ("lcn_full", "lcn_noshift", "lcn_notemplate", "lcn_fresh")


def cfg_for(arm):
    if arm == "lcn_full":
        return Config(targets=Y, check=B.check, ctxshift=True, unit_templates=True, max_feat=1)
    if arm == "lcn_noshift":
        return Config(targets=Y, check=B.check, ctxshift=False, unit_templates=True, max_feat=1)
    if arm == "lcn_notemplate":
        return Config(targets=Y, check=B.check, ctxshift=True, unit_templates=False, ablate=("notemplate",), max_feat=1)
    return Config(targets=Y, check=B.check, max_feat=1)


def oracle(O, A, Z, Ot, At, Zt):
    from lcn0.fitting import LifeData
    ld, lt = LifeData(O, A), LifeData(Ot, At); out = {}
    for i, j in enumerate(Y):
        D = np.c_[ld.base(j), Z[:, :, i].reshape(-1)]; Dt = np.c_[lt.base(j), Zt[:, :, i].reshape(-1)]
        b = np.linalg.lstsq(D, ld.y(j), rcond=None)[0]; yt = lt.y(j); out[j] = float(((Dt @ b - yt) ** 2).mean() / yt.var())
    return out


def run(job):
    root, arm = job["root"], job["arm"]; uni = OWUniverse(root); lib = Library(); out = dict(id=job["id"], root=root, arm=arm, eras=[])
    out["world"] = dict(rho=uni.rho, p=uni.p, u=uni.u, rz=uni.rz, mechs=uni.mechs)
    for e in range(ERAS):
        B.STATE["phase"] = f"era{e}"; uni.set_era(e)
        # ---- probe (evaluation only): library copy, 1 episode, new mechanisms
        pt, kinds = probe_tasks(uni, e, np.random.default_rng([root, 43, e]))
        PL = ow_life(uni, pt, root * 1000 + e * 10 + 7); Op, Ap, Zp = PL.collect(1, 0); Opt, Apt, Zpt = PL.collect(16, 1)
        pcore = LCN0(cfg_for(arm), copy.deepcopy(lib) if arm != "lcn_fresh" else Library()); t0 = time.process_time()
        prec = pcore.learn(Op, Ap, e); pcpu = time.process_time() - t0
        pnm = pcore.predict_nmse(Op, Ap, Opt, Apt); porc = oracle(Op, Ap, Zp, Opt, Apt, Zpt)
        used = sorted({c for fs in pcore.S.values() for f in fs for c, _ in f["word"]})
        rec = dict(era=e, regime=uni.regime(), probe=dict(tasks=[repr(t) for t in pt], kinds=kinds, nmse={str(j): pnm[j] for j in Y}, oracle={str(j): porc[j] for j in Y},
                                                         cpu_s=pcpu, how={str(j): v.get("kind") for j, v in prec["targets"].items()}, shift=prec.get("shift"),
                                                         audit=ow_audit(pcore, uni, used), structures=pcore.structures()))
        # ---- training (the chain's experience of this era)
        if arm != "lcn_fresh":
            tt = train_tasks(uni, e, np.random.default_rng([root, 42, e]))
            TL = ow_life(uni, tt, root * 1000 + e * 10 + 1); O, A, Z = TL.collect(2, 0); Ot, At, Zt = TL.collect(8, 1)
            core = LCN0(cfg_for(arm), lib); t0 = time.process_time(); trec = core.learn(O, A, e); tcpu = time.process_time() - t0
            tnm = core.predict_nmse(O, A, Ot, At); torc = oracle(O, A, Z, Ot, At, Zt)
            used = sorted({c for fs in core.S.values() for f in fs for c, _ in f["word"]})
            rec["train"] = dict(tasks=[repr(t) for t in tt], nmse={str(j): tnm[j] for j in Y}, oracle={str(j): torc[j] for j in Y}, cpu_s=tcpu,
                                how={str(j): v.get("kind") for j, v in trec["targets"].items()}, shift=trec.get("shift"), events=_clean(trec["events"]),
                                audit=ow_audit(core, uni, used), n_live=sum(c["status"] == "live" for c in core.lib.cells.values()),
                                templates=_clean(core.lib.templates), utemplates=_clean(core.lib.utemplates), n_units=len(core.lib.units))
            lib = core.lib
        out["eras"].append(_clean(rec))
    out["provenance"] = dict(world="EVALUATOR (worlds_ow)", knowledge="CORE_GENERATED (independent prototype)")
    return out


def jobs():
    return [dict(id=f"s2_{arm}_{root}", root=root, arm=arm, cap_s=500 if arm != "lcn_fresh" else 200) for arm in ARMS for root in ROOTS]
