"""R11-OM: OMEGA v4.2 packet families (R009 X1 / R010 D data path, read-only OMEGA copy). Roots 978101-978108 x 6 families.
Per packet: front-padded input rows (sensors, previous y, previous-action one-hot); target = last y. 64 ancestry packets
train; risk on 24 new LONGER packets (70-78 rows vs 44-66 in training), pair_risk on 32 alias packets (OMEGA units).
Input-boundary diagnostic first (R011 directive sec. 5): R008 TT uses the validity mask; R010 PacketRKL did not.
Arms:
  compact   OMEGA Compact (closed form)                       tt       R008 TT_temporal_knowledge (uses the mask)
  rkl0      R010 PacketRKL (RKL-0, no mask)                    rkl0m    rkl0 + the public mask as an extra input channel
  rkl0mk1   rkl0m with K = 1 latent source (estimation-precision explanation)
  rkl1      RKL-1 on packets: public boundary (one = mask, start = onset) as sources / gates, SEL blocks, sequential code
  rkl1_nob  RKL-1 without the boundary (no mask anywhere)       rkl1_nosel  RKL-1 without SEL blocks
  rkl1_mix  RKL-1 with the RKL-0 criterion mixture + uniform prior
Readout for Core arms: ridge 0.3 on [bias, last sensors] + admitted structures (as R009 X1 / R010 D)."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "scripts_r010"))
import budget11 as B
from common11 import code_hash
from rkl1.core1 import RKL1, Config1
from rkl1.expr1 import Library, Ev
from cps.core0 import fit_predict

FAMILIES = ("markov", "short", "delay", "integrator", "variable", "impossible")
R1 = {"rkl1": {}, "rkl1_nob": dict(boundary=False), "rkl1_nosel": dict(sel=False), "rkl1_mix": dict(crit="mix", prior="uniform")}


class PacketRKL1(RKL1):
    def _y(self, ev, j):
        return ev.y

    def _base(self, ev, j):
        return list(ev.base_cols)


def run(job):
    t0 = time.process_time()
    from scripts_r008 import exp_e5
    st, wd = exp_e5._omega()
    from kcg import ttrees as TT
    from exp_d import PacketEvaluator, PacketRKL
    from rkl.core import Config
    from rkl.expr import Registry
    root, fam = job["root"], job["family"]
    ancestry, new, shots, paired, _ = wd.state_world(root, fam)
    target = new + paired
    y = np.array([a[2][-1] for a in ancestry]); y2 = np.array([a[2][-1] for a in target])
    out = {"id": job["id"], "root": root, "family": fam, "arms": {}}
    tx = [wd.masked_inputs(x) for x in ancestry]; ex = [wd.masked_inputs(x) for x in target]
    m = st.Compact.fit(tx, y, None); est = m.features(ex) @ m.head
    out["arms"]["compact"] = dict(risk=st.mse(est[:24], y2[:24]), pair_risk=st.mse(est[24:], y2[24:]))
    Rall = np.vstack(tx); mu, sd = Rall.mean(0), Rall.std(0) + 1e-6
    Xs, Ms = TT.pad(tx, mu, sd); X2, M2 = TT.pad(ex, mu, sd)
    base = st.bias(np.array([r[-1, :4] for r in tx])); base2 = st.bias(np.array([r[-1, :4] for r in ex]))
    t1 = time.process_time()
    chosen, log = exp_e5.select("temporal", "knowledge", Xs, Ms, y, base, st, np.random.default_rng([root, 31, 0]))
    if chosen:
        V = TT.last_values(chosen, Xs, Ms); V2 = TT.last_values(chosen, X2, M2); m_, s_ = V.mean(0), V.std(0) + 1e-6
        X, Xt = np.c_[base, (V - m_) / s_], np.c_[base2, (V2 - m_) / s_]
    else:
        X, Xt = base, base2
    p = Xt @ st.ridge(X, y, .3)
    out["arms"]["tt"] = dict(risk=st.mse(p[:24], y2[:24]), pair_risk=st.mse(p[24:], y2[24:]), selected=[x["sig"] for x in log], cpu=time.process_time() - t1)
    T2 = max(Xs.shape[1], X2.shape[1])
    padT = lambda X: np.concatenate([np.zeros((X.shape[0], T2 - X.shape[1]) + X.shape[2:]), X], 1)
    bcols = [base[:, i] for i in range(base.shape[1])]; bcols2 = [base2[:, i] for i in range(base2.shape[1])]
    Xa, Xb, Ma, Mb = padT(Xs), padT(X2), padT(Ms.astype(float)), padT(M2.astype(float))
    for arm in ("rkl0", "rkl0m", "rkl0mk1"):
        t1 = time.process_time(); reg = Registry()
        XA, XB = (Xa, Xb) if arm == "rkl0" else (np.concatenate([Xa, Ma[..., None]], 2), np.concatenate([Xb, Mb[..., None]], 2))
        evtr, evte = PacketEvaluator(XA, reg, bcols), PacketEvaluator(XB, reg, bcols2)
        cfg = Config(target_list=[0], seed=root, check=B.check, K=1 if arm == "rkl0mk1" else 4)
        core = PacketRKL(XA.shape[2], 0, cfg, reg); core.ytr = y
        core.form(evtr, born=0); feats = core.S.get(0, [])
        p = fit_predict(bcols + [evtr.col(e) for e in feats], y, bcols2 + [evte.col(e) for e in feats], lam=0.3)
        out["arms"][arm] = dict(risk=st.mse(p[:24], y2[:24]), pair_risk=st.mse(p[24:], y2[24:]), structures=[repr(e) for e in feats],
                                events=[{k: v for k, v in e.items() if k in ("G_cf", "outcome", "expr", "gate", "threshold")} for e in core.events],
                                created_ops=list(core.export()["created_operators"]), cpu=time.process_time() - t1)
    for arm, kw in R1.items():
        t1 = time.process_time(); lib = Library()
        nob = arm == "rkl1_nob"
        evtr = Ev(Xa, None, 0, lib, mask=None if nob else Ma, readout="last"); evtr.y = y; evtr.base_cols = bcols
        evte = Ev(Xb, None, 0, lib, mask=None if nob else Mb, readout="last"); evte.y = y2; evte.base_cols = bcols2
        core = PacketRKL1(Xa.shape[2], 0, Config1(target_list=[0], seed=root, check=B.check, **kw), lib)
        core.form(evtr, born=0); feats = core.S.get(0, [])
        p = fit_predict(bcols + [evtr.col(e) for e in feats], y, bcols2 + [evte.col(e) for e in feats], lam=0.3)
        exk = core.export()
        out["arms"][arm] = dict(risk=st.mse(p[:24], y2[:24]), pair_risk=st.mse(p[24:], y2[24:]), structures=[repr(e) for e in feats],
                                events=[{k: v for k, v in e.items() if k in ("G", "outcome", "expr", "gate", "threshold", "mode", "kind")} for e in exk["events"]],
                                operators=list(exk["operators"]), selective_operators=exk["selective_operators"], n_latents=len(exk["latents"]),
                                cpu=time.process_time() - t1)
    out["core_cpu_s"] = time.process_time() - t0
    out["code_sha"] = code_hash(["rkl1/core1.py", "rkl1/expr1.py", "rkl1/preq.py", "rkl1/distill1.py", "scripts_r011/exp_om.py"])
    out["provenance"] = dict(data="OMEGA v4.2 world.py (EVALUATOR, read-only copy)", mask="public validity mask (packet boundary), no hidden signal")
    return out


def jobs():
    return [dict(id=f"om_{f}_{r}", root=r, family=f, cap_s=240) for r in range(978101, 978109) for f in FAMILIES]
