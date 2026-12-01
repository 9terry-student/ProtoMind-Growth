"""R10-D: temporal state formation on the OMEGA v4.2 packet families (R009 X1 data path, read-only OMEGA copy).
Roots 975601-975608 x 6 families. Per packet: front-padded input rows (sensors, previous y, previous-action one-hot);
target = last y. 64 ancestry packets train; risk on 24 new packets, pair_risk on 32 alias packets (OMEGA units).
Arms: compact (OMEGA Compact, closed form) | tt (R008 TT_temporal_knowledge) | cps0 (RKL-0 with M2/M3 off == CPS-0 on
packets, as R009 X1 'cps') | rkl (RKL-0: latent growth on the packet lift at the last step + rational-kernel distillation).
Readout for cps0 / rkl: ridge 0.3 on [bias, last sensors] + admitted structures (as X1)."""
import time
import numpy as np
from scipy.signal import lfilter
import budget10 as B
from common10 import code_hash
from rkl.core import RKL, Config
from rkl.expr import Evaluator, Registry, BANK, apply_filter, key
from cps.core0 import fit_predict

FAMILIES = ("markov", "short", "delay", "integrator", "variable", "impossible")


class PacketEvaluator(Evaluator):
    """expressions over front-padded packets X (n, Tf, d); the Core sees one position per packet (value at the last step)."""
    def __init__(self, X, reg, base_cols):
        super().__init__(np.zeros((X.shape[0], 2, X.shape[2])), np.zeros((X.shape[0], 1), int), 0, reg)
        self.X = X; self.E, self.T = X.shape[0], 1; self.base_cols = base_cols; self.full = {}; self.ffull = {}

    def __call__(self, e):
        return self.fullv(e)[:, -1:]

    def fullv(self, e):
        k = key(e)
        v = self.full.get(k)
        if v is not None:
            return v
        t = e[0]
        if t == "ch":
            v = self.X[:, :, e[1]]
        elif t == "prod":
            v = self.fullv(e[1]) * self.fullv(e[2])
        elif t == "leak":
            v = lfilter([1.0], [1.0, -float(e[1])], self.fullv(e[2]), axis=1)
        elif t == "kern":
            b, a = self.reg.kern_filter(e[1]); v = lfilter(b, a, self.fullv(e[2]), axis=1)
        elif t == "lat":
            L = self.reg.lat[e[1]]; v = np.zeros(self.X.shape[:2])
            for s, w in zip(L["sources"], L["W"]):
                v += np.tensordot(self.filtered_full(s), w, axes=([0], [0]))
        else:
            raise ValueError(e)
        self.full[k] = v
        return v

    def filtered_full(self, s):
        k = key(s)
        F = self.ffull.get(k)
        if F is None:
            x = self.fullv(s); F = np.stack([apply_filter(x, f) for f in BANK]); self.ffull[k] = F
        return F

    def filtered(self, s):
        return self.filtered_full(s)[:, :, -1:]


class PacketRKL(RKL):
    def _y(self, ev, j):
        return self.ytr

    def _base(self, ev, j):
        return list(ev.base_cols)


def run(job):
    t0 = time.process_time()
    from scripts_r008 import exp_e5
    st, wd = exp_e5._omega()
    from kcg import ttrees as TT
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
    padT = lambda X: np.concatenate([np.zeros((X.shape[0], T2 - X.shape[1], X.shape[2])), X], 1)
    bcols = [base[:, i] for i in range(base.shape[1])]; bcols2 = [base2[:, i] for i in range(base2.shape[1])]
    for arm in ("cps0", "rkl"):
        t1 = time.process_time(); reg = Registry()
        evtr, evte = PacketEvaluator(padT(Xs), reg, bcols), PacketEvaluator(padT(X2), reg, bcols2)
        cfg = Config(latent=(arm == "rkl"), target_list=[0], seed=root, check=B.check)
        core = PacketRKL(Xs.shape[2], 0, cfg, reg); core.ytr = y
        core.form(evtr, born=0)
        feats = core.S.get(0, [])
        p = fit_predict(bcols + [evtr.col(e) for e in feats], y, bcols2 + [evte.col(e) for e in feats], lam=0.3)
        out["arms"][arm] = dict(risk=st.mse(p[:24], y2[:24]), pair_risk=st.mse(p[24:], y2[24:]), structures=[repr(e) for e in feats],
                                events=[{k: v for k, v in e.items() if k in ("G_cf", "outcome", "expr", "gate", "threshold")} for e in core.events],
                                created_ops=list(core.export()["created_operators"]), n_cand_evals=int(core.n_cand_evals), cpu=time.process_time() - t1)
    out["core_cpu_s"] = time.process_time() - t0
    out["code_sha"] = code_hash(["rkl/core.py", "rkl/expr.py", "rkl/latent.py", "rkl/distill.py", "scripts_r010/exp_d.py"])
    return out


def jobs():
    return [dict(id=f"d_{f}_{r}", root=r, family=f) for f in FAMILIES for r in range(975601, 975609)]
