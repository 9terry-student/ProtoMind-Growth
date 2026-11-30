"""R9-X1: temporal structure formation on the OMEGA v4.2 packet families (read-only OMEGA copy, R008 E5 data path).
Arms (risk on 24 new packets, OMEGA units; pair_risk on 32 alias packets):
  compact   OMEGA Compact (closed-form RPI state, 'learned' mode)        window8 / kernel: OMEGA direct baselines
  tt        R008 TT_temporal_knowledge (kcg.ttrees + scripts_r008.exp_e5.select, read-only import)
  cps       CPS-0 formation: grammar over packet-row channels (sensors, previous y, previous-action one-hot),
            leak poles refined in [0.3, 1] (1 = integrator), code-length admission + swap, readout = last value
  cps_nos   CPS-0 without swap (forward admission only)
history_gru (gradient path) is NOT run in R009. Roots 972401-972408 x 6 families.
Usage: python scripts_r009/x1.py [--workers 12]"""
import os, sys, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE)
import numpy as np
from cps.core0 import CPS0, Config, key, fit_predict

RUNS = os.path.join(os.path.dirname(CODE), "runs_r009", "X1")
FAMILIES = ("markov", "short", "delay", "integrator", "variable", "impossible")


class PacketEvaluator:
    """expressions on front-padded packets X (n, Tmax, d); a feature is the value at the last step."""
    def __init__(self, X):
        self.X = X; self.E, self.T = X.shape[0], 1; self.full = {}
        self.A = np.zeros((X.shape[0], 1), int)

    def __call__(self, e):
        k = key(e)
        if k in self.full:
            return self.full[k]
        if e[0] == "ch":
            v = self.X[:, :, e[1]]
        elif e[0] == "prod":
            v = self(e[1]) * self(e[2])
        elif e[0] == "leak":
            s = self(e[2]); v = np.empty_like(s); m = np.zeros(s.shape[0]); p = float(e[1])
            for t in range(s.shape[1]):
                m = p * m + s[:, t]; v[:, t] = m
        else:
            raise ValueError(e)
        self.full[k] = v
        return v

    def col(self, e, rows=None):
        v = self(e)[:, -1]
        return v if rows is None else v[rows]


class PacketCPS(CPS0):
    def __init__(self, d, cfg, y, base):
        super().__init__(d, 0, cfg); self.y, self.base = y, base

    def _targets(self, ev, rows=None):
        return {0: self.y if rows is None else self.y[rows]}

    def _base(self, ev, j, rows):
        return [b[rows] for b in self.base]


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
    # OMEGA baselines (closed form only)
    tx = [wd.masked_inputs(x) for x in ancestry]; ex = [wd.masked_inputs(x) for x in target]
    m = st.Compact.fit(tx, y, None); est = m.features(ex) @ m.head
    out["arms"]["compact"] = dict(risk=st.mse(est[:24], y2[:24]), pair_risk=st.mse(est[24:], y2[24:]))
    for mode in ("window8", "kernel"):
        head, basis, n = st.direct(tx, y, mode)
        h = st.window(ex, int(mode[6:]) if mode.startswith("window") else 96)
        p = (st.kernel(h, basis) if basis is not None else h) @ head
        out["arms"][mode] = dict(risk=st.mse(p[:24], y2[:24]), pair_risk=st.mse(p[24:], y2[24:]))
    # R008 TT_temporal_knowledge (read-only)
    rows = tx; rows2 = ex
    Rall = np.vstack(rows); mu, sd = Rall.mean(0), Rall.std(0) + 1e-6
    Xs, Ms = TT.pad(rows, mu, sd); X2, M2 = TT.pad(rows2, mu, sd)
    base = st.bias(np.array([r[-1, :4] for r in rows])); base2 = st.bias(np.array([r[-1, :4] for r in rows2]))
    t1 = time.process_time()
    chosen, log = exp_e5.select("temporal", "knowledge", Xs, Ms, y, base, st, np.random.default_rng([root, 31, 0]))
    if chosen:
        V = TT.last_values(chosen, Xs, Ms); V2 = TT.last_values(chosen, X2, M2); m_, s_ = V.mean(0), V.std(0) + 1e-6
        X, Xt = np.c_[base, (V - m_) / s_], np.c_[base2, (V2 - m_) / s_]
    else:
        X, Xt = base, base2
    p = Xt @ st.ridge(X, y, .3)
    out["arms"]["tt"] = dict(risk=st.mse(p[:24], y2[:24]), pair_risk=st.mse(p[24:], y2[24:]), selected=[x["sig"] for x in log], cpu=time.process_time() - t1)
    # CPS-0
    T2 = max(Xs.shape[1], X2.shape[1])
    def padT(X):
        return np.concatenate([np.zeros((X.shape[0], T2 - X.shape[1], X.shape[2])), X], 1)
    evtr, evte = PacketEvaluator(padT(Xs)), PacketEvaluator(padT(X2))
    bcols = [base[:, i] for i in range(base.shape[1])]; bcols2 = [base2[:, i] for i in range(base2.shape[1])]
    for arm, sw in (("cps", True), ("cps_nos", False)):
        t1 = time.process_time()
        cfg = Config(grammar="generic", poles=(0.5, 0.75, 0.9, 0.97), refine=True, swap=sw, vocab=True, max_feat=3, seed=root)
        core = PacketCPS(Xs.shape[2], cfg, y, bcols).form(evtr, born=0)
        feats = core.S.get(0, [])
        p = fit_predict(bcols + [evtr.col(e) for e in feats], y, bcols2 + [evte.col(e) for e in feats], lam=0.3)
        out["arms"][arm] = dict(risk=st.mse(p[:24], y2[:24]), pair_risk=st.mse(p[24:], y2[24:]), structures=[repr(e) for e in feats],
                                n_cand_evals=int(core.n_cand_evals), cpu=time.process_time() - t1)
    out["cpu"] = time.process_time() - t0
    return out


def jobs():
    return [dict(id=f"X1_{f}_{r}", root=r, family=f) for f in FAMILIES for r in range(972401, 972409)]


def _work(job):
    p = os.path.join(RUNS, job["id"] + ".json")
    if os.path.exists(p):
        return job["id"], "skip"
    try:
        r = run(job); tmp = p + ".tmp"; json.dump(r, open(tmp, "w", encoding="utf-8"), indent=1, default=float); os.replace(tmp, p)
        return job["id"], f"ok {r['cpu']:.0f}s"
    except Exception as ex:
        import traceback
        json.dump(dict(job=job, error=traceback.format_exc()), open(p.replace(".json", ".FAILED.json"), "w"), indent=1)
        return job["id"], "FAILED " + repr(ex)[:200]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--only", default="")
    a = ap.parse_args(); os.makedirs(RUNS, exist_ok=True)
    js = [j for j in jobs() if a.only in j["id"]]
    if a.workers <= 1:
        for j in js: print(*_work(j), flush=True)
    else:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(_work, js): print(*r, flush=True)
