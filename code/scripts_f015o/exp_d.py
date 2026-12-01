"""Study D (non-gradient; pre-registration HYPOTHESES_PREREGISTERED_F015O_D.json).
 d1_<root>  closed-form multi-direction knowledge-conditioned representation in LINEAR S3 worlds (+ new function y2):
            knowledge fibre (function-cell direction) + free fibre (residual PCA) vs knowledge only / free only / raw;
            function-level falsification of wrong state / function cells at n = 1, 2, 4.      roots 990801-990830
 d2_<cond>  FLM extended (lcn1.flm): complex function (resonance), receiver chart (time constant, period), conditions
            full support / low-frequency probe support / uncertain channel correspondence / partially overlapping senders /
            status B (sender posterior with declared prior) / status C (overconfident sender); 200 trials each, seeds 990851+
 d3         lineage without evaluator latent sources: traceable reuse / shared latent with a common index / shared latent
            without a common index / independent; fusion rules and e-value merging; sequential e-process (predictable vs
            non-predictable plug-in); 400 trials, seeds 990871+"""
import os, sys
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from worlds_g1 import G1World, M_S  # noqa: E402  (EVALUATOR_ONLY)
from lcn0.kcjepa import ar1, kc_direction  # noqa: E402
from lcn1 import funcs as FC  # noqa: E402
from lcn1 import flm as FL  # noqa: E402
import budget15 as B  # noqa: E402


def corr2(a, b):
    c = np.corrcoef(np.ravel(a), np.ravel(b))[0, 1]; return float(c ** 2) if np.isfinite(c) else 0.0


# ====================================================================== D1
def d1(root):
    W = G1World(root); out = dict(root=root)
    OA, AA, SA, YA, _ = W.collect2(2, 1, 0, instrumented=True, nonlinear=False); x = OA[:, :, 0]; p_core, _ = ar1(x); q = FC.fit_function_cell(x, YA)["q"]
    OU, AU, SU, YU, _ = W.collect2(16, 2, 0, nonlinear=False); OL, AL, SL, YL, Y2L = W.collect2(4, 2, 2, nonlinear=False); OT, AT, ST, YT, Y2T = W.collect2(16, 2, 1, nonlinear=False)
    wf = FC.f_direction(OU, YU, q); ws = kc_direction(OU, AU, M_S, p_core)[0]
    R = OU.reshape(-1, OU.shape[2]); R = R - R.mean(0); proj = R - np.outer(R @ wf, wf) / (wf @ wf)
    ev, V = np.linalg.eigh(np.cov(proj.T)); Wfree = V[:, -3:]; ev2, V2 = np.linalg.eigh(np.cov(R.T)); Wpca = V2[:, -4:]
    reps = dict(knowledge=wf[:, None], free_pca4=Wpca, multi=np.c_[wf, Wfree], raw=np.eye(OU.shape[2]))
    def probe(Wm):
        Z = OT @ Wm; h = 8; Fz = lambda Z_: np.concatenate([np.ones(Z_.shape[:2] + (1,)), Z_], 2).reshape(-1, Z_.shape[2] + 1); o = []
        for i in range(5):
            b = np.linalg.lstsq(Fz(Z[:h]), ST[:h, :, i].reshape(-1), rcond=None)[0]; yv = ST[h:, :, i].reshape(-1); o.append(float(1 - ((yv - Fz(Z[h:]) @ b) ** 2).mean() / yv.var()))
        return o
    out["reps"] = {}
    for nm, Wm in reps.items():
        ZL, ZT = OL @ Wm, OT @ Wm; rec = dict(probe=probe(Wm), r2_s1_first=corr2(ZT[:, :, 0], ST[:, :, 1]))
        for ny in (1, 4):
            kind = "FIRz" if Wm.shape[1] > 1 else "FIR1"; fl = (lambda Z: FC.feats_of(kind, Z if Wm.shape[1] > 1 else Z[:, :, 0]))
            rec[f"y2_n{ny}"] = FC.nmse(kind, fl(ZL[:ny]), Y2L[:ny], fl(ZT), Y2T)
        out["reps"][nm] = rec
    out["state_r2"] = corr2(OT @ ws, ST[:, :, 1])
    fals = {}
    for arm, (p, qq) in dict(core=(p_core, q), wrong_state=(float(W.poles[2]), q), wrong_func=(p_core, float(np.clip(q - 0.3, 0.2, 0.95)))).items():
        w = kc_direction(OU, AU, M_S, p)[0]
        for ny in (1, 2, 4):
            r = FC.relaxation_select(OL[:ny] @ w, OL[:ny], OU, AU, M_S, YL[:ny], qq); fals[f"{arm}/n{ny}"] = dict(fired=r["fired"], choice=r["choice"], abstain=r["abstain"])
    out["falsification"] = fals
    return out


# ====================================================================== D2 FLM extended
def res(th, X):
    rho, om = th; rho = np.clip(rho, 0.05, 0.995); c = np.cos(om)
    return lfilter((1 - 2 * rho * c + rho ** 2) / max(1 - rho * c, 1e-3) * np.array([1.0, -rho * c]), [1.0, -2 * rho * c, rho ** 2], X, axis=-1).reshape(-1)


def to_phi(th):
    return np.array([-1.0 / np.log(th[0]), 2 * np.pi / th[1]])


def to_th(ph):
    return np.array([np.exp(-1.0 / max(ph[0], 1e-3)), 2 * np.pi / max(ph[1], 1e-3)])


def g_rec(ph, X):
    return res(to_th(ph), X)


def gen(r, th, E, T=64, chan=None):
    X = np.zeros((E, T + 1)); X[:, 0] = r.normal(0, 1, E)
    for t in range(T):
        X[:, t + 1] = 0.8 * X[:, t] + r.normal(0, 0.6, E)
    M = res(th, X).reshape(E, T + 1); y = np.zeros((E, T + 1))
    for t in range(T):
        y[:, t + 1] = 0.3 * y[:, t] + 1.0 * M[:, t] + 0.3 * r.normal()
    return X, y


def nll_fn(X, y, g, ph_or_th):
    E, T1 = y.shape; Mx = g(ph_or_th, X).reshape(E, T1); D = np.stack([np.ones((E, T1 - 1)), y[:, :-1], Mx[:, :-1]], 2).reshape(-1, 3)
    t = y[:, 1:].reshape(-1); b = np.linalg.lstsq(D, t, rcond=None)[0]; s = float(((t - D @ b) ** 2).sum()); return 0.5 * len(t) * np.log(s / len(t))


def fit(X, y, g, x0, bounds, extra=None):
    f = lambda v: nll_fn(X, y, g, v) + (extra(v) if extra else 0.0)
    best = None
    for s in x0:
        r = minimize(f, s, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    v = best.x; H = np.zeros((2, 2)); h = np.array([1e-3, 1e-3]) * np.maximum(np.abs(v), 1)
    for i in range(2):
        for j in range(2):
            ei = np.zeros(2); ej = np.zeros(2); ei[i] = h[i]; ej[j] = h[j]
            H[i, j] = (f(v + ei + ej) - f(v + ei - ej) - f(v - ei + ej) + f(v - ei - ej)) / (4 * h[i] * h[j])
    w, U = np.linalg.eigh(H); H = U @ np.diag(np.maximum(w, 1e-6)) @ U.T
    return v, H


TB = [(0.6, 0.98), (0.2, 1.5)]; PB = [(1.0, 60.0), (4.0, 30.0)]


def d2(cond, trials=200, seed=990851):
    rec = {}
    imp = np.zeros((1, 40)); imp[0, 0] = 1.0
    for t in range(trials):
        r = np.random.default_rng([seed, ["full", "lowfreq", "corr", "overlap", "statusB", "statusC"].index(cond), t])
        th = np.array([r.uniform(0.8, 0.95), r.uniform(0.3, 1.1)]); ph_true = to_phi(th); h_true = res(th, imp)
        Xs, ys = gen(r, th, 8); th_s, Hs = fit(Xs, ys, res, [[0.88, 0.5], [0.88, 0.9]], TB); Vs = np.linalg.inv(Hs)
        if cond == "lowfreq":
            P = np.zeros((4, 40)); P[:, 0] = r.normal(0, 1, 4)
            for k in range(1, 40):
                P[:, k] = 0.985 * P[:, k - 1] + r.normal(0, 0.1, 4)
        else:
            P = np.vstack([imp, r.normal(0, 1, (3, 40))])
        Xr, yr = gen(r, th, 1); x0r = [to_phi([0.88, 0.5]), to_phi([0.88, 0.9])]
        ph_own, Hown = fit(Xr, yr, g_rec, x0r, PB)
        out = {}
        def add(name, ph, H):
            Hm = np.atleast_2d(H); cov = bool(np.all(np.abs(ph - ph_true) <= 1.96 * np.sqrt(np.diag(np.linalg.inv(Hm)))))
            out[name] = dict(err=float(np.sqrt(np.mean((res(to_th(ph), imp) - h_true) ** 2))), cover=cov)
        add("own_only", ph_own, Hown)
        m = FL.make(res, th_s, Vs, P, lineage={("s", e) for e in range(8)})
        if cond == "statusC":
            m.S = m.S / 10.0; m.status = "C"
        if cond == "statusB":                                      # sender posterior with a WRONG confident prior, declared
            J0 = np.eye(2) * 400.0; th0 = th + np.array([0.04, 0.25]); prior = lambda v: 0.5 * (v - th0) @ J0 @ (v - th0)
            th_b, Hb = fit(Xs, ys, res, [[0.88, 0.5], [0.88, 0.9]], TB, extra=prior); mB = FL.make(res, th_b, np.linalg.inv(Hb), P, status="B", prior_info=(J0, J0 @ th0))
            # naive: posterior used as likelihood ; removal: information minus the declared prior, mean by GLS correction
            def use(msg):
                pm, Jm = FL.pullback(msg, g_rec, ph_own); v, H = fit(Xr, yr, g_rec, [ph_own], PB, extra=lambda q_: 0.5 * (q_ - pm) @ Jm @ (q_ - pm)); return v, H
            v, H = use(mB); add("naive_posterior", v, H)
            Vl = FL.remove_prior(mB, np.linalg.inv(Hb), J0); th_l = Vl @ (Hb @ th_b - J0 @ th0)
            mA = FL.make(res, th_l, Vl, P, status="A"); v, H = use(mA); add("prior_removed", v, H)
            v, H = use(m); add("true_likelihood", v, H)
            rec.setdefault("rows", []).append(out); continue
        if cond == "overlap":                                       # second sender shares half of the first sender's episodes
            Xs2, ys2 = gen(r, th, 4); Xc = np.concatenate([Xs[:4], Xs2]); yc = np.concatenate([ys[:4], ys2])
            th_2, H2 = fit(Xc, yc, res, [[0.88, 0.5], [0.88, 0.9]], TB)
            a1 = frozenset(("s", e) for e in range(8)); a2 = frozenset([("s", e) for e in range(4)] + [("s2", e) for e in range(4)])
            for rule in ("product", "gls", "ci"):
                mu_f, V_f = FL.fuse([th_s, th_2], [Vs, np.linalg.inv(H2)], atoms=[a1, a2], rule=rule)
                mf = FL.make(res, mu_f, V_f, P); pm, Jm = FL.pullback(mf, g_rec, ph_own)
                v, H = fit(Xr, yr, g_rec, [ph_own], PB, extra=lambda q_: 0.5 * (q_ - pm) @ Jm @ (q_ - pm)); add(f"fuse_{rule}", v, H)
            rec.setdefault("rows", []).append(out); continue
        if cond == "corr":                                          # receiver has two candidate input channels; truth = channel b
            Xa = 0.6 * Xr + 0.8 * np.random.default_rng([seed, 99, t]).normal(0, 1, Xr.shape); Xb = Xr
            ph_a, Ha = fit(Xa, yr, g_rec, x0r, PB); nll_a = nll_fn(Xa, yr, g_rec, ph_a); nll_b = nll_fn(Xb, yr, g_rec, ph_own)
            pm, Jm = FL.pullback(m, g_rec, ph_own)
            for nm, XX, p0 in (("assume_a", Xa, ph_a), ("select_by_evidence", Xb if nll_b <= nll_a else Xa, ph_own if nll_b <= nll_a else ph_a)):
                v, H = fit(XX, yr, g_rec, [p0], PB, extra=lambda q_: 0.5 * (q_ - pm) @ Jm @ (q_ - pm)); add(nm, v, H)
            w_b = 1.0 / (1.0 + np.exp(nll_b - nll_a)); out["evidence_weight_true_channel"] = dict(err=float(w_b), cover=bool(w_b > 0.5))
            rec.setdefault("rows", []).append(out); continue
        # full / lowfreq / statusC
        pm, Jm = FL.pullback(m, g_rec, ph_own)
        v, H = fit(Xr, yr, g_rec, [ph_own], PB, extra=lambda q_: 0.5 * (q_ - pm) @ Jm @ (q_ - pm)); add("flm", v, H)
        ph_s = to_phi(th_s); Gt = FL.jac(lambda a, _: to_phi(a), th_s, None); Vp = Gt @ Vs @ Gt.T; Jp = np.linalg.inv(Vp)   # exact known-transform (delta method)
        v, H = fit(Xr, yr, g_rec, [ph_own], PB, extra=lambda q_: 0.5 * (q_ - ph_s) @ Jp @ (q_ - ph_s)); add("known_transform", v, H)
        Jw = np.linalg.inv(Vs); v, H = fit(Xr, yr, g_rec, [ph_own], PB, extra=lambda q_: 0.5 * (q_ - th_s) @ Jw @ (q_ - th_s)); add("param_msg_wrong_chart", v, H)
        mk = FL.FLM(probes=P, mu=m.mu, S=np.eye(len(m.mu)) * float(np.mean(np.diag(m.S)))); pk, Jk = FL.pullback(mk, g_rec, ph_own)
        v, H = fit(Xr, yr, g_rec, [ph_own], PB, extra=lambda q_: 0.5 * (q_ - pk) @ Jk @ (q_ - pk)); add("fkp_isotropic", v, H)
        if cond == "statusC":
            own_pred = g_rec(ph_own, P); Go = FL.jac(g_rec, ph_own, P); own_var = np.diag(Go @ np.linalg.inv(Hown) @ Go.T)
            kap = FL.calibrate_scale(m, own_pred, own_var); mc = FL.FLM(probes=P, mu=m.mu, S=m.S * kap, status="B"); pc, Jc = FL.pullback(mc, g_rec, ph_own)
            v, H = fit(Xr, yr, g_rec, [ph_own], PB, extra=lambda q_: 0.5 * (q_ - pc) @ Jc @ (q_ - pc)); add("flm_calibrated", v, H)
            out["kappa"] = dict(err=kap, cover=True)
        rec.setdefault("rows", []).append(out)
        if t % 20 == 0:
            B.check()
    rows = rec["rows"]; keys = rows[0].keys()
    return {k: dict(err_median=float(np.median([x[k]["err"] for x in rows])), err_mean_log=float(np.mean(np.log([max(x[k]["err"], 1e-6) for x in rows]))),
                    coverage=float(np.mean([x[k]["cover"] for x in rows])), log_err=[float(np.log(max(x[k]["err"], 1e-6))) for x in rows]) for k in keys}


# ====================================================================== D3 lineage
def ar_series(r, E, T, p):
    x = np.zeros((E, T)); x[:, 0] = r.normal(0, 1, E)
    for t in range(1, T):
        x[:, t] = p * x[:, t - 1] + r.normal(0, np.sqrt(1 - p ** 2), E)
    return x


def d3(trials=400, seed=990871):
    out = {}
    for scen in ("independent", "traceable_reuse", "latent_common_index", "latent_no_index"):
        rows = []; ev = {k: [] for k in ("product", "mean", "grouped")}; pw = {k: [] for k in ev}
        for t in range(trials):
            r = np.random.default_rng([seed, ("independent", "traceable_reuse", "latent_common_index", "latent_no_index").index(scen), t]); p = r.uniform(0.4, 0.8)
            base = ar_series(r, 8, 64, p)
            if scen == "independent":
                xa, xb = base[:4], base[4:]; atoms = (frozenset(range(4)), frozenset(range(4, 8))); index = True
            elif scen == "traceable_reuse":
                xa, xb = base[:4], base[2:6]; atoms = (frozenset(range(4)), frozenset(range(2, 6))); index = True
            elif scen == "latent_common_index":
                xa = base[:4] + r.normal(0, 0.3, (4, 64)); xb = base[:4] + r.normal(0, 0.3, (4, 64)); atoms = (frozenset({"sensA"}), frozenset({"sensB"})); index = True
            else:   # the second learner's records carry no common index (episode order / timestamps unknown to the Core)
                xa = base[:4] + r.normal(0, 0.3, (4, 64)); xb = (base[:4] + r.normal(0, 0.3, (4, 64)))[r.permutation(4)]; atoms = (frozenset({"sensA"}), frozenset({"sensB"})); index = False
            pa, Ja = ar1(xa); pb, Jb = ar1(xb); va, vb = 1 / Ja, 1 / Jb; ests = [np.array([pa]), np.array([pb])]; covs = [np.array([[va]]), np.array([[vb]])]
            core_atoms_known = scen in ("independent", "traceable_reuse")       # episode IDs traceable by the Core
            res_ = {}
            res_["naive_product"] = FL.fuse(ests, covs, rule="product")
            res_["atom_lineage"] = FL.fuse(ests, covs, atoms=list(atoms), rule="gls") if core_atoms_known else FL.fuse(ests, covs, rule="product")
            if index and not core_atoms_known:                                  # score correlation on the common index
                sa = ((xa[:, 1:] - pa * xa[:, :-1]) * xa[:, :-1]).reshape(-1); sb = ((xb[:, 1:] - pb * xb[:, :-1]) * xb[:, :-1]).reshape(-1)
                rho = float(np.corrcoef(sa, sb)[0, 1]); C = np.array([[va, rho * np.sqrt(va * vb)], [rho * np.sqrt(va * vb), vb]])
                Ci = np.linalg.inv(C); one = np.ones(2); v = 1 / (one @ Ci @ one); res_["score_corr"] = (np.array([v * one @ Ci @ np.array([pa, pb])]), np.array([[v]]))
            else:
                res_["score_corr"] = res_["atom_lineage"] if core_atoms_known else FL.fuse(ests, covs, rule="ci")
            res_["ci"] = FL.fuse(ests, covs, rule="ci")
            res_["lcn1_rule"] = res_["atom_lineage"] if core_atoms_known else (res_["score_corr"] if index else res_["ci"])
            rows.append({k: bool(abs(float(m[0]) - p) <= 1.96 * np.sqrt(float(V[0, 0]))) for k, (m, V) in res_.items()} | {"w_" + k: float(np.sqrt(V[0, 0])) for k, (m, V) in res_.items()})
            # e-values: tension of each learner's estimate vs the TRUE p (null) and vs p + 0.06 (alternative) ; 4 learners
            les0, les1 = [], []
            for k, (pe, Je) in enumerate([(pa, Ja), (pb, Jb)] + [ar1(ar_series(r, 2, 64, p)) for _ in range(2)]):
                v = 1 / Je; tau2 = 0.05 ** 2
                for ref, lst in ((p, les0), (p + 0.06, les1)):
                    lst.append(float(-0.5 * np.log((v + tau2) / v) - (pe - ref) ** 2 / (2 * (v + tau2)) + (pe - ref) ** 2 / (2 * v)))
            groups = [0, 0 if scen != "independent" else 1, 2, 3]; verified = {0: core_atoms_known, 1: True, 2: True, 3: True}
            if scen == "independent":
                verified = {0: True, 1: True, 2: True, 3: True}
            for lst, acc in ((les0, ev), (les1, pw)):
                acc["product"].append(sum(lst) >= np.log(100)); acc["mean"].append(FL.merge_e(lst, [0, 0, 0, 0], {0: False}) >= np.log(100))
                acc["grouped"].append(FL.merge_e(lst, groups, verified) >= np.log(100))
        keys = [k for k in rows[0] if not k.startswith("w_")]
        out[scen] = dict(coverage={k: float(np.mean([x[k] for x in rows])) for k in keys}, width={k: float(np.mean([x["w_" + k] for x in rows])) for k in keys},
                         type1={k: float(np.mean(v)) for k, v in ev.items()}, power={k: float(np.mean(v)) for k, v in pw.items()})
    # sequential e-process: predictable plug-in (alternative from PAST episodes) vs non-predictable (from the current episode)
    seq = {"predictable": 0, "nonpredictable": 0}; n_tr = 400
    for t in range(n_tr):
        r = np.random.default_rng([seed + 7, t]); p = r.uniform(0.4, 0.8); logE = {"predictable": 0.0, "nonpredictable": 0.0}; hit = {k: False for k in logE}
        past = []
        for e in range(20):
            x = ar_series(r, 1, 64, p); pe, Je = ar1(x); v = 1 / Je
            for k in logE:
                alt = (np.mean(past) if past else p + 0.05) if k == "predictable" else pe       # plug-in alternative mean
                lr = -0.5 * (pe - alt) ** 2 / v + 0.5 * (pe - p) ** 2 / v; logE[k] += float(np.log(0.5 + 0.5 * np.exp(min(lr, 50))))
                hit[k] = hit[k] or logE[k] >= np.log(100)
            past.append(pe)
        for k in seq:
            seq[k] += int(hit[k])
    out["sequential_type1_alpha0.01"] = {k: v / n_tr for k, v in seq.items()}
    return out


def run(job):
    k = job["kind"]
    if k == "d1":
        return dict(id=job["id"], kind=k, **d1(job["root"]))
    if k == "d2":
        return dict(id=job["id"], kind=k, cond=job["cond"], result=d2(job["cond"]))
    return dict(id=job["id"], kind=k, result=d3())


def jobs():
    out = [dict(id=f"d1_{r}", kind="d1", root=r, cap_s=600) for r in range(990801, 990831)]
    out += [dict(id=f"d2_{c}", kind="d2", cond=c, root=990851, cap_s=1800) for c in ("full", "lowfreq", "corr", "overlap", "statusB", "statusC")]
    out += [dict(id="d3", kind="d3", root=990871, cap_s=1800)]
    return out
