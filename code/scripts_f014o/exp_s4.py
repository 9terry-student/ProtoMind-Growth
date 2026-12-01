"""S4 joint explanation / falsification / identity / lineage / LCN-HFC interface / message accuracy
(pre-registered in HYPOTHESES_PREREGISTERED_F014O_S4.json).
  s4a_<root>  forced wrong common principle vs joint-true vs separate vs LCN (tie hypothesis + homogeneity test -> untie)
  s4b         same value vs same cause: value BF / covariation BF / covariation + intervention (200 trials per scenario)
  s4c         lineage beyond IDs: disjoint / overlapping / shared latent cause / reused estimate; fusion rules; e-merging
  s4d         functional likelihood message vs parameter message vs FedAvg vs FKP across coordinate charts, corrupted and
              correlated senders
  s4e         Laplace message vs exact grid posterior for a pole inside a nonlinear composition"""
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import chi2
from worlds_s4 import S4aUniverse, S4A_TASKS, Life, ar_series
from lcn0 import fitting as F
from lcn0 import messages as MS
from lcn0.kcjepa import ar1

Y = (3, 4, 5, 6)


# ====================================================================== S4a
def _cols(ld, cells, d, assign):
    """columns for the 4 functions given cell values and an assignment {func: {'K': name, 'R': name}}."""
    out = {}
    for i, j in enumerate(Y):
        a = assign[i]; fs = []
        if a.get("R"):
            r = cells[a["R"]]; fs += [("pair", r[0], r[1]), ("zero", r[2])]
        if a.get("K"):
            fs += [("pole", cells[a["K"]][0])]
        if a.get("D"):
            fs += [("delay", d)]
        src = [0, 1, 2, 0][i]
        out[j] = ld.lti(fs, src)
    return out


def joint_fit(ld, d, assign, init, fixed=None):
    names = sorted(init); sizes = [len(init[k]) for k in names]

    def unpack(th):
        c = {}; k = 0
        for nm, sz in zip(names, sizes):
            c[nm] = th[k:k + sz]; k += sz
        if fixed:
            c.update(fixed)
        return c

    def obj(th):
        c = unpack(th)
        for nm, v in c.items():
            if len(v) == 1 and not abs(v[0]) < 0.995:
                return 1e30
            if len(v) == 3 and not (0 < v[0] < 0.995 and 0 < v[1] < np.pi):
                return 1e30
        cols = _cols(ld, c, d, assign)
        return sum(0.5 * ld.n * np.log(F.sse_cols(ld.base(j), ld.y(j), [cols[j]]) / ld.n) for j in Y if any(assign[i] for i in [Y.index(j)]))
    th0 = np.concatenate([np.asarray(init[k], float) for k in names])
    r = minimize(obj, th0, method="Nelder-Mead", options=dict(maxfev=3000, xatol=1e-6, fatol=1e-7))
    return unpack(r.x), r.fun


def test_nmse(ld, lt, cells, d, assign):
    c_tr, c_te = _cols(ld, cells, d, assign), _cols(lt, cells, d, assign); out = {}
    for j in Y:
        D = np.c_[ld.base(j), c_tr[j].reshape(-1)]; Dt = np.c_[lt.base(j), c_te[j].reshape(-1)]
        b = np.linalg.lstsq(D, ld.y(j), rcond=None)[0]; yt = lt.y(j); out[str(j)] = float(((Dt @ b - yt) ** 2).mean() / yt.var())
    return out


def per_function_K(ld, d, cells, assign, kname, funcs):
    """ML estimate and information of the shared K value from each function alone (R fixed at the joint value)."""
    est = {}
    for i in funcs:
        def obj(p):
            if not abs(p[0]) < 0.995:
                return 1e30
            c = dict(cells); c[kname] = p; j = Y[i]
            return 0.5 * ld.n * np.log(F.sse_cols(ld.base(j), ld.y(j), [_cols(ld, c, d, assign)[j]]) / ld.n)
        r = minimize(obj, cells[kname], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9)); p = r.x; h = 1e-3
        J = (obj(p + h) - 2 * obj(p) + obj(p - h)) / h ** 2; est[i] = (float(p[0]), max(float(J), 1.0))
    return est


def s4a(root):
    out = dict(root=root, deltas={})
    for delta in (0.0, 0.02, 0.05, 0.10):
        U = S4aUniverse(root, delta); L = Life(U, S4A_TASKS, root * 10 + int(delta * 100)); O, A, _ = L.collect(2, 0); Ot, At, _ = L.collect(8, 1)
        ld, lt = F.LifeData(O, A), F.LifeData(Ot, At); r = np.random.default_rng([root, 62, int(delta * 100)])
        Rt = np.array([U.rho, U.theta, U.rho * np.cos(U.theta)]); jit = lambda v: np.asarray(v) + r.normal(0, 0.01, len(v))
        R0 = jit(Rt); Ka0 = jit([U.pa]); Kb0 = jit([U.pb]); K0 = jit([(U.pa + U.pb) / 2])
        res = {}
        # joint, true identities
        asg = [dict(K="Ka", R="R"), dict(K="Kb"), dict(R="R", D=1), dict(K="Kb", D=1)]
        c, _ = joint_fit(ld, U.d, asg, dict(Ka=Ka0, Kb=Kb0, R=R0)); res["joint_true"] = dict(cells={k: list(map(float, v)) for k, v in c.items()}, nmse=test_nmse(ld, lt, c, U.d, asg))
        # forced wrong common principle: one K for f1, f2, f4
        asg_f = [dict(K="K", R="R"), dict(K="K"), dict(R="R", D=1), dict(K="K", D=1)]
        cf, _ = joint_fit(ld, U.d, asg_f, dict(K=K0, R=R0)); res["forced_tie"] = dict(cells={k: list(map(float, v)) for k, v in cf.items()}, nmse=test_nmse(ld, lt, cf, U.d, asg_f))
        # separate (no sharing at all): each function its own cells
        asg_s = [dict(K="K1", R="R1"), dict(K="K2"), dict(R="R3", D=1), dict(K="K4", D=1)]
        cs, _ = joint_fit(ld, U.d, asg_s, dict(K1=Ka0, R1=R0, K2=Kb0, R3=R0, K4=Kb0)); res["separate"] = dict(cells={k: list(map(float, v)) for k, v in cs.items()}, nmse=test_nmse(ld, lt, cs, U.d, asg_s))
        # LCN: tie hypothesis (from forced fit) -> per-function homogeneity -> untie (R6) -> joint refit
        est = per_function_K(ld, U.d, cf, asg_f, "K", [0, 1, 3]); P = sum(J for _, J in est.values()); mu = sum(J * x for x, J in est.values()) / P
        stat = sum(J * (x - mu) ** 2 for x, J in est.values()); fired = bool(stat > chi2.ppf(0.99, 2))
        if fired:
            # cluster by the largest gap of the per-function estimates (2 clusters)
            xs = sorted((x, i) for i, (x, J) in est.items()); gaps = [xs[k + 1][0] - xs[k][0] for k in range(len(xs) - 1)]; cut = int(np.argmax(gaps))
            g1 = {i for _, i in xs[:cut + 1]}; asg_l = [dict(asg_f[i]) for i in range(4)]
            for i in (0, 1, 3):
                asg_l[i]["K"] = "Ka_" if i in g1 else "Kb_"
            init = dict(R=cf["R"], Ka_=[np.mean([est[i][0] for i in g1])], Kb_=[np.mean([est[i][0] for i in (0, 1, 3) if i not in g1])])
            cl, _ = joint_fit(ld, U.d, asg_l, init); groups = sorted(sorted(g1)), sorted(sorted({0, 1, 3} - g1))
        else:
            cl, asg_l, groups = cf, asg_f, None
        res["lcn"] = dict(cells={k: list(map(float, v)) for k, v in cl.items()}, nmse=test_nmse(ld, lt, cl, U.d, asg_l), untie=fired, stat=float(stat),
                          groups=[list(map(int, g)) for g in groups] if groups else None, per_function={str(i): v for i, v in est.items()})
        for k, v in res.items():
            Rn = v["cells"].get("R") or v["cells"].get("R3"); v["R_err"] = [float(abs(a - b)) for a, b in zip(Rn, Rt)]
        out["deltas"][str(delta)] = dict(truth=dict(pa=U.pa, pb=U.pb, R=Rt.tolist(), d=U.d), res=res)
    return out


# ====================================================================== S4b identity
def s4b(trials=200, seed=988401):
    out = {}
    psi, v = 0.03 ** 2, 0.01 ** 2
    for scen in ("same", "coincidence", "common_driver"):
        dec = {f"{m}_C{C}": [] for m in ("value", "covar", "covar_int") for C in (1, 2, 3, 5)}
        for t in range(trials):
            r = np.random.default_rng([seed + t, 63, ("same", "coincidence", "common_driver").index(scen)]); th = r.uniform(0.6, 0.9)
            a = [th]; b = [th]
            for c in range(1, 5):
                da = r.normal(0, np.sqrt(psi)); a.append(th + da)
                b.append(th + da if scen in ("same", "common_driver") else th + r.normal(0, np.sqrt(psi)))
            ah = np.array(a) + r.normal(0, np.sqrt(v), 5); bh = np.array(b) + r.normal(0, np.sqrt(v), 5)
            # intervention context: do(a -> a + 0.05)
            shift = 0.05; b_after = b[0] + (shift if scen == "same" else 0.0)
            db = (b_after + r.normal(0, np.sqrt(v))) - bh[0]
            for C in (1, 2, 3, 5):
                dec[f"value_C{C}"].append(MS.value_logbf(ah[0], v, bh[0], v) > 0)
                cov = MS.covariation_logbf(ah[:C] - bh[:C], np.full(C, 2 * v), psi) if C >= 2 else MS.value_logbf(ah[0], v, bh[0], v)
                dec[f"covar_C{C}"].append(cov > 0)
                dec[f"covar_int_C{C}"].append(cov > 0 and MS.intervention_logbf(db, 2 * v, shift) > 0)
        out[scen] = {k: float(np.mean(x)) for k, x in dec.items()}
    return out


# ====================================================================== S4c lineage
def s4c(trials=200, seed=988601, n=4, T=64):
    out = {}
    for scen in ("disjoint", "overlap50", "shared_latent", "reused"):
        rec = {k: [] for k in ("naive", "id_lineage", "atom_lineage", "cov_intersection", "score_corr", "oracle_gls")}
        alarms = {k: [] for k in rec}
        for t in range(trials):
            r = np.random.default_rng([seed + t, 64, ("disjoint", "overlap50", "shared_latent", "reused").index(scen)]); p = r.uniform(0.3, 0.7)
            base = ar_series(r, 2 * n, T, p)
            if scen == "disjoint":
                xa, xb, atoms = base[:n], base[n:], ({*range(n)}, {*range(n, 2 * n)})
            elif scen == "overlap50":
                xa, xb, atoms = base[:n], base[n // 2:n // 2 + n], ({*range(n)}, {*range(n // 2, n // 2 + n)})
            elif scen == "shared_latent":           # two sensors of the SAME latent episodes; different sensor IDs
                xa = base[:n] + r.normal(0, 0.05, (n, T)); xb = base[:n] + r.normal(0, 0.05, (n, T)); atoms = ({*range(n)}, {*range(n)})
            else:                                   # B forwards A's estimate (reuse); B's ID differs
                xa = base[:n]; xb = None; atoms = ({*range(n)}, {*range(n)})
            pa, Ja = ar1(xa)
            if xb is None:
                pb, Jb = pa + r.normal(0, 1e-4), Ja
            else:
                pb, Jb = ar1(xb)
            va, vb = 1 / Ja, 1 / Jb; ests = [pa, pb]
            # per-time-step score contributions on a common index (only meaningful when the index is shared)
            def scores(x, ph):
                x0 = x[:, :-1]; x1 = x[:, 1:]; return ((x1 - ph * x0) * x0).reshape(-1)
            if scen in ("shared_latent", "reused"):
                rho = MS.score_corr(scores(xa, pa), scores(xb if xb is not None else xa, pb))
            elif scen == "overlap50":
                rho = MS.score_corr(scores(xa[n // 2:], pa), scores(xb[:n // 2], pb)) * 0.5   # shared half only
            else:
                rho = 0.0
            fused = {}
            fused["naive"] = MS.fuse_naive(ests, [va, vb])
            fused["id_lineage"] = MS.fuse_naive(ests, [va, vb])          # different learner IDs -> treated as independent
            C = MS.lineage_overlap_cov([va, vb], list(atoms)); fused["atom_lineage"] = MS.fuse_gls(ests, C + 1e-12 * np.eye(2)) if np.linalg.det(C) > 1e-20 else (ests[0], va)
            fused["cov_intersection"] = MS.fuse_ci(ests, [va, vb])
            Cs = np.array([[va, rho * np.sqrt(va * vb)], [rho * np.sqrt(va * vb), vb]]); fused["score_corr"] = MS.fuse_gls(ests, Cs + 1e-12 * np.eye(2)) if abs(rho) < 0.999 else (ests[0], va)
            true_c = {"disjoint": 0.0, "overlap50": 0.5, "shared_latent": 0.97, "reused": 1.0}[scen]
            Co = np.array([[va, true_c * np.sqrt(va * vb)], [true_c * np.sqrt(va * vb), vb]]); fused["oracle_gls"] = MS.fuse_gls(ests, Co + 1e-12 * np.eye(2)) if true_c < 0.999 else (ests[0], va)
            fresh = ar_series(r, n, T, p); pf, Jf = ar1(fresh)
            for k, (m, vv) in fused.items():
                rec[k].append(dict(cover=abs(m - p) <= 1.96 * np.sqrt(vv), width=float(np.sqrt(vv))))
                alarms[k].append(abs(pf - m) / np.sqrt(vv + 1 / Jf) > 2.576)      # tension test of an independent estimate at alpha 0.01
        out[scen] = {k: dict(coverage=float(np.mean([x["cover"] for x in v])), sd=float(np.mean([x["width"] for x in v])),
                             false_alarm=float(np.mean(alarms[k]))) for k, v in rec.items()}
    # e-value merging under heavy data reuse (5 learners sharing 80% of their data), true null
    errs = {"product": 0, "mean": 0, "lineage_grouped": 0}; trials_e = 400
    for t in range(trials_e):
        r = np.random.default_rng([seed + 5000 + t, 65]); p = r.uniform(0.5, 0.9); base = ar_series(r, 6, 64, p); les = []
        for k in range(5):
            x = np.concatenate([base[:4], base[4 + (k % 2):5 + (k % 2)]], 0); ph, J = ar1(x); tau = 0.05; v = 1 / J
            les.append(float(-0.5 * np.log((v + tau ** 2) / v) - (ph - p) ** 2 / (2 * (v + tau ** 2)) + (ph - p) ** 2 / (2 * v)))
        errs["product"] += int(sum(les) >= np.log(100)); errs["mean"] += int(MS.merge_e(les, [0] * 5) >= np.log(100))
        errs["lineage_grouped"] += int(MS.merge_e(les, [0, 0, 0, 0, 0]) >= np.log(100))
    out["e_merging_type1_alpha0.01"] = {k: v / trials_e for k, v in errs.items()}
    return out


# ====================================================================== S4d FLM vs parameter message vs FedAvg vs FKP
def leak_imp(theta, probes, chart="pole"):
    p = theta[0] if chart == "pole" else float(np.exp(-1.0 / max(theta[0], 1e-3)))
    return lfilter([1 - p], [1, -p], probes)


def receiver_fit(x, y, chart, prior_fn=None, init=None):
    """receiver learns y(t+1) = a y + c + k leak(x) from its own small data; returns (theta_hat, info, nll_fn)."""
    E, T = x.shape

    def nll(th):
        if chart == "pole" and not 0 < th[0] < 0.995:
            return 1e30
        if chart == "tau" and not 0.2 < th[0] < 200:
            return 1e30
        p = th[0] if chart == "pole" else np.exp(-1 / th[0]); z = lfilter([1 - p], [1, -p], x, axis=1)
        X = np.c_[np.ones(E * T), y[:, :-1].reshape(-1), z.reshape(-1)]; yy = y[:, 1:].reshape(-1)
        b = np.linalg.lstsq(X, yy, rcond=None)[0]; s = float(((yy - X @ b) ** 2).sum())
        v = 0.5 * len(yy) * np.log(s / len(yy))
        return v + (prior_fn(th) if prior_fn else 0.0)
    th0 = np.array(init if init is not None else ([0.8] if chart == "pole" else [4.5]))
    r = minimize(nll, th0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9)); th = r.x; h = 1e-4 * max(1, abs(th[0]))
    J = (nll(th + h) - 2 * nll(th) + nll(th - h)) / h ** 2
    return th, max(float(J), 1e-6), nll


def s4d(trials=100, seed=988801):
    out = {}
    probes = np.zeros(24); probes[0] = 1.0                                  # impulse probe (behaviour = impulse response)
    for cond in ("correct", "corrupted", "correlated_pair"):
        rec = {}
        for chart in ("pole", "tau"):
            for meth in ("own_only", "param_msg", "fedavg", "fkp", "flm"):
                rec[f"{chart}/{meth}"] = dict(err=[], cover=[], accept=[])
        for t in range(trials):
            r = np.random.default_rng([seed + t, 66, ("correct", "corrupted", "correlated_pair").index(cond)]); p = r.uniform(0.6, 0.9)
            def make(n):
                x = ar_series(r, n, 64, 0.8); z = lfilter([1 - p], [1, -p], x, axis=1); y = np.zeros((n, 65))
                for k in range(64):
                    y[:, k + 1] = 0.3 * y[:, k] + 1.0 * z[:, k] + r.normal(0, 0.15, n)
                return x, y
            xs, ys = make(8); ps, Js, _ = receiver_fit(xs, ys, "pole")       # sender (much data, pole chart)
            if cond == "corrupted":
                ps = np.array([min(ps[0] + 0.12, 0.97)])
            Vs = np.array([[1 / Js]])
            msg = MS.flm(lambda th, pr: leak_imp(th, pr, "pole"), ps, Vs, probes, s_align=0.0, lineage={"sender"})
            if cond == "correlated_pair":                                   # two senders, same data: naive product doubles information
                msg2 = dict(msg); msg2["S"] = msg["S"] / 2.0
            xr, yr = make(1)                                                  # receiver: 1 episode
            for chart in ("pole", "tau"):
                truth = p if chart == "pole" else -1 / np.log(p)
                th_own, J_own, nll = receiver_fit(xr, yr, chart)
                rec[f"{chart}/own_only"]["err"].append(abs(th_own[0] - truth)); rec[f"{chart}/own_only"]["cover"].append(abs(th_own[0] - truth) <= 1.96 / np.sqrt(J_own))
                # parameter message in the SENDER's chart, used as if it were the receiver's chart (no shared chart)
                pm = (ps[0], Js * (2 if cond == "correlated_pair" else 1))
                th, J, _ = receiver_fit(xr, yr, chart, prior_fn=lambda th: 0.5 * pm[1] * (th[0] - pm[0]) ** 2, init=th_own)
                rec[f"{chart}/param_msg"]["err"].append(abs(th[0] - truth)); rec[f"{chart}/param_msg"]["cover"].append(abs(th[0] - truth) <= 1.96 / np.sqrt(J))
                fa = 0.5 * (th_own[0] + ps[0]); rec[f"{chart}/fedavg"]["err"].append(abs(fa - truth)); rec[f"{chart}/fedavg"]["cover"].append(False)
                # FKP (HFC): behaviour distillation with fixed weight + HOLD/forward credit (accept if episode-split CV improves)
                g = (lambda th, pr: leak_imp(th, pr, chart)); lam = 1e3
                th_k, J_k, _ = receiver_fit(xr, yr, chart, prior_fn=lambda th: 0.5 * lam * float(np.sum((g(th, probes) - msg["mu"]) ** 2)), init=th_own)
                acc_k = _cv_accept(xr, yr, chart, th_k, th_own)
                thk = th_k if acc_k else th_own
                rec[f"{chart}/fkp"]["err"].append(abs(thk[0] - truth)); rec[f"{chart}/fkp"]["cover"].append(abs(thk[0] - truth) <= 1.96 / np.sqrt(J_k if acc_k else J_own)); rec[f"{chart}/fkp"]["accept"].append(acc_k)
                # FLM: pull-back with the receiver's own Jacobian (+ tension with own evidence; lineage dedupe for the pair)
                m_use = msg if cond != "correlated_pair" else msg2
                if cond == "correlated_pair":
                    m_use = msg                                             # lineage dedupe: identical lineage -> one message
                phi, Jm = MS.pullback(m_use, g, th_own)
                le = MS.tension_behaviour(g, th_own, np.array([[1 / J_own]]), m_use)
                acc = le < np.log(100)
                if acc:
                    th_f, J_f, _ = receiver_fit(xr, yr, chart, prior_fn=lambda th: 0.5 * Jm[0, 0] * (th[0] - phi[0]) ** 2, init=th_own)
                else:
                    th_f, J_f = th_own, J_own
                rec[f"{chart}/flm"]["err"].append(abs(th_f[0] - truth)); rec[f"{chart}/flm"]["cover"].append(abs(th_f[0] - truth) <= 1.96 / np.sqrt(J_f)); rec[f"{chart}/flm"]["accept"].append(acc)
        out[cond] = {k: dict(median_err=float(np.median(v["err"])), mean_log_err=float(np.mean(np.log(np.maximum(v["err"], 1e-6)))), coverage=float(np.mean(v["cover"])),
                             accept=float(np.mean(v["accept"])) if v["accept"] else None, log_err=[float(np.log(max(e, 1e-6))) for e in v["err"]]) for k, v in rec.items()}
    return out


def _cv_accept(x, y, chart, th_msg, th_own):
    """HFC-style HOLD -> forward credit: accept the message-informed value if it predicts the held-out half better."""
    E, T = x.shape; h = T // 2; tot = 0.0
    for tr, te in ((slice(0, h), slice(h, T)), (slice(h, T), slice(0, h))):
        for th, sg in ((th_msg, -1), (th_own, 1)):
            p = th[0] if chart == "pole" else np.exp(-1 / th[0]); z = lfilter([1 - p], [1, -p], x, axis=1)
            X = np.stack([np.ones((E, T)), y[:, :-1], z], 2); yy = y[:, 1:]
            b = np.linalg.lstsq(X[:, tr].reshape(-1, 3), yy[:, tr].reshape(-1), rcond=None)[0]; e = yy[:, te].reshape(-1) - X[:, te].reshape(-1, 3) @ b
            tot += sg * np.log(float(e @ e))
    return tot > 0


# ====================================================================== S4e Laplace message accuracy in a nonlinear composition
def s4e(trials=50, seed=988851):
    out = {}
    grid = np.linspace(0.3, 0.995, 1400)
    for p_true in (0.8, 0.95, 0.985):
        for n in (32, 64, 128, 256):
            kls, cov_l, cov_g = [], [], []
            for t in range(trials):
                r = np.random.default_rng([seed + t, 67, int(p_true * 1000), n]); x = ar_series(r, 1, n, 0.7)
                rho, th = 0.9, 0.5; c = np.cos(th)
                xr = lfilter(3 * (1 - rho) * np.array([1, -rho * c]), [1, -2 * rho * c, rho ** 2], x, axis=1)
                y = lfilter([1 - p_true], [1, -p_true], xr, axis=1) + r.normal(0, 0.05, x.shape)
                def ll(p):
                    z = lfilter([1 - p], [1, -p], xr, axis=1).reshape(-1); X = np.c_[np.ones(n), z]; b = np.linalg.lstsq(X, y.reshape(-1), rcond=None)[0]
                    s = float(((y.reshape(-1) - X @ b) ** 2).sum()); return -0.5 * n * np.log(s / n)
                L = np.array([ll(p) for p in grid]); L -= L.max(); post = np.exp(L); post /= np.trapezoid(post, grid)
                i = int(np.argmax(L)); ph = grid[i]; h = 1e-3
                J = -(ll(min(ph + h, 0.999)) - 2 * ll(ph) + ll(ph - h)) / h ** 2; J = max(J, 1e-6)
                lap = np.exp(-0.5 * J * (grid - ph) ** 2); lap /= np.trapezoid(lap, grid)
                m = (post > 1e-300) & (lap > 1e-300)
                kls.append(float(np.trapezoid(np.where(m, post * (np.log(np.maximum(post, 1e-300)) - np.log(np.maximum(lap, 1e-300))), 0), grid)))
                cov_l.append(abs(ph - p_true) <= 1.96 / np.sqrt(J))
                cdf = np.cumsum(post) * (grid[1] - grid[0]); lo, hi = grid[np.searchsorted(cdf, 0.025)], grid[min(np.searchsorted(cdf, 0.975), len(grid) - 1)]
                cov_g.append(lo <= p_true <= hi)
            out[f"p={p_true} n={n}"] = dict(kl_exact_vs_laplace_median=float(np.median(kls)), kl_p90=float(np.quantile(kls, 0.9)),
                                             coverage_laplace=float(np.mean(cov_l)), coverage_exact=float(np.mean(cov_g)))
    return out


def s4a2(root):
    """EXPLORATORY (D-11): minimal-relaxation search across cells starting from the forced (wrong) tie."""
    import itertools
    out = dict(root=root, deltas={})
    for delta in (0.0, 0.02, 0.05, 0.10):
        U = S4aUniverse(root, delta); L = Life(U, S4A_TASKS, root * 10 + int(delta * 100)); O, A, _ = L.collect(2, 0); Ot, At, _ = L.collect(8, 1)
        ld, lt = F.LifeData(O, A), F.LifeData(Ot, At); r = np.random.default_rng([root, 62, int(delta * 100)])
        Rt = np.array([U.rho, U.theta, U.rho * np.cos(U.theta)]); jit = lambda v: np.asarray(v) + r.normal(0, 0.01, len(v))
        R0 = jit(Rt); Ka0 = jit([U.pa]); Kb0 = jit([U.pb]); K0 = jit([(U.pa + U.pb) / 2])
        asg_f = [dict(K="K", R="R"), dict(K="K"), dict(R="R", D=1), dict(K="K", D=1)]
        cf, nll_f = joint_fit(ld, U.d, asg_f, dict(K=K0, R=R0)); n_tot = 4 * ld.n
        cands = [("keep", asg_f, cf, nll_f, 4)]
        for g1 in ({0}, {1}, {3}):                      # two-group partitions of K's users {f1, f2, f4}
            asg = [dict(asg_f[i]) for i in range(4)]
            for i in (0, 1, 3):
                asg[i]["K"] = "Ka_" if i in g1 else "Kb_"
            c, nl = joint_fit(ld, U.d, asg, dict(R=cf["R"], Ka_=cf["K"], Kb_=cf["K"])); cands.append((f"untie_K_{sorted(g1)}", asg, c, nl, 5))
        asg = [dict(K="K", R="R1"), dict(K="K"), dict(R="R3", D=1), dict(K="K", D=1)]
        c, nl = joint_fit(ld, U.d, asg, dict(K=cf["K"], R1=cf["R"], R3=cf["R"])); cands.append(("untie_R", asg, c, nl, 7))
        bic = [(-nl - 0.5 * k * np.log(n_tot), name, a, c) for name, a, c, nl, k in cands]
        best = max(bic, key=lambda t: t[0]); name, asg, c = best[1], best[2], best[3]
        Rn = c["R"] if "R" in c else c["R3"]
        out["deltas"][str(delta)] = dict(choice=name, bic={b[1]: float(b[0]) for b in bic}, R_err=[float(abs(a - b)) for a, b in zip(Rn, Rt)], nmse=test_nmse(ld, lt, c, U.d, asg),
                                         correct=(name == "keep") if delta == 0 else (name == "untie_K_[0]"))
    return out


def run(job):
    k = job["kind"]
    if k == "s4a2":
        return dict(id=job["id"], arm="s4a2", **s4a2(job["root"]))
    if k == "s4a":
        return dict(id=job["id"], arm="s4a", **s4a(job["root"]))
    return dict(id=job["id"], arm=k, root=job["root"], result={"s4b": s4b, "s4c": s4c, "s4d": s4d, "s4e": s4e}[k]())


def jobs():
    out = [dict(id=f"s4a_{r}", root=r, kind="s4a", cap_s=300) for r in range(988301, 988401)]
    out += [dict(id=k, root=r, kind=k, cap_s=900) for k, r in (("s4b", 988401), ("s4c", 988601), ("s4d", 988801), ("s4e", 988851))]
    out += [dict(id=f"s4a2_{r}", root=r, kind="s4a2", cap_s=300) for r in range(988301, 988401)]
    return out
