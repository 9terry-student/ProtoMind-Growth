import sys, time
import numpy as np

t_start = time.process_time()
SOW1 = [(1.0, 0.0), (1.0, 0.35), (1.0, -0.35), (1.25, 0.0), (0.8, 0.0), (1.25, 0.35)]
ZS = 0.5
FIXPT = [(g, ZS * (1 - g)) for g in (1.0, 1.25, 0.8, 1.1, 0.9, 1.4)]
TRANS_COMM = [(1.0, 0.0), (1.0, 0.35), (1.0, -0.35), (1.0, 0.7), (1.0, -0.7), (1.0, 0.0)]


def rot(seed):
    r = np.random.default_rng(seed)
    q, rr = np.linalg.qr(r.standard_normal((10, 10)))
    return q * np.sign(np.diag(rr))[None, :]


def features(s, kind):
    if kind == "sow1":
        return (s + .25 * np.tanh(s), np.sinh(.45 * np.clip(s, -4.5, 4.5)), .5 * np.cos(.7 * s), .4 * s / np.sqrt(1 + s * s))
    if kind == "linear":
        return (1.25 * s, .45 * s, 0 * s, .4 * s)
    if kind == "wiggle":
        y = s + 0.03 * np.sin(2 * np.pi * s / 0.35)
        return (y, 0 * s, 0 * s, 0 * s)


def echo_of(a):
    ang = 1.1 * a + .3
    return np.stack([np.cos(ang), np.sin(ang)], -1)


def render(R, s, nu, ec, noise, kind, echo_state):
    g1, g2, g3, g4 = features(s, kind)
    if kind == "wiggle":
        return np.stack([g1] + [0 * s] * 9, -1) @ R.T + noise
    raw = np.stack([g1 + .25 * nu[..., 2] + echo_state * ec[..., 0], g2 - .2 * nu[..., 0], g3 + .25 * ec[..., 0],
                    g4 + .25 * nu[..., 3], nu[..., 0], nu[..., 1], nu[..., 2], nu[..., 3], ec[..., 0], ec[..., 1]], -1)
    return raw @ R.T + noise


def simulate(rng, R, gens, n, T, kind="sow1", sigma=0.01, echo_state=0.0):
    a = rng.integers(0, 6, (n, T))
    s = np.empty((n, T + 1)); s[:, 0] = rng.uniform(-.65, .65, n)
    g = np.array([q[0] for q in gens]); d = np.array([q[1] for q in gens])
    for t in range(T):
        s[:, t + 1] = g[a[:, t]] * s[:, t] + d[a[:, t]]
    nu = np.empty((n, T + 1, 4)); ph = rng.uniform(0, 2 * np.pi, n); rad = rng.uniform(.6, 1.4, n)
    nu[:, 0, 0], nu[:, 0, 1] = rad * np.cos(ph), rad * np.sin(ph)
    nu[:, 0, 2] = rng.normal(size=n); nu[:, 0, 3] = rng.normal(size=n)
    c, sn = np.cos(.73), np.sin(.73)
    for t in range(T):
        nu[:, t + 1, 0] = c * nu[:, t, 0] - sn * nu[:, t, 1]
        nu[:, t + 1, 1] = sn * nu[:, t, 0] + c * nu[:, t, 1]
        nu[:, t + 1, 2] = nu[:, t, 2]
        nu[:, t + 1, 3] = .6 * nu[:, t, 3] + .8 * rng.normal(size=n)
    aprev = np.column_stack([rng.integers(0, 6, n), a])
    ec = echo_of(aprev)
    noise = rng.normal(0, sigma, (n, T + 1, 10))
    x = render(R, s, nu, ec, noise, kind, echo_state)
    return dict(x=x, s=s, a=a, nu=nu, ec=ec, noise=noise, aprev=aprev, kind=kind, echo_state=echo_state, R=R)


class Linear:
    def fit(self, x): self.mu, self.sd = x.mean(0), x.std(0); return self
    def __call__(self, x): return (x - self.mu) / self.sd


class RBF:
    def fit(self, x, rng):
        self.mu, self.sd = x.mean(0), x.std(0); xs = (x - self.mu) / self.sd
        self.L = xs[rng.choice(len(xs), 40, replace=False)]
        d = np.sqrt(((xs[:300, None] - xs[None, :300]) ** 2).sum(-1)); med = np.median(d[d > 0])
        self.bw = [med * m for m in (.5, 1., 2.)]
        f = self.raw(x); self.fm, self.fs = f.mean(0), f.std(0) + 1e-12; return self
    def raw(self, x):
        xs = (x - self.mu) / self.sd; d2 = ((xs[:, None] - self.L[None]) ** 2).sum(-1)
        return np.concatenate([xs] + [np.exp(-d2 / (2 * b * b)) for b in self.bw], 1)
    def __call__(self, x): return (self.raw(x) - self.fm) / self.fs


class Spline1D:
    def __init__(self, readout, n_int): self.ro, self.k = readout, n_int
    def fit(self, x):
        y = x @ self.ro; lo, hi = np.quantile(y, [0.0, 1.0]); self.lo, self.hi = lo, hi
        self.t = np.r_[[lo] * 4, np.linspace(lo, hi, self.k + 2)[1:-1], [hi] * 4]; return self
    def __call__(self, x):
        from scipy.interpolate import BSpline
        y = np.clip(x @ self.ro, self.lo, self.hi)
        nb = len(self.t) - 4
        return np.column_stack([BSpline(self.t, np.eye(nb)[i], 3)(y) for i in range(nb)])


def lin_paths(gens, a):
    g = np.array([q[0] for q in gens]); d = np.array([q[1] for q in gens])
    n, T = a.shape
    G = np.ones((n, T + 1)); D = np.zeros((n, T + 1))
    for t in range(T):
        G[:, t + 1] = g[a[:, t]] * G[:, t]; D[:, t + 1] = g[a[:, t]] * D[:, t] + d[a[:, t]]
    return G, D


def recalibrate(data, gens, psi, lam, use_E=True):
    n, T1, _ = data["x"].shape
    G, D = lin_paths(gens, data["a"])
    F = psi(data["x"].reshape(-1, 10)).reshape(n, T1, -1)[:, 1:]
    G, D = G[:, 1:], D[:, 1:]
    E = np.eye(6)[data["a"]]
    Xs, Us, ys = [], [], []
    for e in range(n):
        g = G[e][:, None]; P = np.eye(T1 - 1) - g @ g.T / (g.T @ g)
        U = np.column_stack([np.ones(T1 - 1)] + ([E[e]] if use_E else []))
        Xs.append(P @ F[e]); Us.append(P @ U); ys.append(P @ D[e])
    X, U, y = np.vstack(Xs), np.vstack(Us), np.concatenate(ys)
    uu, ss, _ = np.linalg.svd(U, full_matrices=False); Q = uu[:, ss > ss[0] * 1e-10]
    Xr, yr = X - Q @ (Q.T @ X), y - Q @ (Q.T @ y)
    w = np.linalg.solve(Xr.T @ Xr + lam * len(yr) * np.eye(X.shape[1]), Xr.T @ yr)
    c = np.linalg.lstsq(U, y - X @ w, rcond=None)[0]
    beta = c[1:] if use_E else np.zeros(6)
    sv = np.linalg.svd(Xr, compute_uv=False)
    return w, beta, dict(loss=float(np.sum((yr - Xr @ w) ** 2)), smin_rel=float(sv[-1] / sv[0]))


def evaluate(data, psi, w, beta):
    n, T1, _ = data["x"].shape
    z = data["s"][:, 1:].ravel()
    m = (psi(data["x"].reshape(-1, 10)) @ w).reshape(n, T1)[:, 1:]
    mb = m + beta[data["a"]]
    out = {}
    for name, v in (("m", m.ravel()), ("m+beta", mb.ravel())):
        A = np.column_stack([v, np.ones_like(v)]); coef = np.linalg.lstsq(A, z, rcond=None)[0]
        r = z - A @ coef
        out[name] = dict(R2=1 - r.var() / z.var(), slope_z_on_m=coef[0], rmse=np.sqrt(np.mean(r ** 2)))
    sd = []
    s, nu, noise = data["s"][:, 1:], data["nu"][:, 1:], data["noise"][:, 1:]
    ms = []
    for act in range(6):
        ec = np.broadcast_to(echo_of(np.array(act)), s.shape + (2,))
        xx = render(data["R"], s, nu, ec, noise, data["kind"], data["echo_state"])
        ms.append(psi(xx.reshape(-1, 10)) @ w)
    ms = np.array(ms)
    slope = out["m"]["slope_z_on_m"]
    out["echo_sd_in_z_units"] = float(np.mean(ms.std(0)) * abs(slope))
    resid = slope * m.ravel() - z
    out["corr(m_err,nu2)"] = float(np.corrcoef(resid - resid.mean(), nu[..., 2].ravel())[0, 1])
    return out


def fmt(o):
    return (f"R2(m)={o['m']['R2']:.4f} slope={o['m']['slope_z_on_m']:.3f} rmse(m)={o['m']['rmse']:.4f} | "
            f"R2(m+b)={o['m+beta']['R2']:.4f} rmse(m+b)={o['m+beta']['rmse']:.4f} | echoSD={o['echo_sd_in_z_units']:.4f} "
            f"corr(err,nu2)={o['corr(m_err,nu2)']:+.3f}")


def run(label, gens, kind, psi_kind, n_train, lam, use_E, seed, sigma=0.01, echo_state=0.0, R_seed=2309011):
    rng = np.random.default_rng(seed)
    R = rot(R_seed)
    tr = simulate(rng, R, gens, n_train, 5, kind, sigma, echo_state)
    te = simulate(rng, R, gens, 2000, 5, kind, sigma, echo_state)
    xs = tr["x"].reshape(-1, 10)
    if psi_kind == "linear":
        psi = Linear().fit(xs)
    elif psi_kind == "rbf":
        psi = RBF().fit(xs, rng)
    else:
        old = simulate(rng, rot(2309012), gens, 1000, 5, kind, sigma, echo_state)
        xo = np.column_stack([old["x"].reshape(-1, 10), np.ones(old["x"][..., 0].size)])
        ro = np.linalg.lstsq(xo, old["s"].ravel(), rcond=None)[0][:10]
        if psi_kind.startswith("spline_same_sensor"):
            ro_use = ro; R = rot(2309012)
            tr = simulate(rng, R, gens, n_train, 5, kind, sigma, echo_state)
            te = simulate(rng, R, gens, 2000, 5, kind, sigma, echo_state)
        else:
            ro_use = ro
        psi = Spline1D(ro_use, int(psi_kind.split(":")[1]) if ":" in psi_kind else 8).fit(tr["x"].reshape(-1, 10))
    w, beta, info = recalibrate(tr, gens, psi, lam, use_E)
    ev = evaluate(te, psi, w, beta)
    print(f"{label:58s} N={n_train:5d} lam={lam:.0e} E={int(use_E)} smin/smax={info['smin_rel']:.1e} | {fmt(ev)}")
    return ev


if __name__ == "__main__" and sys.argv[1:] == ["extra"]:
    S = 2309101
    TRANS_INC = [(1.0, 0.0), (1.0, 0.35), (1.0, -0.35), (1.0, 0.35 * 2 ** .5), (1.0, -0.2), (1.0, 0.55)]
    run("old readout, NEW rotation, spline8", SOW1, "sow1", "spline:8", 1000, 1e-6, True, S)
    run("old readout, SAME rotation, spline8", SOW1, "sow1", "spline_same_sensor:8", 1000, 1e-6, True, S)
    for sig in (0.01, 0.08):
        for useE in (True, False):
            run(f"translation world, sow1 sensor, linear Psi, sigma={sig}", TRANS_INC, "sow1", "linear", 1000, 1e-6, useE, S, sigma=sig)
    print(f"cpu_s={time.process_time()-t_start:.1f}")
    sys.exit()

if __name__ == "__main__":
    S = 2309101
    print("== (a) identifiability: SOW-1 generators vs commuting scalings with common fixed point z*=0.5 ==")
    for N in (108, 1000):
        run("SOW-1 gens, linear Psi, sow1 sensor", SOW1, "sow1", "linear", N, 1e-6, True, S)
        run("common-fixed-point gens, linear Psi, linear sensor", FIXPT, "linear", "linear", N, 1e-6, True, S)
    print("== (b) echo: E vs no E, echo leaking into state channel g1 (amp 0.25) ==")
    for useE in (True, False):
        for lam in (1e-6, 1e-2):
            run("SOW-1, linear sensor, linear Psi, echo_state=0.25", SOW1, "linear", "linear", 1000, lam, useE, S, echo_state=0.25)
    for useE in (True, False):
        run("SOW-1, linear sensor, RBF Psi, echo_state=0.25", SOW1, "linear", "rbf", 1000, 1e-4, useE, S, echo_state=0.25)
        run("SOW-1, sow1 sensor, RBF Psi, echo_state=0", SOW1, "sow1", "rbf", 1000, 1e-4, useE, S)
    print("== misspecification: nonlinear sow1 sensor with linear Psi, sigma 0.01 / 0.08 ==")
    for sig in (0.01, 0.08):
        for N in (108, 1000):
            run(f"SOW-1 gens, sow1 sensor, linear Psi, sigma={sig}", SOW1, "sow1", "linear", N, 1e-6, True, S, sigma=sig)
            run(f"SOW-1 gens, sow1 sensor, RBF Psi, sigma={sig}", SOW1, "sow1", "rbf", N, 1e-4, True, S, sigma=sig)
    print("== 1-D spline on old scalar readout ==")
    run("old readout, NEW rotation (sensor changed), spline8", SOW1, "sow1", "spline:8", 1000, 1e-6, True, S)
    run("old readout, SAME rotation, spline8", SOW1, "sow1", "spline_same_sensor:8", 1000, 1e-6, True, S)
    print("== periodic gauge: sensor y=z+0.03 sin(2 pi z/0.35), 1-D spline (40 knots) on oracle y ==")
    for gl, gens in (("commensurate translations", TRANS_COMM), ("SOW-1 gens", SOW1)):
        for N in (1000, 4000):
            rng = np.random.default_rng(S + 7)
            R = np.eye(10)
            tr = simulate(rng, R, gens, N, 5, "wiggle", 0.0); te = simulate(rng, R, gens, 2000, 5, "wiggle", 0.0)
            psi = Spline1D(np.eye(10)[0], 40).fit(tr["x"].reshape(-1, 10))
            w, beta, info = recalibrate(tr, gens, psi, 1e-9, True)
            mm = (psi(te["x"].reshape(-1, 10)) @ w).reshape(2000, 6)[:, 1:] + beta[te["a"]]
            z = te["s"][:, 1:]
            G, D = lin_paths(gens, te["a"]); G = G[:, 1:]
            err = []
            for e in range(2000):
                g = G[e]; P = np.eye(5) - np.outer(g, g) / (g @ g); err.append(P @ (mm[e] - z[e]))
            err = np.concatenate(err)
            r = mm.ravel() - z.ravel(); r -= r.mean()
            yz = te["x"][:, 1:, 0].ravel() - z.ravel()
            print(f"{gl:28s} N={N:5d} train_loss={info['loss']:.2e} heldout projected rmse={np.sqrt(np.mean(err**2)):.4f} "
                  f"abs rmse(m-z)={np.sqrt(np.mean(r**2)):.4f} corr(m-z, wiggle)={np.corrcoef(r, yz)[0,1]:+.3f} smin/smax={info['smin_rel']:.1e}")
    print(f"cpu_s={time.process_time()-t_start:.1f}")
