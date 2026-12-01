"""NOUS-LCN-0 fitting layer (CORE; never imports world / evaluator code).

Target model of one function g_j (one observed channel j):
    y_j(t+1) = a_j y_j(t) + c_j + sum_f k_f * col_f(t; theta_cells) + e,   e ~ N(0, s2)
eta_j = (a_j, c_j, k_f, s2) are function-local nuisance parameters, profiled out in closed form (OLS), so every structure
has a concentrated log-likelihood  l_j(theta) = -(n/2) log(SSE_j(theta) / n).
Columns are built from CELLS: an LTI word (product of factor cells, RKL-3 factor algebra re-used as ONE cell family:
delay / pole / pair / zero / zpair) applied to a source channel, or a selection-state (latch) cell whose gate is a delayed
action indicator and whose source is an LTI word.

Free-fibre proposer (no knowledge): FIR with a TC kernel prior (closed-form evidence) chooses the source and the delay onset;
Steiglitz-McBride iterations give rational (B, A) candidates; the roots are factorised into cells and refined on the data
(Nelder-Mead on the concentrated likelihood). Laplace evidence ranks structures.
Provenance: EXTERNAL_RESEARCH_AGENT computational tool (cell TYPES are HUMAN_SPECIFIED_PRIOR, as in RKL-3)."""
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import minimize
from rkl3.algebra import word_poly, factorise, NPAR, WIDTH

TYPES = ("delay", "pole", "pair", "zero", "zpair")
STABLE = 0.995
TAU_ALT = {"pole": (0.05,), "pair": (0.03, 0.08), "zero": (0.08,), "zpair": (0.05, 0.1)}   # tension alternative scale


def stable(t, v):
    if t == "pole":
        return abs(v[0]) < STABLE
    if t == "pair":
        return 0.0 < v[0] < STABLE and 0.0 < v[1] < np.pi
    if t == "zero":
        return abs(v[0]) < 1.5
    if t == "zpair":
        return 0.0 < v[0] < 1.5 and 0.0 < v[1] < np.pi
    return v[0] >= 0


def lag(x, k):
    if k <= 0:
        return x
    out = np.zeros_like(x)
    if k < x.shape[1]:
        out[:, k:] = x[:, :x.shape[1] - k]
    return out


class LifeData:
    """episodes O (E, T+1, d), actions A (E, T): inputs at t = O[:, t], targets = O[:, t+1]."""
    def __init__(self, O, A, n_src=3, m=3):
        self.X = np.asarray(O[:, :-1], float); self.Yn = np.asarray(O[:, 1:], float); self.A = np.asarray(A)
        self.E, self.T = self.A.shape; self.n = self.E * self.T; self.n_src, self.m = n_src, m; self._c = {}

    def src(self, s):
        return self.X[:, :, s]

    def y(self, j):
        return self.Yn[:, :, j].reshape(-1)

    def base(self, j):
        return np.c_[np.ones(self.n), self.X[:, :, j].reshape(-1)]

    def lti(self, factors, s):
        k = ("lti", s, tuple(factors))
        v = self._c.get(k)
        if v is None:
            if not factors:
                v = self.src(s)
            else:
                num, den = word_poly(factors); v = lfilter(num, den, self.src(s), axis=1)
            if len(self._c) > 20000:
                self._c.clear()
            self._c[k] = v
        return v

    def gate(self, g, d):
        k = ("gate", g, d)
        v = self._c.get(k)
        if v is None:
            v = lag((self.A == g).astype(float), d); self._c[k] = v
        return v

    def latch(self, factors, s, g, d):
        k = ("latch", s, tuple(factors), g, d)
        v = self._c.get(k)
        if v is None:
            v = latch_run(self.lti(factors, s), self.gate(g, d)); self._c[k] = v
        return v


def latch_run(src, gate):
    out = np.zeros_like(src); m = np.zeros(src.shape[0])
    for t in range(src.shape[1]):
        m = np.where(gate[:, t] > 0.5, src[:, t], m); out[:, t] = m
    return out


def sse_cols(D, y, cols):
    """SSE of y on [D, cols] (OLS)."""
    if cols:
        C = np.stack([c.reshape(-1) for c in cols], 1)
        if not np.all(np.isfinite(C)):
            return 1e300
        M = np.c_[D, C]
    else:
        M = D
    beta, *_ = np.linalg.lstsq(M, y, rcond=None); r = y - M @ beta
    return float(r @ r)


def loglik(sse, n):
    return -0.5 * n * np.log(max(sse, 1e-300) / n)


# ============================================================ FIR with TC kernel prior (free fibre, closed-form evidence)
def _tc_chol(L, lam):
    i = np.arange(L); K = lam ** np.maximum.outer(i, i); return np.linalg.cholesky(K + 1e-10 * np.eye(L))


_TC = {}


def fir_evidence(ld, j, s, L=64, lams=(0.85, 0.92, 0.96, 0.98), cs=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """log evidence (s2 profiled) of y_j = base + FIR_L(x_s) w + e, w ~ N(0, s2 c K_TC(lam)); returns (logev, h, a_hat, c_hat)."""
    x = ld.src(s); y = ld.y(j); D = ld.base(j); n = ld.n
    P = np.zeros((ld.E, ld.T, L))
    for k in range(L):
        P[:, k:, k] = x[:, :ld.T - k]
    Phi = P.reshape(n, L); sd = Phi[:, 0].std() + 1e-12; Phi = Phi / sd
    Q, _ = np.linalg.qr(D); yt = y - Q @ (Q.T @ y); Pt = Phi - Q @ (Q.T @ Phi); m = n - D.shape[1]
    best = None
    for lam in lams:
        R = _TC.get((L, lam))
        if R is None:
            R = _tc_chol(L, lam); _TC[(L, lam)] = R
        G = Pt @ R; S = G.T @ G; ev, V = np.linalg.eigh(S); ev = np.maximum(ev, 0); q = V.T @ (G.T @ yt); yy = float(yt @ yt)
        for c in cs:
            quad = yy - float(np.sum(c * q ** 2 / (1 + c * ev)))
            le = -0.5 * m * np.log(max(quad, 1e-300) / m) - 0.5 * float(np.sum(np.log1p(c * ev)))
            if best is None or le > best[0]:
                wv = R @ (V @ (c * q / (1 + c * ev))); best = (le, wv / sd, lam, c)
    le, h = best[0], best[1]
    beta = np.linalg.lstsq(D, y - Phi * sd @ h, rcond=None)[0]
    return le, h, float(beta[1]), float(beta[0])


def base_evidence(ld, j):
    y = ld.y(j); D = ld.base(j); return loglik(sse_cols(D, y, []), ld.n)


# ============================================================ Steiglitz-McBride rational candidates
def _stabilise(a):
    if len(a) <= 1:
        return a
    r = np.roots(a); bad = np.abs(r) >= STABLE
    if bad.any():
        r[bad] = 0.98 * r[bad] / np.abs(r[bad]); a = np.real(np.poly(r))
    return a


def sm_fit(u, w, na, nb, iters=6):
    """w = B(q)/A(q) u (per-episode lags, zero initial conditions). Returns (b, a) with a[0] = 1."""
    a = np.array([1.0]); b = None
    for _ in range(iters):
        uf = lfilter([1.0], a, u, axis=1); wf = lfilter([1.0], a, w, axis=1)
        cols = [-lag(wf, i).reshape(-1) for i in range(1, na + 1)] + [lag(uf, i).reshape(-1) for i in range(nb + 1)]
        Phi = np.stack(cols, 1); th = np.linalg.lstsq(Phi, wf.reshape(-1), rcond=None)[0]
        a_new = _stabilise(np.r_[1.0, th[:na]]); b = th[na:]
        if np.allclose(a_new, a, atol=1e-6) and len(a_new) == len(a):
            a = a_new; break
        a = a_new
    return b, a


def canon_variants(factors):
    """variants of a factor list: near-real pairs -> two real poles; near-equal factors tied (same value); pole-zero
    cancellations removed. Returns list of factor lists (the original first)."""
    out = [list(factors)]
    fs = list(factors)
    # near-real complex pair -> two equal real poles (double pole), or two real poles at the real parts
    v = []
    for f in fs:
        if f[0] == "pair" and f[2] < 0.2:
            v.append([("pole", f[1] * np.cos(f[2]))] * 2)
        else:
            v.append([f])
    if any(len(x) == 2 for x in v):
        out.append([g for x in v for g in x])
    # pole-zero cancellation
    for base in list(out):
        poles = [i for i, f in enumerate(base) if f[0] == "pole"]; zeros = [i for i, f in enumerate(base) if f[0] == "zero"]
        drop = set()
        for i in poles:
            for k in zeros:
                if k not in drop and i not in drop and abs(base[i][1] - base[k][1]) < 0.04:
                    drop |= {i, k}
        if drop:
            out.append([f for i, f in enumerate(base) if i not in drop])
    # tie near-equal same-type factors (multiplicity)
    res = []
    for base in out:
        res.append(base); tied = tie_equal(base)
        if tied != base:
            res.append(tied)
    seen, uniq = set(), []
    for r in res:
        k = tuple(sorted((f[0],) + tuple(round(float(x), 3) for x in f[1:]) for f in r))
        if k not in seen:
            seen.add(k); uniq.append(r)
    return uniq


def tie_equal(fs, tol={"pole": 0.06, "zero": 0.08, "pair": 0.06, "zpair": 0.08}):
    out = []; used = [False] * len(fs)
    for i, f in enumerate(fs):
        if used[i]:
            continue
        grp = [f]; used[i] = True
        if f[0] != "delay":
            for k in range(i + 1, len(fs)):
                g = fs[k]
                if not used[k] and g[0] == f[0] and all(abs(a - b) < tol[f[0]] for a, b in zip(f[1:], g[1:])):
                    grp.append(g); used[k] = True
        mean = tuple(float(np.mean([g[q] for g in grp])) for q in range(1, len(f)))
        out += [(f[0],) + mean] * len(grp)
    return out


# ============================================================ grouped parameter vectors ("cells" inside one word)
def groups_of(fs):
    """unique factor values (a group = one cell, multiplicity = count). Delays are grouped too."""
    g = {}
    for f in fs:
        g.setdefault(f, 0); g[f] += 1
    return [(f, m) for f, m in g.items()]


def expand(groups):
    out = []
    for f, m in groups:
        out += [f] * m
    return out


def refine_groups(colfn, D, y, groups, prior=None, maxfev=200, free=None):
    """MAP of continuous group values: minimise (n/2) log SSE + prior penalty. colfn(factors) -> column.
    prior: dict index -> (mu, prec_matrix). free: indices to refine (default all continuous)."""
    n = len(y); idx = [i for i, (f, m) in enumerate(groups) if f[0] != "delay" and (free is None or i in free)]
    if not idx:
        s = sse_cols(D, y, [colfn(expand(groups))]); return groups, s
    th0 = np.concatenate([np.array(groups[i][0][1:], float) for i in idx])

    def put(th):
        gs = list(groups); k = 0
        for i in idx:
            t = gs[i][0][0]; p = NPAR[t]; gs[i] = ((t,) + tuple(float(v) for v in th[k:k + p]), gs[i][1]); k += p
        return gs

    def obj(th):
        gs = put(th)
        if not all(stable(f[0], f[1:]) for f, _ in gs):
            return 1e30
        s = sse_cols(D, y, [colfn(expand(gs))]); v = 0.5 * n * np.log(max(s, 1e-300) / n)
        if prior:
            k = 0
            for i in idx:
                p = NPAR[groups[i][0][0]]
                if i in prior:
                    mu, P = prior[i]; d = th[k:k + p] - mu; v += 0.5 * float(d @ P @ d)
                k += p
        return v
    f0 = obj(th0)
    res = minimize(obj, th0, method="Nelder-Mead", options=dict(maxfev=maxfev, xatol=1e-5, fatol=1e-6))
    th = res.x if res.fun < f0 else th0
    gs = put(th); return gs, sse_cols(D, y, [colfn(expand(gs))])


def info_groups(colfn, D, y, groups, idx=None, h=None):
    """observed information (negative Hessian of the concentrated log-likelihood) w.r.t. continuous group values."""
    n = len(y); idx = [i for i, (f, m) in enumerate(groups) if f[0] != "delay"] if idx is None else idx
    if not idx:
        return idx, np.zeros((0, 0))
    th0 = np.concatenate([np.array(groups[i][0][1:], float) for i in idx]); k = len(th0)
    steps = np.full(k, 2e-3) if h is None else h

    def ll(th):
        gs = list(groups); q = 0
        for i in idx:
            t = gs[i][0][0]; p = NPAR[t]; gs[i] = ((t,) + tuple(float(v) for v in th[q:q + p]), gs[i][1]); q += p
        if not all(stable(f[0], f[1:]) for f, _ in gs):
            return np.nan
        return -0.5 * n * np.log(max(sse_cols(D, y, [colfn(expand(gs))]), 1e-300) / n)
    f0 = ll(th0); H = np.zeros((k, k))
    for a in range(k):
        ea = np.zeros(k); ea[a] = steps[a]
        H[a, a] = (ll(th0 + ea) - 2 * f0 + ll(th0 - ea)) / steps[a] ** 2
        for b in range(a + 1, k):
            eb = np.zeros(k); eb[b] = steps[b]
            H[a, b] = H[b, a] = (ll(th0 + ea + eb) - ll(th0 + ea - eb) - ll(th0 - ea + eb) + ll(th0 - ea - eb)) / (4 * steps[a] * steps[b])
    J = -H
    if not np.all(np.isfinite(J)):
        J = np.eye(k) * 1e-6
    w, V = np.linalg.eigh(0.5 * (J + J.T)); J = (V * np.maximum(w, 1e-6)) @ V.T
    return idx, J


def laplace_occam(J, prior_logpdf_at, prior_prec=None):
    """log prior(theta_hat) + (k/2) log 2pi - 1/2 log det(J + Lambda)."""
    k = J.shape[0]
    if k == 0:
        return prior_logpdf_at
    M = J + (prior_prec if prior_prec is not None else 0.0)
    sign, ld = np.linalg.slogdet(M)
    return prior_logpdf_at + 0.5 * k * np.log(2 * np.pi) - 0.5 * (ld if sign > 0 else 50.0)


def uniform_logp(t):
    return -float(np.sum(np.log(WIDTH[t])))


# ============================================================ free-fibre LTI proposer
def propose_lti(ld, j, L=64, n_keep=3, src=None):
    """free (knowledge-free) structure proposals for target j: list of dict(src, factors, sse). The best source by FIR
    evidence (and any source within 10 nats) is factorised."""
    y = ld.y(j); D = ld.base(j); n = ld.n
    evs = []
    for s in (range(ld.n_src) if src is None else [src]):
        le, h, ah, ch = fir_evidence(ld, j, s, L)
        evs.append((le, s, h, ah, ch))
    evs.sort(key=lambda t: -t[0]); out = []
    for le, s, h, ah, ch in evs:
        if le < evs[0][0] - 10:
            continue
        x = ld.src(s); w = (y - ah * D[:, 1] - ch).reshape(ld.E, ld.T)
        mx = np.max(np.abs(h)); on = int(np.argmax(np.abs(h) > 0.15 * mx)) if mx > 0 else 0
        cands = []
        for d in range(max(0, on - 3), on + 2):
            u = lag(x, d)
            for na in range(1, 7):
                for nb in range(0, min(na, 3) + 1):
                    try:
                        b, a = sm_fit(u, w, na, nb)
                    except np.linalg.LinAlgError:
                        continue
                    c = lfilter(b, a, u, axis=1)
                    if not np.all(np.isfinite(c)):
                        continue
                    s_ = sse_cols(D, y, [c]); bic = 0.5 * n * np.log(s_ / n) + 0.5 * (na + nb) * np.log(n) + np.log(L)
                    cands.append((bic, d, b, a))
        cands.sort(key=lambda t: t[0])
        for bic, d, b, a in cands[:n_keep]:
            bd = {d + i: float(v) for i, v in enumerate(b) if abs(v) > 1e-12}
            fs = factorise(bd, tuple(float(v) for v in -a[1:]))
            fs = [f for f in fs if f[0] == "delay" or stable(f[0], f[1:])]
            out.append(dict(src=s, factors=fs, fir_ev=le, sm_bic=bic))
    return out


def propose_gates(ld, j, srcs=None, dmax=48, top=4):
    """latch gate screen: latch(x_s, delayed press of action g) for every (s, g, d); returns top (sse, s, g, d)."""
    y = ld.y(j); D = ld.base(j); res = []
    for s in (range(ld.n_src) if srcs is None else srcs):
        for g in range(ld.m):
            for d in range(0, dmax):
                res.append((sse_cols(D, y, [ld.latch((), s, g, d)]), s, g, d))
    res.sort(key=lambda t: t[0]); return res[:top]


def latch_source_fir(ld, j, s, g, d, L=24):
    """with the gate fixed the latch is linear in its source: latch(Hx) = sum_k h_k latch(x(.-k)). TC-ridge FIR -> h."""
    y = ld.y(j); D = ld.base(j); gt = ld.gate(g, d); x = ld.src(s)
    Phi = np.stack([latch_run(lag(x, k), gt).reshape(-1) for k in range(L)], 1); sd = Phi[:, 0].std() + 1e-12; Phi = Phi / sd
    Q, _ = np.linalg.qr(D); yt = y - Q @ (Q.T @ y); Pt = Phi - Q @ (Q.T @ Phi); best = None
    for lam in (0.7, 0.85, 0.92):
        R = _tc_chol(L, lam); G = Pt @ R; ev, V = np.linalg.eigh(G.T @ G); ev = np.maximum(ev, 0); q = V.T @ (G.T @ yt)
        for c in (0.1, 1.0, 10.0, 100.0):
            quad = float(yt @ yt) - float(np.sum(c * q ** 2 / (1 + c * ev))); m = len(y) - 2
            le = -0.5 * m * np.log(max(quad, 1e-300) / m) - 0.5 * float(np.sum(np.log1p(c * ev)))
            if best is None or le > best[0]:
                best = (le, (R @ (V @ (c * q / (1 + c * ev)))) / sd)
    return best


def prony_impulse(h, na, nb, d=0):
    """rational (b, a) of order (nb, na) fitted to an impulse response h (after delay d) by linear Prony + SM on impulse."""
    h = np.asarray(h, float)[d:]; L = len(h); u = np.zeros((1, L)); u[0, 0] = 1.0
    b, a = sm_fit(u, h[None], na, nb, iters=8); return b, a
