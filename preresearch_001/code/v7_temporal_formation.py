"""V7 (rev1). Temporal structure: finite window vs big fixed bank vs evidence-driven formation.

Question (from R008 E5): is the integrator failure a limit of finite-window (FIR) state, and is
"forming the needed temporal structure" different from "using a bigger feature bank"?

World: sequences of length 60. Driver x_t ~ N(0,1), action a_t in {0,1,2,3} (p = .7,.1,.1,.1).
The target y_t is revealed only when a_t = 3 (query step), so autoregression on y is not enough.
Families
  markov      y_t = 0.9 x_{t-1}
  delay       y_t = 0.9 x_{t-12}
  leaky       s_t = 0.93 s_{t-1} + 0.4 x_{t-1},  y_t = s_t
  integrator  s_t = s_{t-1} + 0.5 (1[a_{t-1}=1] - 1[a_{t-1}=2]),  y_t = s_t     (action-gated, pole 1)
  mixed       y_t = 0.7 x_{t-10} + integrator
plus noise 0.1.
Filter grammar over sources {x, 1[a=0], 1[a=1], 1[a=2], revealed y}:
  lag(k, src)   src_{t-k}, k = 1..24
  leak(l, src)  m_t = l m_{t-1} + src_{t-1}   (IIR, pole l; l = 1 is an integrator)
Arms
  FIR8      lags 1..8 of every source (finite-window predictive state, QPA-0 as first designed)
  BANK      every grammar filter with l on a fixed grid (155 features), evidence ridge
  FORM      formation: greedy admission of grammar filters by log-evidence gain minus an MDL index
            cost log(#candidates); admitted poles refined continuously by evidence (golden section)
  ORACLE    the true filters
Second life (reuse): same family, coefficients redrawn. FORM_K admits from the stored filters of
life 1 at index cost log(#stored) before the grammar; FORM_KW uses filters stored from another
family (content control).

Exploratory, numpy, seeds 971201-971220 (life 1), 971221-971240 (life 2), 971241-971260 (wrong-K source).
"""
import numpy as np
from common import lower_priority, evidence_ridge, tci, label, save

lower_priority()
T_LEN, NOISE = 60, 0.1
FAMS = ("markov", "delay", "leaky", "integrator", "mixed")
GRID = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0)
LAGS = range(1, 25)
NSRC = 5   # x, g0, g1, g2, ymask


def coefs(rng, fam, redraw=False):
    c = {"markov": 0.9, "delay": 0.9, "leaky": 0.4, "integrator": 0.5, "mixed": (0.7, 0.5)}[fam]
    if redraw:
        f = rng.uniform(0.5, 1.5) * rng.choice([-1, 1])
        c = tuple(v * f for v in c) if isinstance(c, tuple) else c * f
    return c


def gen(rng, fam, c, nseq):
    X = rng.normal(size=(nseq, T_LEN))
    A = rng.choice(4, size=(nseq, T_LEN), p=[.7, .1, .1, .1])
    Y = np.zeros((nseq, T_LEN))
    for i in range(nseq):
        s = 0.0
        integ = 0.0
        for t in range(T_LEN):
            if t > 0:
                s = 0.93 * s + 0.4 * X[i, t - 1] if fam == "leaky" else s
                g = int(A[i, t - 1] == 1) - int(A[i, t - 1] == 2)
                integ += g
            if fam == "markov":
                y = c * X[i, t - 1] if t >= 1 else 0.0
            elif fam == "delay":
                y = c * X[i, t - 12] if t >= 12 else 0.0
            elif fam == "leaky":
                y = (c / 0.4) * s
            elif fam == "integrator":
                y = c * integ
            else:
                y = (c[0] * X[i, t - 10] if t >= 10 else 0.0) + c[1] * integ
            Y[i, t] = y + NOISE * rng.normal()
    return X, A, Y


def sources(X, A, Y):
    ymask = np.where(A == 3, Y, 0.0)
    return np.stack([X, (A == 0) * 1.0, (A == 1) * 1.0, (A == 2) * 1.0, ymask], 0)   # (5, nseq, T)


def filt(S, kind, p):
    """S: (nseq, T) source. returns (nseq, T) filtered history feature (strictly before t)."""
    out = np.zeros_like(S)
    if kind == "lag":
        out[:, p:] = S[:, :-p]
    else:
        m = np.zeros(S.shape[0])
        for t in range(1, S.shape[1]):
            m = p * m + S[:, t - 1]
            out[:, t] = m
    return out


def rows(feat, A, Y):
    q = A == 3
    return feat[:, q] if feat.ndim == 3 else feat[q], Y[q]


_CACHE = {}


def column(SRC, A, k, p, s):
    key = (id(SRC), k, p, s)
    if key not in _CACHE:
        if len(_CACHE) > 200000:
            _CACHE.clear()
        _CACHE[key] = filt(SRC[s], k, p)[A == 3]
    return _CACHE[key]


def build(cands, SRC, A, Y):
    q = A == 3
    F = np.stack([column(SRC, A, k, p, s) for (k, p, s) in cands], 1) if cands else np.zeros((q.sum(), 0))
    return F, Y[q]


def with_const(F):
    return np.hstack([F, np.ones((len(F), 1))])


def fit_predict(cands, tr, te):
    Ftr, ytr = build(cands, *tr)
    Fte, yte = build(cands, *te)
    r, tau, le = evidence_ridge(with_const(Ftr), ytr)
    pred = with_const(Fte) @ r
    return float(((pred - yte) ** 2).mean() / yte.var()), le


def logev(cands, tr):
    F, y = build(cands, *tr)
    return evidence_ridge(with_const(F), y)[2]


def grammar():
    return [("lag", k, s) for s in range(NSRC) for k in LAGS] + [("leak", l, s) for s in range(NSRC) for l in GRID]


def refine(cands, i, tr):
    k, p, s = cands[i]
    if k != "leak":
        return cands
    lo, hi = 0.3, 1.0
    g = (np.sqrt(5) - 1) / 2
    f = lambda l: logev(cands[:i] + [("leak", l, s)] + cands[i + 1:], tr)
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = f(a), f(b)
    for _ in range(18):
        if fa > fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo); fa = f(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo); fb = f(b)
    best = max([(f(1.0), 1.0), (fa, a), (fb, b), (f(p), p)])
    return cands[:i] + [("leak", float(best[1]), s)] + cands[i + 1:]


def form(tr, stored=(), max_feat=6):
    """Greedy admission. Stored knowledge filters cost log(#stored) nats to reference,
    grammar filters cost log(#grammar). Admit while evidence gain exceeds the index cost."""
    G = grammar()
    pools = []
    if stored:
        pools.append((list(stored), np.log(max(len(stored), 1)) + np.log(2)))
    pools.append((G, np.log(len(G)) + (np.log(2) if stored else 0.0)))
    cur, base = [], logev([], tr)
    while len(cur) < max_feat:
        best = None
        for pool, cost in pools:
            for c in pool:
                if c in cur:
                    continue
                gain = logev(cur + [c], tr) - base - cost
                if best is None or gain > best[0]:
                    best = (gain, c)
        if best is None or best[0] <= 0:
            break
        cur = cur + [best[1]]
        cur = refine(cur, len(cur) - 1, tr)
        base = logev(cur, tr)
    return cur


def oracle(fam):
    return {"markov": [("lag", 1, 0)], "delay": [("lag", 12, 0)], "leaky": [("leak", 0.93, 0)],
            "integrator": [("leak", 1.0, 2), ("leak", 1.0, 3)],
            "mixed": [("lag", 10, 0), ("leak", 1.0, 2), ("leak", 1.0, 3)]}[fam]


FIR8 = [("lag", k, s) for s in range(NSRC) for k in range(1, 9)]
BANK = grammar()


def data(seed, fam, nseq, redraw=False, c=None):
    _CACHE.clear()   # cache keys use id(); clearing per dataset avoids id reuse
    rng = np.random.default_rng(seed)
    c = coefs(rng, fam, redraw) if c is None else c
    X, A, Y = gen(rng, fam, c, nseq)
    Xt, At, Yt = gen(rng, fam, c, 300)
    return (sources(X, A, Y), A, Y), (sources(Xt, At, Yt), At, Yt), c


def struct_match(cands, fam):
    """does the formed set contain the oracle filters (lag exact, pole within 0.03)?"""
    hit = 0
    for k, p, s in oracle(fam):
        for k2, p2, s2 in cands:
            if k == k2 and s == s2 and (p == p2 if k == "lag" else abs(p - p2) < 0.03):
                hit += 1
                break
    return hit == len(oracle(fam))


if __name__ == "__main__":
    res = {"life1": {}, "life2": {}}
    NS = (10, 40, 160)
    for fam in FAMS:
        res["life1"][fam] = {}
        stored_by_root = {}
        for n in NS:
            recs = []
            for i in range(20):
                tr, te, _ = data(971201 + i, fam, n)
                r = {}
                for arm, cands in (("FIR8", FIR8), ("BANK", BANK), ("ORACLE", oracle(fam))):
                    r[arm] = fit_predict(cands, tr, te)[0]
                F = form(tr)
                r["FORM"] = fit_predict(F, tr, te)[0]
                r["FORM_struct_ok"] = struct_match(F, fam)
                r["FORM_n_feat"] = len(F)
                r["FORM_filters"] = [list(map(lambda v: v if isinstance(v, str) else float(v), c)) for c in F]
                if n == 40:
                    stored_by_root[i] = F
                recs.append(r)
            summ = {arm: float(np.median([r[arm] for r in recs])) for arm in ("FIR8", "BANK", "FORM", "ORACLE")}
            comps = {}
            for a, b in (("FORM", "BANK"), ("FORM", "FIR8"), ("BANK", "FIR8"), ("FORM", "ORACLE")):
                c = tci([np.log(r[a] / r[b]) for r in recs]); c["label"] = label(c); comps[f"{a}/{b}"] = c
            summ["struct_ok"] = int(sum(r["FORM_struct_ok"] for r in recs))
            res["life1"][fam][str(n)] = {"median_nmse": summ, "comparisons": comps, "rows": recs}
            print(fam, n, summ, {k: (round(v["ratio"], 3), round(v["lo"], 3), round(v["hi"], 3), v["label"]) for k, v in comps.items()}, flush=True)
        res["life1"][fam]["_stored"] = {str(k): [list(map(lambda v: v if isinstance(v, str) else float(v), c)) for c in v] for k, v in stored_by_root.items()}
        # life 2: same family, coefficients redrawn; reuse stored structure from life 1 (n=40)
        wrong_fam = FAMS[(FAMS.index(fam) + 2) % len(FAMS)]
        res["life2"][fam] = {"wrong_source_family": wrong_fam}
        for n in (5, 10, 40):
            recs = []
            for i in range(20):
                tr, te, _ = data(971221 + i, fam, n, redraw=True)
                trw, _, _ = data(971241 + i, wrong_fam, 40)
                Kw = form(trw)
                r = {"BANK": fit_predict(BANK, tr, te)[0], "ORACLE": fit_predict(oracle(fam), tr, te)[0]}
                r["FORM"] = fit_predict(form(tr), tr, te)[0]
                r["FORM_K"] = fit_predict(form(tr, stored=stored_by_root[i]), tr, te)[0]
                r["FORM_KW"] = fit_predict(form(tr, stored=Kw), tr, te)[0]
                recs.append(r)
            summ = {arm: float(np.median([r[arm] for r in recs])) for arm in ("BANK", "FORM", "FORM_K", "FORM_KW", "ORACLE")}
            comps = {}
            for a, b in (("FORM_K", "FORM"), ("FORM_KW", "FORM"), ("FORM_K", "BANK"), ("FORM_K", "FORM_KW")):
                c = tci([np.log(r[a] / r[b]) for r in recs]); c["label"] = label(c); comps[f"{a}/{b}"] = c
            res["life2"][fam][str(n)] = {"median_nmse": summ, "comparisons": comps, "rows": recs}
            print("L2", fam, n, summ, {k: (round(v["ratio"], 3), round(v["lo"], 3), round(v["hi"], 3), v["label"]) for k, v in comps.items()}, flush=True)
    print("sha", save("V7_TEMPORAL_FORMATION_RESULTS.json", res))
