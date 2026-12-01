"""P1 — joint explanation vs separate fits + post-hoc pooling (the RKL-3 path).  python proto_p1_joint.py OUT.json
Roots 987101-987130. One life of worlds13 physics with four targets whose factor STRUCTURE is given to both arms
(R.D(x_a), K.R(x_b), K.D(x_c), D.D(x_a)), so only the estimation principle differs:
  separate : every target fits its own copy of the factor parameters (delay, leak pole p, resonance zero c, pair r, th);
             a shared value is formed afterwards by precision-weighted pooling (R013 concept pooling)
  joint    : one set of cell parameters shared by all targets (tied), fitted by minimising the summed profile SSE
             (a factor graph: each cell is one node, every target is a likelihood factor)
  joint_pfix: joint fit with the leak-pole cell FIXED at a wrong borrowed value (p + 0.12): how far does a wrong cell
             spread into the others (compensation)?
No initial value uses the truth. EVALUATOR_ONLY: true parameters for errors. n in {1, 2} episodes, 16 test episodes."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "code")); sys.path.insert(0, os.path.join(REPO, "code", "scripts_r013"))
from scipy.optimize import minimize
from scipy.signal import lfilter
from rkl3.algebra import word_poly, factor_sd
from worlds13 import Universe13, Life

ROOTS = list(range(987101, 987131)); NS = (1, 2); DGRID = range(4, 21)
STARTS = [dict(p=0.5, c=0.3, r=0.85, th=0.4), dict(p=0.8, c=0.7, r=0.9, th=0.6), dict(p=0.65, c=0.5, r=0.88, th=0.5)]
WORDS = {"RD": ("d", "c", "pair"), "KR": ("p", "c", "pair"), "KD": ("d", "p"), "DD": ("d2",)}


def factors(word, P):
    fs = []
    for t in word:
        if t == "d":
            fs.append(("delay", int(P["d"])))
        elif t == "d2":
            fs.append(("delay", 2 * int(P["d"])))
        elif t == "p":
            fs.append(("pole", P["p"]))
        elif t == "c":
            fs.append(("zero", P["c"]))
        elif t == "pair":
            fs.append(("pair", P["r"], P["th"]))
    return fs


def ok(P):
    return abs(P.get("p", 0)) < 0.99 and 0 < P.get("r", 0.5) < 0.99 and 0 < P.get("th", 0.5) < np.pi and abs(P.get("c", 0)) < 1.2


def sse(word, P, x, D, y):
    if not ok(P):
        return 1e300
    num, den = word_poly(factors(word, P)); col = lfilter(num, den, x, axis=1).reshape(-1)
    if col.std() < 1e-12:
        return 1e300
    Dc = np.c_[D, col]; b = np.linalg.lstsq(Dc, y, rcond=None)[0]; r = y - Dc @ b
    return float(r @ r)


def fit(tasks, keys, fixed=None):
    """minimise sum of profile SSE over tasks [(word, x, D, y)] w.r.t. continuous keys; delay by grid (+-1 refine)."""
    fixed = fixed or {}; best = None
    uses_d = any(t in ("d", "d2") for w, *_ in tasks for t in w)
    for d in (DGRID if uses_d else [1]):
        for s in STARTS:
            P0 = dict(s, d=d, **fixed)

            def f(v, d=d):
                P = dict(P0); P.update(zip(keys, v)); return sum(sse(w, P, x, D, y) for w, x, D, y in tasks)
            v0 = np.array([P0[k] for k in keys]) if keys else np.zeros(0)
            if len(keys):
                r = minimize(f, v0, method="Nelder-Mead", options=dict(maxfev=60 * len(keys), xatol=1e-4, fatol=1e-7))
                val, v = r.fun, r.x
            else:
                val, v = f(v0), v0
            if best is None or val < best[0]:
                best = (val, dict(P0, **dict(zip(keys, v))))
    val, P = best
    if keys:                                                  # polish the best delay
        def f(v):
            Q = dict(P); Q.update(zip(keys, v)); return sum(sse(w, Q, x, D, y) for w, x, D, y in tasks)
        r = minimize(f, np.array([P[k] for k in keys]), method="Nelder-Mead", options=dict(maxfev=400, xatol=1e-6, fatol=1e-9))
        P.update(zip(keys, r.x))
    return P


def keys_of(word):
    ks = []
    for t in word:
        ks += {"p": ["p"], "c": ["c"], "pair": ["r", "th"]}.get(t, [])
    return ks


def test_nmse(word, P, x, D, y, xt, Dt, yt):
    num, den = word_poly(factors(word, P)); c = lfilter(num, den, x, axis=1).reshape(-1); ct = lfilter(num, den, xt, axis=1).reshape(-1)
    b = np.linalg.lstsq(np.c_[D, c], y, rcond=None)[0]; e = yt - np.c_[Dt, ct] @ b
    return float((e @ e) / len(e) / yt.var())


def pooled(seps, tasks_by, names):
    """precision-weighted pooling of the separate estimates per parameter (sd from the profile Hessian of each fit)."""
    out = {}
    for k in ("p", "c", "r", "th"):
        num = den = 0.0
        for nm in names:
            P = seps[nm]; w = WORDS[nm]
            if k not in keys_of(w):
                continue
            fs = factors(w, P); idx = {"p": "pole", "c": "zero", "r": "pair", "th": "pair"}[k]
            i = [j for j, f in enumerate(fs) if f[0] == idx][0]; wd, x, D, y = tasks_by[nm]
            sd = factor_sd(x, D, y, fs, [i]).get(i)
            s = float(sd[0] if k in ("p", "c", "r") else sd[-1]) if sd is not None else 1.0
            num += P[k] / s ** 2; den += 1 / s ** 2
        out[k] = num / den if den else np.nan
    ds = [seps["RD"]["d"], seps["KD"]["d"], seps["DD"]["d"]]
    out["d"] = int(np.bincount(ds).argmax())
    return out


def run_root(root, n):
    uni = Universe13(root); r = np.random.default_rng([root, 3]); a, b, c = (int(i) for i in r.permutation(3)); X = lambda i: ("x", i)
    trees = {"RD": ("R", ("D", X(a))), "KR": ("K", ("R", X(b))), "KD": ("K", ("D", X(c))), "DD": ("D", ("D", X(a)))}
    names = list(trees); src = {"RD": a, "KR": b, "KD": c, "DD": a}
    L = Life(uni, [trees[k] for k in names], root * 100 + 1); O, A, Z = L.collect(n, 0); Ot, At, Zt = L.collect(16, 1)
    tasks_by, test_by = {}, {}
    for j, nm in enumerate(names):
        yj = 3 + j; x = O[:, :-1, src[nm]]; D = np.c_[np.ones(O[:, :-1].shape[0] * O.shape[1] - O.shape[0]), O[:, :-1, yj].reshape(-1)]
        tasks_by[nm] = (WORDS[nm], x, D, O[:, 1:, yj].reshape(-1))
        xt = Ot[:, :-1, src[nm]]; Dt = np.c_[np.ones(Ot[:, :-1, 0].size), Ot[:, :-1, yj].reshape(-1)]
        test_by[nm] = (xt, Dt, Ot[:, 1:, yj].reshape(-1))
    truth = dict(d=uni.delta, p=uni.p, c=uni.rho * np.cos(uni.theta), r=uni.rho, th=uni.theta)
    t0 = time.process_time()
    seps = {nm: fit([tasks_by[nm]], keys_of(WORDS[nm])) for nm in names}
    pool = pooled(seps, tasks_by, names)
    t_sep = time.process_time() - t0; t0 = time.process_time()
    J = fit([tasks_by[nm] for nm in names], ["p", "c", "r", "th"])
    t_joint = time.process_time() - t0
    Jf = fit([tasks_by[nm] for nm in names], ["c", "r", "th"], fixed=dict(p=float(np.clip(truth["p"] + 0.12, -0.97, 0.97))))

    def err(P):
        return {k: (float(abs(P[k] - truth[k])) if k != "d" else int(P[k] != truth[k])) for k in ("d", "p", "c", "r", "th")}

    def nm_all(Pfor):
        return {nm: test_nmse(WORDS[nm], Pfor(nm), *tasks_by[nm][1:], *test_by[nm]) for nm in names}
    sep_err = {k: float(np.mean([abs(seps[nm][k] - truth[k]) for nm in names if k in keys_of(WORDS[nm])])) for k in ("p", "c", "r", "th")}
    return dict(root=root, n=n, truth=truth, cpu_sep=t_sep, cpu_joint=t_joint,
                err_sep_mean=sep_err, err_pool=err(pool), err_joint=err(J), err_joint_pfix=err(Jf),
                nmse_sep=nm_all(lambda nm: seps[nm]), nmse_pool=nm_all(lambda nm: pool), nmse_joint=nm_all(lambda nm: J), nmse_joint_pfix=nm_all(lambda nm: Jf),
                est=dict(sep={nm: {k: float(v) for k, v in seps[nm].items()} for nm in names}, pool={k: float(v) for k, v in pool.items()},
                         joint={k: float(v) for k, v in J.items()}, joint_pfix={k: float(v) for k, v in Jf.items()}))


if __name__ == "__main__":
    out = [run_root(rt, n) for rt in (ROOTS if len(sys.argv) < 3 else [int(sys.argv[2])]) for n in NS]
    json.dump(dict(experiment="P1", roots=ROOTS, ns=NS, results=out, provenance=dict(world="EVALUATOR (worlds13)", truth="EVALUATOR_ONLY")),
              open(sys.argv[1], "w"), indent=1, default=float)
    print("done", len(out))
