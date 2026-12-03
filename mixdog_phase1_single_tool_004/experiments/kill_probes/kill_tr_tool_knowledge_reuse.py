"""P1ST-004 KILL-TR — does self-learned knowledge of a tool's operations cut the queries
needed to learn its other operations, versus a strong generic learner?

Specified in docs/03_P1ST004_FOUNDATION_V3_KO.md §5. Supersedes KILL-CR (commit b58ed5d),
which never ran on the blind module (audit §4-§5). A world module exposes
    make_lifetime(seed) -> {"old": [4 ops], "new": [4 ops], "family": str}
where every op maps [0,1] -> [0,1]. "family" and all dense truth evaluations are
EVALUATOR_ONLY; "family" is used only to build the control libraries.

Usage (repo root, never with python -O):
    python -B <this> selftest
    python -B <this> validate <module>   # interface check only, seeds 2400500-2400507
    python -B <this> dev dev_tool_worlds # DEV smoke, seeds 2400510-2400517, no verdict
    python -B <this> main                # registered run on the frozen blind module
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import hashlib
import importlib
import json
import math
import sys
import time
from fractions import Fraction

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BLIND_MODULE = "blind_tool_worlds"
BLIND_SHA256 = "b29de0a9f9ad2e95c98e14c361a08a006850ab627f5741d7281c0f866cada538"
DEV_MODULE = "dev_tool_worlds"

N_OLD = 33
X_OLD = np.linspace(0.0, 1.0, N_OLD)
K_GRID = (2, 3, 4, 5, 6, 8, 10, 12, 16)
EPS, EPS_SECONDARY = 1e-3, 1e-2
Q_BEYOND = K_GRID[-1] + 1
N_MIN_CTRL = 18
# Thresholds c are stored as exact c**2 so that discrete-budget ties are judged without rounding.
HALF2, ONE2, KILL2, SPECIFIC2 = Fraction(1, 4), Fraction(1), Fraction(16, 25), Fraction(1, 2)
HARM, H_MAX = Fraction(3, 2), Fraction(1, 5)
MAX_POLY = 10
EVAL = np.linspace(0.0, 1.0, 401)
DENSE = np.linspace(0.0, 1.0, 2001)
LENGTHSCALES = np.logspace(-2.0, 1.0, 25)
NUGGET = 1e-8
POOL_PER_LIFE = 12
MAIN_SEEDS = list(range(2400400, 2400424))
MAIN_POOL = 2402000
VALIDATE_SEEDS = list(range(2400500, 2400508))
DEV_SEEDS = list(range(2400510, 2400518))
DEV_POOL = 2400600


class ExactTool:
    """The only path from the world to a learner; every evaluation is counted."""

    def __init__(self, ops):
        self.ops = ops
        self.used = np.zeros(len(ops), dtype=int)

    def query(self, i, x):
        self.used[i] += x.size
        return np.asarray(self.ops[i](x), dtype=float)


class LibOp:
    """Model of one operation fitted to its exact grid experience."""

    def __init__(self, name, ys):
        self.name = name
        self.f = PchipInterpolator(X_OLD, ys)
        v = self(DENSE)
        d = np.diff(v)
        self.invertible = bool(np.all(d > 0) or np.all(d < 0))
        if self.invertible:
            order = np.argsort(v)
            self.vs, self.xs = v[order], DENSE[order]

    def __call__(self, x):
        return np.clip(self.f(np.clip(x, 0.0, 1.0)), 0.0, 1.0)

    def covers(self, y):
        return self.invertible and y.min() >= self.vs[0] - 1e-9 and y.max() <= self.vs[-1] + 1e-9

    def inverse(self, y):
        return np.interp(y, self.vs, self.xs)


class Cheb:
    """Generic basis T_1..T_d on [0,1]; carries no knowledge of the tool."""

    def __init__(self, d):
        self.name = f"cheb{d}"
        self.d = d

    def __call__(self, x):
        return np.polynomial.chebyshev.chebvander(2.0 * x - 1.0, self.d)[:, 1:]


def _matern52(d, ell):
    r = np.sqrt(5.0) * np.abs(d) / ell
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


def _gp_fit(z, t):
    """Profile ML-II over the lengthscale grid (batched) with a constant GLS mean."""
    n = z.size
    C = _matern52(z[None, :, None] - z[None, None, :], LENGTHSCALES[:, None, None]) + NUGGET * np.eye(n)
    L = np.linalg.cholesky(C)
    X = np.linalg.solve(C, np.broadcast_to(np.column_stack([np.ones(n), t]), (len(LENGTHSCALES), n, 2)))
    mu = X[:, :, 1].sum(1) / X[:, :, 0].sum(1)
    a = X[:, :, 1] - mu[:, None] * X[:, :, 0]
    s2 = np.maximum(((t[None, :] - mu[:, None]) * a).sum(1) / n, 1e-300)
    ll = -0.5 * n * np.log(s2) - np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1)
    k = int(np.argmax(ll))
    return LENGTHSCALES[k], mu[k], a[k]


class GP:
    """Matern-5/2 GP; `loo` refits mean and lengthscale without each held-out label."""

    def __init__(self, z, t):
        self.z = z
        self.ell, self.mu, self.a = _gp_fit(z, t)
        self.loo = np.empty(z.size)
        for i in range(z.size):
            keep = np.arange(z.size) != i
            ell, mu, a = _gp_fit(z[keep], t[keep])
            self.loo[i] = mu + _matern52(z[i] - z[keep], ell) @ a

    def __call__(self, z):
        return self.mu + _matern52(z[:, None] - self.z[None, :], self.ell) @ self.a


class Affine:
    """Least squares on [1, features]; `loo` from the hat matrix (NaN at leverage 1)."""

    def __init__(self, u, t):
        A = self._design(u)
        P = np.linalg.pinv(A)
        self.c = P @ t
        h = np.einsum("ij,ji->i", A, P)
        e = t - A @ self.c
        with np.errstate(divide="ignore", invalid="ignore"):
            self.loo = np.where(1.0 - h > 1e-9, t - e / (1.0 - h), np.nan)

    @staticmethod
    def _design(u):
        u = u.reshape(len(u), -1)
        return np.column_stack([np.ones(len(u)), u])

    def __call__(self, u):
        return self._design(u) @ self.c


def chain(ops, x):
    for m in ops:
        x = m(x)
    return x


def features(inner, x):
    """inner is a tuple of op-chains; one chain gives a 1-D feature, several a matrix."""
    if len(inner) and isinstance(inner[0], tuple):
        return np.column_stack([chain(c, x) for c in inner])
    return chain(inner, x)


def candidate(kind, inner, reg_cls, outer, xq, yq):
    """b = outer o reg o (inner chain); each part optional. None if outer cannot reach yq."""
    if outer is not None and not outer.covers(yq):
        return None
    z = features(inner, xq)
    reg = None
    if reg_cls is None:
        loo = z
    else:
        t = yq if outer is None else outer.inverse(yq)
        reg = reg_cls(z, t)
        loo = np.clip(reg.loo, 0.0, 1.0)
        if outer is not None:
            loo = outer(loo)
    score = float(np.sqrt(np.mean((loo - yq) ** 2))) if np.all(np.isfinite(loo)) else np.inf

    def predict(x):
        v = features(inner, x)
        if reg is not None:
            v = np.clip(reg(v), 0.0, 1.0)
        if outer is not None:
            v = outer(v)
        return np.clip(v, 0.0, 1.0)

    if len(inner) and isinstance(inner[0], tuple):
        inner_name = ["(" + "+".join(c[0].name for c in inner) + ")"]
    else:
        inner_name = [m.name for m in reversed(inner)]
    parts = ([outer.name] if outer is not None else []) + (
        [{GP: "r", Affine: "aff"}[reg_cls]] if reg_cls is not None else []) + inner_name
    return {"name": " o ".join(parts) or "id", "kind": kind, "n_fit": int(reg is not None),
            "depth": len(inner) + (outer is not None), "loo": score, "predict": predict}


def generic_grammar(k):
    """Strong generic learner: GP plus Chebyshev least squares up to degree k-2 (LOO defined)."""
    return [("generic", (), GP, None)] + [("generic", (Cheb(d),), Affine, None)
                                         for d in range(1, min(k - 2, MAX_POLY) + 1)]


def knowledge_grammar(lib):
    """Every reuse form of the learned library; only pure_chain is a parameter-free equation."""
    pairs = [(mi, mj) for mi in lib for mj in lib]
    g = [("feature", (m,), reg, None) for m in lib for reg in (GP, Affine)]
    g += [("feature", ((a,), (b,)), Affine, None) for i, a in enumerate(lib) for b in lib[i + 1:]]
    g += [("direct", (m,), None, None) for m in lib]
    g += [("output_warp", (), reg, m) for m in lib for reg in (GP, Affine)]
    g += [("chain_feature", (mj, mi), reg, None) for mi, mj in pairs for reg in (GP, Affine)]
    g += [("sandwich", (mj,), reg, mi) for mi, mj in pairs for reg in (GP, Affine)]
    g += [("pure_chain", (mj, mi), None, None) for mi, mj in pairs]
    return g


KNOWLEDGE_KINDS = {"feature", "direct", "output_warp", "chain_feature", "sandwich", "pure_chain"}
ARM_KINDS = {"gen": {"generic"},
             "noeq": {"generic"} | (KNOWLEDGE_KINDS - {"pure_chain"}),
             "know": {"generic"} | KNOWLEDGE_KINDS}


def fit(specs, xq, yq):
    return [c for c in (candidate(*spec, xq, yq) for spec in specs) if c]


def select(cands, kinds):
    return min((c for c in cands if c["kind"] in kinds),
               key=lambda c: (c["loo"], c["n_fit"], c["depth"]))


def rmse(p, t):
    return float(np.sqrt(np.mean((p - t) ** 2)))


def learn_library(ops, prefix):
    tool = ExactTool(list(ops))
    lib = [LibOp(f"{prefix}{i}", tool.query(i, X_OLD)) for i in range(len(ops))]
    if tool.used.tolist() != [N_OLD] * len(ops):
        raise RuntimeError(f"library accounting {tool.used}")
    return lib


def pool(start, j):
    return range(start + POOL_PER_LIFE * j, start + POOL_PER_LIFE * (j + 1))


def control_libraries(world, family, seeds):
    """EVALUATOR_ONLY construction: first pool lifetime of the same / of a different family."""
    found = {}
    for s in seeds:
        life = world.make_lifetime(s)
        key = "same" if life["family"] == family else "diff"
        if key not in found:
            found[key] = (s, learn_library(life["old"], key[0]))
        if len(found) == 2:
            break
    return found


ARMS = {"gen": ("own", "gen"), "noeq": ("own", "noeq"), "know": ("own", "know"),
        "know_same": ("same", "know"), "know_diff": ("diff", "know")}


def run_lifetime(world, seed, ctrl_seeds):
    life = world.make_lifetime(seed)
    tool = ExactTool(list(life["new"]))
    ctrl = control_libraries(world, life["family"], ctrl_seeds)
    libs = {"own": learn_library(life["old"], "m"), **{k: v[1] for k, v in ctrl.items()}}
    arms = [a for a, (lib, _) in ARMS.items() if lib in libs]
    out = {"seed": seed, "family": life["family"],
           "controls": {k: ctrl[k][0] if k in ctrl else None for k in ("same", "diff")}, "ops": []}
    for j, b in enumerate(life["new"]):
        truth = np.asarray(b(EVAL), dtype=float)  # EVALUATOR_ONLY, not a query
        curve = {a: [] for a in arms}
        for k in K_GRID:
            xq = np.linspace(0.0, 1.0, k)
            yq = tool.query(j, xq)
            gen = fit(generic_grammar(k), xq, yq)
            cands = {name: gen + fit(knowledge_grammar(lib), xq, yq) for name, lib in libs.items()}
            for a in arms:
                lib, mode = ARMS[a]
                c = select(cands[lib], ARM_KINDS[mode])
                curve[a].append((rmse(c["predict"](EVAL), truth), c["kind"], c["name"]))
        out["ops"].append(curve)
    if tool.used.tolist() != [sum(K_GRID)] * len(life["new"]):
        raise RuntimeError(f"query accounting {tool.used}")
    out["queries"] = N_OLD * len(life["old"]) + int(tool.used.sum())
    return out


def q_needed(curve, eps):
    """Smallest budget on K_GRID from which every larger budget also reaches RMSE <= eps;
    inf when the largest budget misses (censored: only Q >= Q_BEYOND is known)."""
    errs = np.array([err for err, _, _ in curve])
    if not np.all(np.isfinite(errs)):
        raise RuntimeError("nonfinite RMSE on a scored curve")
    q = np.inf
    for k, err in zip(reversed(K_GRID), reversed(errs)):
        if err > eps:
            break
        q = k
    return q


def ratio_bounds(qa, qb):
    """Exact bounds on Q_a/Q_b over every completion of censored values beyond the grid."""
    lo = Fraction(min(qa, Q_BEYOND), qb) if math.isfinite(qb) else Fraction(0)
    hi = Fraction(qa, min(qb, Q_BEYOND)) if math.isfinite(qa) else math.inf
    return lo, hi


def lifetime_bounds(life, a, b, eps):
    """Exact (lo, hi) of R = prod over the lifetime's m new ops of Q_a/Q_b, i.e. g**m for the
    geometric mean g; None when either arm is absent."""
    if a not in life["ops"][0] or b not in life["ops"][0]:
        return None
    lo, hi = Fraction(1), Fraction(1)
    for op in life["ops"]:
        rl, rh = ratio_bounds(q_needed(op[a], eps), q_needed(op[b], eps))
        lo, hi = lo * rl, hi * rh
    return lo, hi


def median_ci_rank(n):
    """Largest k with P(Bin(n, 1/2) <= k - 1) <= 0.025, so [x_(k), x_(n-k+1)] is a
    distribution-free 95% CI for the median; 0 when n is too small for one."""
    k, cdf = 0, 0
    while True:
        cdf += math.comb(n, k)
        if 40 * cdf > 2 ** n:
            return k
        k += 1


def contrast(lives, a, b, eps):
    """Paired lifetime contrast Q_a/Q_b kept exact: sorted lifetime values R = g**m from the
    lower (lo) and upper (hi) bounds; PASS-type gates read hi, KILL-type gates read lo."""
    v = [x for x in (lifetime_bounds(l, a, b, eps) for l in lives) if x is not None]
    return {"n": len(v), "k": median_ci_rank(len(v)), "m": len(lives[0]["ops"]),
            "lo": sorted(x[0] for x in v), "hi": sorted(x[1] for x in v)}


def _mid(v):
    """Product of the two middle values: the squared log-scale midpoint, i.e. median**2 in R."""
    return v[(len(v) - 1) // 2] * v[len(v) // 2]


def median_le(c, c2):
    return c["n"] > 0 and _mid(c["hi"]) <= c2 ** c["m"]


def ci_hi_lt(c, c2):
    return c["k"] > 0 and c["hi"][c["n"] - c["k"]] ** 2 < c2 ** c["m"]


def ci_lo_ge(c, c2):
    return c["k"] > 0 and c["lo"][c["k"] - 1] ** 2 >= c2 ** c["m"]


def readable(c):
    """Float view of a contrast on the geometric-mean scale g, for reports only."""
    n, k, m = c["n"], c["k"], c["m"]
    if n == 0:
        return {"n": 0}
    g = lambda r, p: float(r) ** (1.0 / p)
    return {"n": n, "med_lo": g(_mid(c["lo"]), 2 * m), "med_hi": g(_mid(c["hi"]), 2 * m),
            "ci_lo": g(c["lo"][k - 1], m) if k else 0.0, "ci_hi": g(c["hi"][n - k], m) if k else math.inf}


def summarize(lives, eps):
    ops = [op for l in lives for op in l["ops"]]
    q = {a: [q_needed(op[a], eps) for op in ops] for a in ("gen", "know")}
    r = [ratio_bounds(qa, qb) for qa, qb in zip(q["know"], q["gen"])]
    return {"eps": eps,
            "know_vs_gen": contrast(lives, "know", "gen", eps),
            "know_vs_diff": contrast(lives, "know", "know_diff", eps),
            "know_vs_same": contrast(lives, "know", "know_same", eps),
            "know_vs_noeq": contrast(lives, "know", "noeq", eps),
            "H_hi": Fraction(sum(hi >= HARM for _, hi in r), len(r)),
            "H_lo": Fraction(sum(lo >= HARM for lo, _ in r), len(r)),
            "median_Q_gen": float(np.median(q["gen"])), "median_Q_know": float(np.median(q["know"])),
            "censored_gen": float(np.mean(np.isinf(q["gen"]))),
            "censored_know": float(np.mean(np.isinf(q["know"])))}


def readable_summary(s):
    return {key: readable(v) if isinstance(v, dict) else float(v) if isinstance(v, Fraction) else v
            for key, v in s.items()}


def verdict(s):
    g, d = s["know_vs_gen"], s["know_vs_diff"]
    covered = d["n"] >= N_MIN_CTRL
    if (median_le(g, HALF2) and ci_hi_lt(g, ONE2) and s["H_hi"] <= H_MAX
            and covered and median_le(d, SPECIFIC2) and ci_hi_lt(d, ONE2)):
        return "PASS"
    if ci_lo_ge(g, KILL2) or (covered and ci_lo_ge(d, KILL2)):
        return "KILL"
    return "INCONCLUSIVE"


def report(lives, registered):
    for l in lives:
        print(l["seed"], l["family"], "controls", json.dumps(l["controls"]), "queries", l["queries"])
        for j, op in enumerate(l["ops"]):
            qs = {a: q_needed(op[a], EPS) for a in ARMS if a in op}
            i = K_GRID.index(qs["know"]) if qs["know"] in K_GRID else len(K_GRID) - 1
            err, kind, name = op["know"][i]
            print(f"  new{j}", json.dumps(qs), f"know@k={K_GRID[i]}", kind, name, f"{err:.2e}")
    for eps in (EPS, EPS_SECONDARY):
        print("PRIMARY" if eps == EPS else "SECONDARY", json.dumps(readable_summary(summarize(lives, eps))))
        for f in sorted({l["family"] for l in lives}):
            sub = [l for l in lives if l["family"] == f]
            med = {a: readable(contrast(sub, a, "gen", eps)) for a in ("know", "noeq", "know_same", "know_diff")}
            print(" family", eps, f, "n", len(sub), "median [lo, hi] vs gen", json.dumps(
                {a: [round(c["med_lo"], 4), round(c["med_hi"], 4)] if c["n"] else None for a, c in med.items()}))
    for i, k in enumerate(K_GRID):
        kinds = [op["know"][i][1] for l in lives for op in l["ops"]]
        print(" know_selected_kinds k", k, json.dumps({c: kinds.count(c) for c in sorted(set(kinds))}))
    print("VERDICT " + verdict(summarize(lives, EPS)) if registered else "DEV_ONLY_NO_VERDICT")


def validate(world, seeds):
    x = np.linspace(0.0, 1.0, 1001)
    all_ok = True
    for seed in seeds:
        a, b = world.make_lifetime(seed), world.make_lifetime(seed)
        ok = len(a["old"]) == 4 and len(a["new"]) == 4 and isinstance(a["family"], str)
        for f, g in zip(list(a["old"]) + list(a["new"]), list(b["old"]) + list(b["new"])):
            y = np.asarray(f(x), dtype=float)
            ok &= y.shape == x.shape and bool(np.all(np.isfinite(y)))
            ok &= bool(y.min() >= 0.0 and y.max() <= 1.0)
            ok &= bool(np.array_equal(y, np.asarray(g(x), dtype=float)))
        print(seed, "interface", "OK" if ok else "FAIL")
        all_ok &= ok
    return all_ok


def selftest():
    rng = np.random.default_rng(2400001)
    z, t = np.sort(rng.random(7)), rng.random(7)
    g = GP(z, t)
    for i in range(7):
        keep = np.arange(7) != i
        assert abs(GP(z[keep], t[keep])(z[i:i + 1])[0] - g.loo[i]) < 1e-12, i
    u = np.column_stack([rng.random(7), rng.random(7)])
    a = Affine(u, t)
    for i in range(7):
        keep = np.arange(7) != i
        c = np.linalg.lstsq(Affine._design(u[keep]), t[keep], rcond=None)[0]
        assert abs(Affine._design(u[i:i + 1]) @ c - a.loo[i]) < 1e-9
    m = LibOp("m", X_OLD ** 2)
    assert m.invertible and np.max(np.abs(m.inverse(m(DENSE)) - DENSE)) < 1e-3
    maps = [lambda x: x ** 2, np.sqrt, lambda x: 0.5 + 0.5 * np.sin(3 * np.pi * x), lambda x: 1 - x]
    lib = [LibOp(f"m{i}", f(X_OLD)) for i, f in enumerate(maps)]
    kg = knowledge_grammar(lib)
    assert len(kg) == 106 and sum(s[0] == "pure_chain" for s in kg) == 16
    assert len(generic_grammar(2)) == 1 and len(generic_grammar(16)) == 11
    xq = np.linspace(0.0, 1.0, 6)
    cands = fit(generic_grammar(6) + kg, xq, lib[2](lib[0](xq)))
    best = select(cands, ARM_KINDS["know"])
    assert best["kind"] == "pure_chain" and best["name"] == "m2 o m0" and best["loo"] < 1e-12, best["name"]
    assert select(cands, ARM_KINDS["noeq"])["loo"] < 1e-9
    assert select(cands, ARM_KINDS["gen"])["loo"] > 1e-3
    errs = [(1.0, "", ""), (1e-4, "", ""), (1e-2, "", "")] + [(1e-4, "", "")] * 6
    assert q_needed(errs, 1e-3) == 5 and q_needed(errs[1:] + [(1.0, "", "")], 1e-3) == np.inf
    try:
        q_needed(errs[:-1] + [(np.nan, "", "")], 1e-3)
        raise AssertionError("NaN curve scored")
    except RuntimeError:
        pass
    assert median_ci_rank(24) == 7 and median_ci_rank(18) == 5 and median_ci_rank(5) == 0

    def life(**qs):
        per_op = {a: q if isinstance(q, list) else [q] * 4 for a, q in qs.items()}
        return {"ops": [{a: [(0.0 if k >= q[j] else 1.0, "", "") for k in K_GRID] for a, q in per_op.items()}
                        for j in range(4)]}

    def judged(lives):
        return verdict(summarize(lives, 1e-3))

    assert judged([life(gen=np.inf, know=16, know_diff=np.inf)] * 24) == "INCONCLUSIVE"
    assert judged([life(gen=8, know=4 if j < 13 else 6, know_diff=4 if j < 2 or j >= 13 else 6)
                   for j in range(24)]) == "INCONCLUSIVE"
    assert judged([life(gen=8, know=2, know_diff=4)] * 24) == "PASS"
    assert judged([life(gen=8, know=8)] * 24) == "KILL"
    assert judged([life(gen=8, know=2, know_diff=4)] * 17 + [life(gen=8, know=2)] * 7) == "INCONCLUSIVE"
    # inclusive boundaries on exact ties: G = 1/2 and D = 2**-1/2 pass, G = 4/5 kills
    assert judged([life(gen=8, know=4, know_diff=[8, 8, 4, 4])] * 24) == "PASS"
    assert judged([life(gen=5, know=4)] * 24) == "KILL"
    assert judged([life(gen=8, know=4, know_diff=[8, 6, 4, 4])] * 24) == "INCONCLUSIVE"
    print("selftest OK")


def main(argv):
    if not __debug__:
        raise SystemExit("run without python -O: checks rely on assert")
    t0 = time.process_time()
    if argv[0] == "selftest":
        selftest()
    elif argv[0] == "main":
        with open(os.path.join(HERE, BLIND_MODULE + ".py"), "rb") as fh:
            if hashlib.sha256(fh.read()).hexdigest() != BLIND_SHA256:
                raise SystemExit("blind module changed")
        world = importlib.import_module(BLIND_MODULE)
        report([run_lifetime(world, s, pool(MAIN_POOL, j)) for j, s in enumerate(MAIN_SEEDS)], True)
    elif argv[0] in ("validate", "dev"):
        if argv[0] == "dev" and argv[1] != DEV_MODULE:
            raise SystemExit(f"DEV runs only {DEV_MODULE}")
        world = importlib.import_module(argv[1])
        if argv[0] == "validate":
            if not validate(world, VALIDATE_SEEDS):
                sys.exit(1)
        else:
            report([run_lifetime(world, s, pool(DEV_POOL, j)) for j, s in enumerate(DEV_SEEDS)], False)
    else:
        raise SystemExit(f"unknown mode {argv[0]}")
    print(f"cpu_s={time.process_time() - t0:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
