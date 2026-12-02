"""P1ST-004 KILL-CR — operational (compositional) reuse of self-learned operation models.

Specified in docs/03_P1ST004_FOUNDATION_V3_KO.md §5 and frozen before the blind world
module was inspected. A world module exposes
    make_lifetime(seed) -> {"old": [4 ops], "new": [4 ops], "family": str}
where every op maps [0,1] -> [0,1]. "family" and all dense truth evaluations are
EVALUATOR_ONLY; learners see only counted ExactTool queries.

Usage (repo root):
    python -B <this> selftest
    python -B <this> validate <module>   # interface check only, seeds 2400500-2400507
    python -B <this> dev <module>        # DEV smoke, seeds 2400510-2400517, no verdict
    python -B <this> main <module>       # registered run, seeds 2400330-2400353
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import importlib
import json
import sys
import time

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

N_OLD = 33
K_PRIMARY, K_SECONDARY = 6, 10
X_OLD = np.linspace(0.0, 1.0, N_OLD)
EVAL = np.linspace(0.0, 1.0, 401)
DENSE = np.linspace(0.0, 1.0, 2001)
LENGTHSCALES = np.logspace(-2.0, 1.0, 25)
NUGGET = 1e-8
ERR_FLOOR = 1e-6
MAIN_SEEDS = list(range(2400330, 2400354))
RAND_LIB_OFFSET = 30
BOOT_SEED, N_BOOT = 2400390, 10000
VALIDATE_SEEDS = list(range(2400500, 2400508))
DEV_SEEDS = list(range(2400510, 2400518))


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


def _matern52(d, ell):
    r = np.sqrt(5.0) * np.abs(d) / ell
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


class GP:
    """Matern-5/2 GP, constant GLS mean, lengthscale by profile ML-II on a fixed grid.

    `loo` is the closed-form leave-one-out prediction at the selected hyperparameters.
    """

    def __init__(self, z, t):
        self.z = z
        n = z.size
        ones = np.ones(n)
        best = None
        for ell in LENGTHSCALES:
            cf = cho_factor(_matern52(z[:, None] - z[None, :], ell) + NUGGET * np.eye(n), lower=True)
            mu = (ones @ cho_solve(cf, t)) / (ones @ cho_solve(cf, ones))
            a = cho_solve(cf, t - mu)
            s2 = max((t - mu) @ a / n, 1e-300)
            ll = -0.5 * n * np.log(s2) - np.sum(np.log(np.diag(cf[0])))
            if best is None or ll > best[0]:
                best = (ll, ell, cf, mu, a)
        _, self.ell, cf, self.mu, self.a = best
        self.loo = t - self.a / np.diag(cho_solve(cf, np.eye(n)))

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


def candidate(inner, reg_cls, outer, xq, yq):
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
    return {"name": " o ".join(parts) or "id", "n_fit": int(reg is not None),
            "depth": len(inner) + (outer is not None), "loo": score, "predict": predict}


def grammar(lib, mode):
    """mode: 'gp' generic only; 'feat' + representational reuse; 'comp' + operational reuse."""
    g = [((), GP, None)]
    if mode == "gp":
        return g
    g += [((m,), GP, None) for m in lib]
    g += [((m,), Affine, None) for m in lib]
    g += [(((a,), (b,)), Affine, None) for i, a in enumerate(lib) for b in lib[i + 1:]]
    if mode == "feat":
        return g
    g += [((m,), None, None) for m in lib]
    g += [((mj, mi), None, None) for mi in lib for mj in lib]
    g += [((mj, mi), GP, None) for mi in lib for mj in lib]
    g += [((), GP, mi) for mi in lib]
    g += [((mj,), GP, mi) for mi in lib for mj in lib]
    return g


def learn(lib, xq, yq, mode):
    cands = [c for c in (candidate(i, r, o, xq, yq) for i, r, o in grammar(lib, mode)) if c]
    return min(cands, key=lambda c: (c["loo"], c["n_fit"], c["depth"]))


def random_selfmap(rng):
    """Random-knowledge control map (half monotone, half not); independent of any world."""
    k = np.arange(1, 6)
    a, b = rng.normal(size=5) / k ** 1.5, rng.normal(size=5) / k ** 1.5
    g = (a * np.sin(np.pi * np.outer(DENSE, k)) + b * np.cos(np.pi * np.outer(DENSE, k))).sum(1)
    if rng.random() < 0.5:
        w = np.exp(2.0 * g)
        v = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]))])
        v = v / v[-1]
        if rng.random() < 0.5:
            v = 1.0 - v
    else:
        v = (g - g.min()) / (g.max() - g.min())
    return lambda x: np.interp(x, DENSE, v)


def rmse(p, t):
    return float(np.sqrt(np.mean((p - t) ** 2)))


def run_lifetime(world, seed):
    life = world.make_lifetime(seed)
    old, new = life["old"], life["new"]
    tool = ExactTool(list(old) + list(new))
    lib = [LibOp(f"m{i}", tool.query(i, X_OLD)) for i in range(len(old))]
    rrng = np.random.default_rng(seed + RAND_LIB_OFFSET)
    rand_lib = [LibOp(f"q{i}", random_selfmap(rrng)(X_OLD)) for i in range(len(old))]
    out = {"seed": seed, "family": life["family"], "ops": []}
    for j, b in enumerate(new):
        truth = np.asarray(b(EVAL), dtype=float)  # EVALUATOR_ONLY, not a query
        rec = {}
        for K in (K_PRIMARY, K_SECONDARY):
            xq = np.linspace(0.0, 1.0, K)
            yq = tool.query(len(old) + j, xq)
            res = {"gp": learn(lib, xq, yq, "gp"), "feat": learn(lib, xq, yq, "feat"),
                   "comp": learn(lib, xq, yq, "comp"), "comp_rand": learn(rand_lib, xq, yq, "comp")}
            rec[K] = {k: {"err": rmse(v["predict"](EVAL), truth), "sel": v["name"]}
                      for k, v in res.items()}
        out["ops"].append(rec)
    expected = [N_OLD] * len(old) + [K_PRIMARY + K_SECONDARY] * len(new)
    assert tool.used.tolist() == expected, tool.used
    out["queries"] = int(tool.used.sum())
    return out


def ratio(rec, a, b):
    return (rec[a]["err"] + ERR_FLOOR) / (rec[b]["err"] + ERR_FLOOR)


def lifetime_gm(life, K, a, b):
    return float(np.exp(np.mean([np.log(ratio(op[K], a, b)) for op in life["ops"]])))


def summarize(lives, K):
    gm = np.array([lifetime_gm(l, K, "comp", "feat") for l in lives])
    gm_rand = np.array([lifetime_gm(l, K, "comp_rand", "feat") for l in lives])
    M, M_rand = float(np.median(gm)), float(np.median(gm_rand))
    rng = np.random.default_rng(BOOT_SEED)
    boots = np.median(gm[rng.integers(0, len(gm), size=(N_BOOT, len(gm)))], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    per_op = np.array([ratio(op[K], "comp", "feat") for l in lives for op in l["ops"]])
    return {"K": K, "M": M, "CI_lo": float(min(lo, M)), "CI_hi": float(max(hi, M)),
            "M_rand": M_rand, "H": float(np.mean(per_op > 1.5)),
            "R_feat_vs_gp": float(np.median([lifetime_gm(l, K, "feat", "gp") for l in lives])),
            "R_comp_vs_gp": float(np.median([lifetime_gm(l, K, "comp", "gp") for l in lives]))}


def verdict(s):
    if s["M"] <= 0.5 and s["CI_hi"] < 1.0 and s["M_rand"] >= 0.9 and s["H"] <= 0.2:
        return "PASS"
    if s["CI_lo"] >= 0.8 or s["M_rand"] <= 1.25 * s["M"]:
        return "KILL"
    return "INCONCLUSIVE"


def report(lives, registered):
    for l in lives:
        for j, op in enumerate(l["ops"]):
            r = op[K_PRIMARY]
            print(l["seed"], l["family"], f"new{j}",
                  " ".join(f"{k}={r[k]['err']:.3e}[{r[k]['sel']}]" for k in ("gp", "feat", "comp", "comp_rand")),
                  f"ratio_comp/feat={ratio(r, 'comp', 'feat'):.3g}")
    fams = sorted({l["family"] for l in lives})
    for K in (K_PRIMARY, K_SECONDARY):
        s = summarize(lives, K)
        tag = "PRIMARY" if K == K_PRIMARY else "SECONDARY"
        print(tag, json.dumps(s))
        for f in fams:
            sub = [l for l in lives if l["family"] == f]
            print(" family", f, "n", len(sub), "median_gm_comp/feat",
                  f"{np.median([lifetime_gm(l, K, 'comp', 'feat') for l in sub]):.3g}",
                  "median_gm_feat/gp", f"{np.median([lifetime_gm(l, K, 'feat', 'gp') for l in sub]):.3g}")
    s = summarize(lives, K_PRIMARY)
    print("VERDICT" if registered else "DEV_ONLY_NO_VERDICT", verdict(s) if registered else json.dumps(s))


def validate(world, seeds):
    x = np.linspace(0.0, 1.0, 1001)
    for seed in seeds:
        a, b = world.make_lifetime(seed), world.make_lifetime(seed)
        ok = len(a["old"]) == 4 and len(a["new"]) == 4 and isinstance(a["family"], str)
        for f, g in zip(list(a["old"]) + list(a["new"]), list(b["old"]) + list(b["new"])):
            y = np.asarray(f(x), dtype=float)
            ok &= y.shape == x.shape and bool(np.all(np.isfinite(y)))
            ok &= bool(y.min() >= 0.0 and y.max() <= 1.0)
            ok &= bool(np.array_equal(y, np.asarray(g(x), dtype=float)))
        print(seed, "interface", "OK" if ok else "FAIL")


def selftest():
    rng = np.random.default_rng(2400001)
    z, t = np.sort(rng.random(7)), rng.random(7)
    g = GP(z, t)
    for i in range(7):
        keep = np.arange(7) != i
        C = _matern52(z[keep][:, None] - z[keep][None, :], g.ell) + NUGGET * np.eye(6)
        p = g.mu + _matern52(z[i] - z[keep], g.ell) @ np.linalg.solve(C, t[keep] - g.mu)
        assert abs(p - g.loo[i]) < 1e-8, (i, p, g.loo[i])
    u = np.column_stack([rng.random(7), rng.random(7)])
    a = Affine(u, t)
    for i in range(7):
        keep = np.arange(7) != i
        c = np.linalg.lstsq(Affine._design(u[keep]), t[keep], rcond=None)[0]
        assert abs(Affine._design(u[i:i + 1]) @ c - a.loo[i]) < 1e-9
    m = LibOp("m", X_OLD ** 2)
    assert m.invertible and np.max(np.abs(m.inverse(m(DENSE)) - DENSE)) < 1e-3
    lib = [LibOp(f"m{i}", random_selfmap(rng)(X_OLD)) for i in range(4)]
    assert [len(grammar(lib, k)) for k in ("gp", "feat", "comp")] == [1, 15, 71]
    xq = np.linspace(0.0, 1.0, K_PRIMARY)
    best = learn(lib, xq, lib[1](lib[2](xq)), "comp")
    assert best["n_fit"] == 0 and best["loo"] < 1e-12, best["name"]
    print("selftest OK")


def main(argv):
    t0 = time.process_time()
    if argv[0] == "selftest":
        selftest()
    else:
        world = importlib.import_module(argv[1])
        if argv[0] == "validate":
            validate(world, VALIDATE_SEEDS)
        else:
            registered = argv[0] == "main"
            lives = [run_lifetime(world, s) for s in (MAIN_SEEDS if registered else DEV_SEEDS)]
            report(lives, registered)
    print(f"cpu_s={time.process_time() - t0:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
