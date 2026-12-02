"""P1ST-004 KILL-CR — exact relations between self-learned operation models.

Specified in docs/03_P1ST004_FOUNDATION_V3_KO.md §5 and frozen before the blind world
module was inspected. A world module exposes
    make_lifetime(seed) -> {"old": [4 ops], "new": [4 ops], "family": str}
where every op maps [0,1] -> [0,1]. "family" and all dense truth evaluations are
EVALUATOR_ONLY; learners see only counted ExactTool queries.

Usage (repo root):
    python -B <this> selftest
    python -B <this> validate <module>   # interface check only, seeds 2400500-2400507
    python -B <this> dev <module>        # DEV smoke, seeds 2400510-2400517, no verdict
    python -B <this> main                # registered run on the frozen blind module
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import hashlib
import importlib
import json
import sys
import time

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BLIND_MODULE = "blind_tool_worlds"
BLIND_SHA256 = "b29de0a9f9ad2e95c98e14c361a08a006850ab627f5741d7281c0f866cada538"

N_OLD = 33
K_PRIMARY, K_SECONDARY = 6, 10
X_OLD = np.linspace(0.0, 1.0, N_OLD)
EVAL = np.linspace(0.0, 1.0, 401)
DENSE = np.linspace(0.0, 1.0, 2001)
LENGTHSCALES = np.logspace(-2.0, 1.0, 25)
NUGGET = 1e-8
ERR_FLOOR = 1e-6
MAIN_SEEDS = list(range(2400330, 2400354))
WRONG_LIFE_OFFSET = 30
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


ARM_KINDS = {"gp": {"generic"}, "feat": {"generic", "feature"}}
ARM_KINDS["trans"] = ARM_KINDS["feat"] | {"direct", "output_warp", "chain_feature", "sandwich"}
ARM_KINDS["rel"] = ARM_KINDS["trans"] | {"pure_chain"}
MODES = tuple(ARM_KINDS)


def grammar(lib):
    """Nested arms select from this list by kind. Only 'rel' admits the parameter-free
    relations m_i o m_j; 'trans' already holds direct reuse and every fitted transformation."""
    g = [("generic", (), GP, None)]
    g += [("feature", (m,), GP, None) for m in lib]
    g += [("feature", (m,), Affine, None) for m in lib]
    g += [("feature", ((a,), (b,)), Affine, None) for i, a in enumerate(lib) for b in lib[i + 1:]]
    g += [("direct", (m,), None, None) for m in lib]
    g += [("output_warp", (), GP, mi) for mi in lib]
    g += [("chain_feature", (mj, mi), GP, None) for mi in lib for mj in lib]
    g += [("sandwich", (mj,), GP, mi) for mi in lib for mj in lib]
    g += [("pure_chain", (mj, mi), None, None) for mi in lib for mj in lib]
    return g


def fit_all(lib, xq, yq):
    return [c for c in (candidate(*spec, xq, yq) for spec in grammar(lib)) if c]


def select(cands, mode):
    return min((c for c in cands if c["kind"] in ARM_KINDS[mode]),
               key=lambda c: (c["loo"], c["n_fit"], c["depth"]))


def rmse(p, t):
    return float(np.sqrt(np.mean((p - t) ** 2)))


def learn_library(ops, prefix):
    tool = ExactTool(list(ops))
    lib = [LibOp(f"{prefix}{i}", tool.query(i, X_OLD)) for i in range(len(ops))]
    assert tool.used.tolist() == [N_OLD] * len(ops), tool.used
    return lib


def run_lifetime(world, seed):
    life = world.make_lifetime(seed)
    old, new = life["old"], life["new"]
    tool = ExactTool(list(new))
    lib = learn_library(old, "m")
    # Control knowledge: same generator, independent lifetime; not this tool's experience.
    wrong = learn_library(world.make_lifetime(seed + WRONG_LIFE_OFFSET)["old"], "w")
    out = {"seed": seed, "family": life["family"], "ops": []}
    for j, b in enumerate(new):
        truth = np.asarray(b(EVAL), dtype=float)  # EVALUATOR_ONLY, not a query
        rec = {}
        for K in (K_PRIMARY, K_SECONDARY):
            xq = np.linspace(0.0, 1.0, K)
            yq = tool.query(j, xq)
            own, alien = fit_all(lib, xq, yq), fit_all(wrong, xq, yq)
            res = {mode: select(own, mode) for mode in MODES}
            res["trans_wrong"] = select(alien, "trans")
            res["rel_wrong"] = select(alien, "rel")
            rec[K] = {k: {"err": rmse(v["predict"](EVAL), truth), "sel": v["name"], "kind": v["kind"]}
                      for k, v in res.items()}
        out["ops"].append(rec)
    assert tool.used.tolist() == [K_PRIMARY + K_SECONDARY] * len(new), tool.used
    out["queries"] = N_OLD * len(old) + int(tool.used.sum())
    return out


def ratio(rec, a, b):
    return (rec[a]["err"] + ERR_FLOOR) / (rec[b]["err"] + ERR_FLOOR)


def lifetime_gm(life, K, a, b):
    return float(np.exp(np.mean([np.log(ratio(op[K], a, b)) for op in life["ops"]])))


def summarize(lives, K):
    g = np.array([lifetime_gm(l, K, "rel", "trans") for l in lives])
    g_wrong = np.array([lifetime_gm(l, K, "rel_wrong", "trans_wrong") for l in lives])
    M = float(np.median(g))
    rng = np.random.default_rng(BOOT_SEED)
    boots = np.median(g[rng.integers(0, len(g), size=(N_BOOT, len(g)))], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    helped = g <= 0.5
    per_op = np.array([ratio(op[K], "rel", "trans") for l in lives for op in l["ops"]])

    def med(a, b):
        return float(np.median([lifetime_gm(l, K, a, b) for l in lives]))

    return {"K": K, "M": M, "CI_lo": float(min(lo, M)), "CI_hi": float(max(hi, M)),
            "F": float(np.mean(g_wrong[helped] <= 0.5)) if helped.any() else float("nan"),
            "n_helped": int(helped.sum()), "H": float(np.mean(per_op > 1.5)),
            "R_rel_vs_gp": med("rel", "gp"), "R_trans_vs_feat": med("trans", "feat"),
            "R_trans_vs_gp": med("trans", "gp"), "R_feat_vs_gp": med("feat", "gp"),
            "M_wrong": float(np.median(g_wrong))}


def verdict(s):
    if s["M"] <= 0.5 and s["CI_hi"] < 1.0 and s["F"] <= 0.2 and s["H"] <= 0.2 and s["R_rel_vs_gp"] < 1.0:
        return "PASS"
    if s["CI_lo"] >= 0.8 or s["F"] >= 0.5:
        return "KILL"
    return "INCONCLUSIVE"


ARMS = ("gp", "feat", "trans", "rel", "trans_wrong", "rel_wrong")


def report(lives, registered):
    for l in lives:
        for j, op in enumerate(l["ops"]):
            r = op[K_PRIMARY]
            print(l["seed"], l["family"], f"new{j}",
                  " ".join(f"{k}={r[k]['err']:.3e}[{r[k]['sel']}]" for k in ARMS),
                  f"ratio_rel/trans={ratio(r, 'rel', 'trans'):.3g}")
    fams = sorted({l["family"] for l in lives})
    for K in (K_PRIMARY, K_SECONDARY):
        s = summarize(lives, K)
        print("PRIMARY" if K == K_PRIMARY else "SECONDARY", json.dumps(s))
        for arm in ARMS:
            kinds = [op[K][arm]["kind"] for l in lives for op in l["ops"]]
            print(" selected_kinds", K, arm, json.dumps({k: kinds.count(k) for k in sorted(set(kinds))}))
        for f in fams:
            sub = [l for l in lives if l["family"] == f]
            print(" family", K, f, "n", len(sub), json.dumps(
                {f"{a}/{b}": round(float(np.median([lifetime_gm(l, K, a, b) for l in sub])), 4)
                 for a, b in (("rel", "trans"), ("trans", "feat"), ("feat", "gp"), ("rel", "gp"))}))
    s = summarize(lives, K_PRIMARY)
    print("VERDICT" if registered else "DEV_ONLY_NO_VERDICT", verdict(s) if registered else json.dumps(s))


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
    assert [sum(s[0] in ARM_KINDS[k] for s in grammar(lib)) for k in MODES] == [1, 15, 55, 71]
    xq = np.linspace(0.0, 1.0, K_PRIMARY)
    cands = fit_all(lib, xq, lib[2](lib[0](xq)))
    best = select(cands, "rel")
    assert best["kind"] == "pure_chain" and best["name"] == "m2 o m0" and best["loo"] < 1e-12, best["name"]
    assert select(cands, "trans")["loo"] > best["loo"]
    print("selftest OK")


def main(argv):
    t0 = time.process_time()
    if argv[0] == "selftest":
        selftest()
    elif argv[0] == "main":
        with open(os.path.join(HERE, BLIND_MODULE + ".py"), "rb") as fh:
            assert hashlib.sha256(fh.read()).hexdigest() == BLIND_SHA256, "blind module changed"
        report([run_lifetime(importlib.import_module(BLIND_MODULE), s) for s in MAIN_SEEDS], True)
    else:
        world = importlib.import_module(argv[1])
        if argv[0] == "validate":
            if not validate(world, VALIDATE_SEEDS):
                sys.exit(1)
        else:
            assert argv[0] == "dev" and argv[1] != BLIND_MODULE, "DEV never runs the blind module"
            report([run_lifetime(world, s) for s in DEV_SEEDS], False)
    print(f"cpu_s={time.process_time() - t0:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
