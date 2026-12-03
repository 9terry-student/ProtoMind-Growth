"""KILL-REP harness: experience-built response-bank transfer on a two-input exact tool.

Contract: mixdog_phase1_single_tool_004/docs/04_P1ST004_FOUNDATION_V4_KO.md (revision 4).
Modes: selftest | validate <module> | dev | main
Internal: worker <dev|main> <result> <token> | digest <module> | burn|quick|late <result> <token>
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import contextlib
import ctypes
import hashlib
import io
import importlib
import itertools
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import warnings

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import QhullError

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

K_GRID = (5, 8, 12, 16, 24, 32, 48)
N_OLD, N_NEW, N_OLD_Q, N_NEW_Q = 6, 4, 64, 48
GAMMA, NUGGET, HARM = 0.85, 1e-9, -0.50
LS_NEW = np.geomspace(0.05, 5.0, 11)
LS_BANK = np.geomspace(0.05, 5.0, 9)
LS_ARD = np.array([0.1, 0.3, 1.0, 3.5])

BLIND_MODULE, DEV_MODULE = "blind_tool_worlds_v4", "dev_tool_worlds_v4"
SEAL_SHA256 = {
    "blind_tool_worlds_v4.py": "2bcd5bba53e10de43a362285f12086a15933ef1dfa64fde77d2d4ec37a78180f",
    "blind_tool_worlds_v4_rationale.md": "df2bc41e419a394453c386262b29ba7c5dc25b6d8c102976a38e1c511028fa87",
}
JOB_USER_LIMIT = 471.0
DEV_USER_LIMIT = 500.0
CPU_EARLY_STOP, CPU_PUBLISH_CAP = 510.0, 540.0
MAIN_BASE, FOLLOW_BASE, DEV_BASE = 2403000, 2404000, 2405000
RUN_BASE = MAIN_BASE
N_S, N_N, POOL_N = 24, 16, 16
SELFTEST_ID = 2400010
VALIDATE_IDS = tuple(range(2400520, 2400536))
REGISTRY = os.path.join(HERE, "..", "..", "records", "SEED_REGISTRY.json")


def _grid(n):
    g = np.linspace(0.0, 1.0, n)
    return np.column_stack([np.repeat(g, n), np.tile(g, n)])


def r2_points(n):
    g = 1.324717957244746
    return (0.5 + np.arange(1, n + 1)[:, None] * np.array([1 / g, 1 / g**2])) % 1


EVAL = _grid(31)
XREF = _grid(21)
_CL = (1.0 - np.cos(np.pi * np.arange(6) / 5)) / 2.0
S0 = np.column_stack([np.repeat(_CL, 6), np.tile(_CL, 6)])
POOL_C = r2_points(1024)


def derive_seed(identifier):
    digest = hashlib.sha256(b"P1ST004-v4-lifetime|" + str(identifier).encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def panel_ids(base):
    return {"struct": [base + j for j in range(N_S)],
            "pool": [base + 100 + 16 * j + i for j in range(N_S) for i in range(POOL_N)],
            "ind": [base + 500 + 6 * j + i for j in range(N_S) for i in range(N_OLD)],
            "null": [base + 700 + 10 * m + i for m in range(N_N) for i in range(N_OLD + N_NEW)]}


class ExactTool:
    def __init__(self, operations):
        self.operations = tuple(operations)
        self.used = np.zeros(len(self.operations), dtype=np.int64)

    def query(self, index, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 2 or not np.all(np.isfinite(x)) or np.any((x < 0) | (x > 1)):
            raise RuntimeError("invalid query points")
        y = np.asarray(self.operations[index](x), dtype=np.float64)
        self.used[index] += len(x)
        if y.shape != (len(x),) or not np.all(np.isfinite(y)) or np.any((y < 0) | (y > 1)):
            raise RuntimeError("invalid exact-tool response")
        return y

    def require_counts(self, expected):
        if not np.array_equal(self.used, np.asarray(expected)):
            raise RuntimeError("query accounting mismatch")


def new_points(key):
    seed = int.from_bytes(hashlib.sha256(b"P1ST004-v4-newpoints|" + key.encode()).digest()[:8], "big")
    base = r2_points(N_NEW_Q)
    rng = np.random.default_rng(seed)
    while True:
        points = 0.02 + 0.96 * ((base + rng.random(2)) % 1)
        if all(np.linalg.svd(points[list(c)] - points[list(c)].mean(axis=0), compute_uv=False)[-1] >= 1e-3
               for c in itertools.combinations(range(5), 4)):
            return points


def dist(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


def matern52(d, ell):
    s = math.sqrt(5.0) * d / ell
    return (1.0 + s + s * s / 3.0) * np.exp(-s)


def gp_fit(u, y, grid, ard=False):
    """Matérn-5/2 GP, constant GLS mean, profile ML-II over the length-scale grid."""
    n = len(y)
    if ard:
        ells = np.array(list(itertools.product(grid, grid)))
        diff = u[:, None, :] - u[None, :, :]
        cov = matern52(np.sqrt(((diff[None] / ells[:, None, None, :]) ** 2).sum(-1)), 1.0)
    else:
        ells = np.asarray(grid)
        cov = matern52(dist(u, u)[None], ells[:, None, None])
    cov = cov + NUGGET * np.eye(n)
    try:
        chol = np.linalg.cholesky(cov)
        ok = np.ones(len(ells), dtype=bool)
    except np.linalg.LinAlgError:
        chol = np.zeros_like(cov)
        ok = np.zeros(len(ells), dtype=bool)
        for g in range(len(ells)):
            try:
                chol[g] = np.linalg.cholesky(cov[g])
                ok[g] = True
            except np.linalg.LinAlgError:
                pass
    idx = np.flatnonzero(ok)
    if not len(idx):
        return None
    try:
        sol = np.linalg.solve(cov[idx], np.broadcast_to(np.column_stack([np.ones(n), y]), (len(idx), n, 2)))
    except np.linalg.LinAlgError:
        return None
    mu = sol[:, :, 1].sum(1) / sol[:, :, 0].sum(1)
    alpha = sol[:, :, 1] - mu[:, None] * sol[:, :, 0]
    s2 = np.maximum(((y[None, :] - mu[:, None]) * alpha).sum(1) / n, 1e-300)
    loglik = -0.5 * n * np.log(s2) - np.log(np.diagonal(chol[idx], axis1=1, axis2=2)).sum(1)
    b = int(np.argmax(loglik))
    ell, m, a, u = ells[idx[b]], float(mu[b]), alpha[b], u.copy()
    if not (np.isfinite(m) and np.all(np.isfinite(a))):
        return None
    if ard:
        return lambda v: m + matern52(np.sqrt((((v[:, None, :] - u[None, :, :]) / ell) ** 2).sum(-1)), 1.0) @ a
    return lambda v: m + matern52(dist(v, u), ell) @ a


def cheb_basis(x, d):
    t = []
    for axis in range(2):
        u = 2.0 * x[:, axis] - 1.0
        col = [np.ones(len(x)), u]
        for _ in range(2, d + 1):
            col.append(2.0 * u * col[-1] - col[-2])
        t.append(col)
    return np.column_stack([t[0][i] * t[1][j] for i in range(d + 1) for j in range(d + 1 - i)])


def ols(a, y, leverage_check):
    try:
        u, s, vt = np.linalg.svd(a, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if s[0] <= 0 or s[-1] < 1e-10 * s[0]:
        return None
    if leverage_check and np.max((u * u).sum(1)) >= 1.0 - 1e-10:
        return None
    return vt.T @ ((u.T @ y) / s)


def noncollinear(x):
    return len(x) >= 4 and np.linalg.svd(x - x.mean(0), compute_uv=False)[-1] >= 1e-8


def tps_system(x):
    n = len(x)
    p = np.column_stack([np.ones(n), x])
    a = np.zeros((n + 3, n + 3))
    a[:n, :n] = dist(x, x) ** 3
    a[:n, n:] = p
    a[n:, :n] = p.T
    return a


def tps_fit(x, y):
    if not noncollinear(x):
        return None
    try:
        sol = np.linalg.solve(tps_system(x), np.concatenate([y, np.zeros(3)]))
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(sol)):
        return None
    n, x = len(x), x.copy()
    w, v = sol[:n], sol[n:]
    return lambda q: dist(q, x) ** 3 @ w + v[0] + q @ v[1:]


def tps_rippa(x, y):
    n = len(x)
    try:
        inv = np.linalg.inv(tps_system(x))
    except np.linalg.LinAlgError:
        return np.ones(n)
    r = np.abs((inv[:n, :n] @ y) / np.diag(inv)[:n])
    return r if np.all(np.isfinite(r)) else np.ones(n)


def lin_fit(x, y):
    if not noncollinear(x):
        return None
    try:
        lin, near = LinearNDInterpolator(x, y), NearestNDInterpolator(x, y)
    except QhullError:
        return None

    def predict(q):
        p = np.asarray(lin(q), dtype=np.float64).copy()
        bad = ~np.isfinite(p)
        if bad.any():
            p[bad] = near(q[bad])
        return p
    return predict


GEN_SPECS = ([(f"cheb_{d}", "cheb", d) for d in range(1, 8)]
             + [("lin_del", "lin", None), ("tps", "tps", None), ("gp_iso", "gp", LS_NEW), ("gp_ard", "gpard", None)])
BANK_SPECS = ([(f"cheb_{d}", "cheb", d) for d in range(1, 7)]
              + [("lin_del", "lin", None), ("tps", "tps", None), ("gp_iso", "gp", LS_BANK)])
DIR_SPECS = [("dir_mean_const", "dmean", None), ("dir_ridge(1e-1)", "ridge", 1e-1), ("dir_ridge(1e-3)", "ridge", 1e-3),
             ("dir_ridge(1e-6)", "ridge", 1e-6), ("dir_gp", "dgp", None), ("dir_resid", "dresid", None)]
GEN_ORDER = [s[0] for s in GEN_SPECS]
BANK_ORDER = [s[0] for s in BANK_SPECS]
DIR_ORDER = [s[0] for s in DIR_SPECS]
REP_ORDER = ([f"aff_man_{r}" for r in range(1, 6)] + [f"lin_man_{r}" for r in range(1, 6)]
             + ["rep_gp_1", "rep_gp_2", "rep_gp_rmax", "resid_gp_1", "resid_gp_2"])


def rep_specs(rmax):
    s = [(f"aff_man_{r}", "aff", r) for r in range(1, rmax + 1)]
    s += [(f"lin_man_{r}", "linman", r) for r in range(1, rmax + 1)]
    s += [("rep_gp_rmax" if r == rmax and r > 2 else f"rep_gp_{r}", "repgp", r)
          for r in sorted({r for r in (1, 2, rmax) if 1 <= r <= rmax})]
    s += [(f"resid_gp_{r}", "resid", r) for r in (1, 2) if r <= rmax]
    return s


def path_of(name):
    if name.startswith(("aff_man", "lin_man")):
        return 1
    if name.startswith("rep_gp"):
        return 2
    if name.startswith("resid_gp"):
        return 3
    raise ValueError(name)


def eligible(spec, ktr, rmax):
    _, kind, p = spec
    if kind == "cheb":
        return (p + 1) * (p + 2) // 2 <= ktr - 1
    if kind in ("lin", "tps"):
        return ktr >= 4
    if kind in ("gp", "gpard", "repgp", "ridge", "dgp", "dresid"):
        return ktr >= 3
    if kind == "aff":
        return 1 <= p <= min(rmax, ktr - 1)
    if kind == "linman":
        return 1 <= p <= rmax and p + 2 <= ktr - 1
    if kind == "resid":
        return 1 <= p <= min(rmax, ktr - 2)
    if kind == "dmean":
        return ktr >= 2
    raise ValueError(kind)


def fit(spec, x, y, f, cv):
    """Fit one candidate on training rows; returns predict(points, features) or None if singular."""
    _, kind, p = spec
    if kind == "cheb":
        c = ols(cheb_basis(x, p), y, cv)
        return None if c is None else (lambda q, g: cheb_basis(q, p) @ c)
    if kind in ("lin", "tps", "gp", "gpard"):
        m = {"lin": lambda: lin_fit(x, y), "tps": lambda: tps_fit(x, y),
             "gp": lambda: gp_fit(x, y, p), "gpard": lambda: gp_fit(x, y, LS_ARD, ard=True)}[kind]()
        return None if m is None else (lambda q, g: m(q))
    if kind == "aff":
        c = ols(f["Z"][:, :p], y - f["mbar"], cv)
        return None if c is None else (lambda q, g: g["mbar"] + g["Z"][:, :p] @ c)
    if kind == "linman":
        c = ols(np.column_stack([np.ones(len(y)), f["mbar"], f["Z"][:, :p]]), y, cv)
        return None if c is None else (lambda q, g: c[0] + c[1] * g["mbar"] + g["Z"][:, :p] @ c[2:])
    if kind == "repgp":
        m = gp_fit(f["Z"][:, :p], y, LS_NEW)
        return None if m is None else (lambda q, g: m(g["Z"][:, :p]))
    if kind == "resid":
        c = ols(f["Z"][:, :p], y - f["mbar"], cv)
        if c is None:
            return None
        m = gp_fit(x, y - f["mbar"] - f["Z"][:, :p] @ c, LS_NEW)
        return None if m is None else (lambda q, g: g["mbar"] + g["Z"][:, :p] @ c + m(q))
    if kind in ("dmean", "dresid"):
        c0 = float(np.mean(y - f["mbar"]))
        if kind == "dmean":
            return lambda q, g: g["mbar"] + c0
        m = gp_fit(x, y - f["mbar"] - c0, LS_NEW)
        return None if m is None else (lambda q, g: g["mbar"] + c0 + m(q))
    if kind == "ridge":
        mm, my = f["M"].mean(0), float(y.mean())
        mc = f["M"] - mm
        try:
            w = np.linalg.solve(mc.T @ mc + p * np.eye(mc.shape[1]), mc.T @ (y - my))
        except np.linalg.LinAlgError:
            return None
        return lambda q, g: my + (g["M"] - mm) @ w
    if kind == "dgp":
        m = gp_fit(f["M"], y, LS_NEW)
        return None if m is None else (lambda q, g: m(g["M"]))
    raise ValueError(kind)


def subset(f, rows):
    return None if f is None else {key: v[rows] for key, v in f.items()}


def folds(k, nfold):
    if nfold is None:
        return [np.array([i]) for i in range(k)]
    return [np.arange(j, k, nfold) for j in range(nfold)]


def new_folds(k):
    return folds(k, None if k <= 8 else 5)


def min_train(k, fl):
    return k - max(len(te) for te in fl)


def predict_checked(model, q, g):
    raw = np.asarray(model(q, g), dtype=np.float64)
    if raw.shape != (len(q),) or not np.all(np.isfinite(raw)):
        raise RuntimeError("non-finite or misshapen prediction")
    return np.clip(raw, 0.0, 1.0)


def fold_predict(spec, x, y, f, te):
    tr = np.setdiff1d(np.arange(len(y)), te)
    m = fit(spec, x[tr], y[tr], subset(f, tr), True)
    return None if m is None else predict_checked(m, x[te], subset(f, te))


def fold_predictions(spec, x, y, f, fl):
    out = np.empty(len(y))
    for te in fl:
        p = fold_predict(spec, x, y, f, te)
        if p is None:
            return None
        out[te] = p
    return out


def cv_rmse(spec, x, y, f, fl):
    p = fold_predictions(spec, x, y, f, fl)
    return math.inf if p is None else float(np.sqrt(np.mean((p - y) ** 2)))


def best(cvs, order):
    return min(cvs, key=lambda name: (cvs[name][0], order.index(name))) if cvs else None


def rmse(pred, truth):
    e = float(np.sqrt(np.mean((pred - truth) ** 2)))
    if not np.isfinite(e):
        raise RuntimeError("non-finite error")
    return e


def build_bank(query):
    """Adaptive self-checked storage of the six old operations, then the response coordinates z."""
    models, rho, kinds = [], [], []
    for i in range(N_OLD):
        s, y = S0.copy(), query(i, S0)
        avail = np.ones(len(POOL_C), dtype=bool)
        for _ in range(4):
            r = tps_rippa(s, y)
            dcs = dist(POOL_C, s)
            w = np.maximum(r[np.argmin(dcs, axis=1)], 1e-6)
            dmin = dcs.min(1)
            pick = []
            for _ in range(7):
                c = int(np.argmax(np.where(avail, w * dmin, -np.inf)))
                pick.append(c)
                avail[c] = False
                dmin = np.minimum(dmin, np.sqrt(((POOL_C - POOL_C[c]) ** 2).sum(1)))
            q = POOL_C[pick]
            s, y = np.vstack([s, q]), np.concatenate([y, query(i, q)])
        fl = folds(len(y), 4)
        cvs = {sp[0]: (cv_rmse(sp, s, y, None, fl), sp) for sp in BANK_SPECS if eligible(sp, min_train(len(y), fl), 0)}
        name = best(cvs, BANK_ORDER)
        model = fit(cvs[name][1], s, y, None, False)
        if not np.isfinite(cvs[name][0]) or model is None:
            raise RuntimeError("no storable model for an old operation")
        models.append(model)
        rho.append(cvs[name][0])
        kinds.append(name)
    resp = np.column_stack([predict_checked(m, XREF, None) for m in models])
    _, sig, vt = np.linalg.svd(resp - resp.mean(1, keepdims=True), full_matrices=False)
    rmax = 0 if sig[0] <= 1e-10 else int(np.sum(sig > 1e-4 * sig[0]))
    return {"models": models, "rho": rho, "kinds": kinds, "sigma": sig, "V": vt.T, "rmax": rmax, "cache": {}}


def bank_features(bank, q):
    m = np.column_stack([predict_checked(f, q, None) for f in bank["models"]])
    mbar = m.mean(1)
    r = bank["rmax"]
    z = (m - mbar[:, None]) @ bank["V"][:, :r] * (math.sqrt(len(XREF)) / bank["sigma"][:r])
    return {"M": m, "mbar": mbar, "Z": z}


def eval_features(bank):
    if "E" not in bank["cache"]:
        bank["cache"]["E"] = bank_features(bank, EVAL)
    return bank["cache"]["E"]


def gen_path(x, y):
    out = []
    for k in K_GRID:
        fl = new_folds(k)
        cvs = {s[0]: (cv_rmse(s, x[:k], y[:k], None, fl), s) for s in GEN_SPECS if eligible(s, min_train(k, fl), 0)}
        name = best(cvs, GEN_ORDER)
        model = fit(cvs[name][1], x[:k], y[:k], None, False)
        if not np.isfinite(cvs[name][0]) or model is None:
            raise RuntimeError("G-GEN has no usable candidate")
        out.append({"name": name, "cv": cvs[name][0], "pred": predict_checked(model, EVAL, None)})
    return out


def bank_steps(x, y, fq, specs, rmax):
    steps = []
    for k in K_GRID:
        fl, rows = new_folds(k), np.arange(k)
        fk = subset(fq, rows)
        steps.append({"k": k, "cvs": {s[0]: (cv_rmse(s, x[:k], y[:k], fk, fl), s)
                                      for s in specs if eligible(s, min_train(k, fl), rmax)}})
    return steps


def choose(step, gen, x, y, fq, fe, allow, order, cache):
    cvs = {name: v for name, v in step["cvs"].items() if allow(name)}
    name = best(cvs, order)
    if name is None or not cvs[name][0] <= GAMMA * gen["cv"]:
        return gen["name"], gen["pred"]
    if name not in cache:
        k = step["k"]
        model = fit(cvs[name][1], x[:k], y[:k], subset(fq, np.arange(k)), False)
        if model is None:
            raise RuntimeError(f"final fit failed for {name}")
        cache[name] = predict_checked(model, EVAL, fe)
    return name, cache[name]


def run_focal(key, old_ops, new_ops, donors, with_direct, ablate, n_eval=N_NEW, keep_pred=False):
    tool = ExactTool(list(old_ops) + list(new_ops)[:n_eval])
    own = build_bank(tool.query)
    arms = [("L-REP", own, "rep")] + ([("L-DIRECT", own, "dir")] if with_direct else [])
    arms += [(name, bank, "rep") for name, bank in donors.items() if bank is not None]
    ops = []
    for o in range(n_eval):
        x = new_points(f"{key}|new{o}")
        y = tool.query(N_OLD + o, x)
        truth = np.asarray(new_ops[o](EVAL), dtype=np.float64)
        if (truth.shape != (len(EVAL),) or not np.all(np.isfinite(truth)) or truth.min() < 0.0 or truth.max() > 1.0
                or truth.std() < 0.05):
            raise RuntimeError("scored operation violates the tool contract")
        gen = gen_path(x, y)
        err = {"G-GEN": [rmse(g["pred"], truth) for g in gen]}
        route = {"G-GEN": [g["name"] for g in gen]}
        pred = {"G-GEN": [g["pred"] for g in gen]}
        for name, bank, menu in arms:
            fq, fe = bank_features(bank, x), eval_features(bank)
            specs, order = (rep_specs(bank["rmax"]), REP_ORDER) if menu == "rep" else (DIR_SPECS, DIR_ORDER)
            steps = bank_steps(x, y, fq, specs, bank["rmax"])
            variants = [(name, lambda nm: True)]
            if ablate and name == "L-REP":
                variants += [("L-REP-LIN", lambda nm: path_of(nm) == 1), ("L-REP-NL", lambda nm: path_of(nm) == 2)]
            cache = [{} for _ in K_GRID]
            for vname, allow in variants:
                picks = [choose(st, gen[i], x, y, fq, fe, allow, order, cache[i]) for i, st in enumerate(steps)]
                err[vname] = [rmse(p, truth) for _, p in picks]
                route[vname] = [nm for nm, _ in picks]
                pred[vname] = [p for _, p in picks]
        ops.append({"std": float(truth.std()), "err": err, "route": route, **({"pred": pred} if keep_pred else {})})
    tool.require_counts([N_OLD_Q] * N_OLD + [N_NEW_Q] * n_eval)
    return own, ops


def load(world, ident):
    life = world.make_lifetime(derive_seed(ident))
    if (not isinstance(life, dict) or len(life.get("old", ())) != N_OLD or len(life.get("new", ())) != N_NEW
            or not isinstance(life.get("family"), str)
            or not all(callable(f) for f in list(life["old"]) + list(life["new"]))):
        raise RuntimeError(f"lifetime interface violation at id {ident}")
    return life


def donor_bank(ops):
    tool = ExactTool(ops)
    bank = build_bank(tool.query)
    tool.require_counts([N_OLD_Q] * N_OLD)
    return bank


def assemble_structured(world, base, j):
    """Evaluator-side assembly: focal lifetime plus the operations of the three donor banks."""
    ident = base + j
    life = load(world, ident)
    diff = same = None
    for i in range(POOL_N):
        pid = base + 100 + 16 * j + i
        fam = load(world, pid)["family"]
        if diff is None and fam != life["family"]:
            diff = (pid, fam)
        if same is None and fam == life["family"]:
            same = (pid, fam)
        if diff and same:
            break
    ind = [load(world, base + 500 + 6 * j + i) for i in range(N_OLD)]
    donor_ops = {"CTRL-DIFF": load(world, diff[0])["old"] if diff else None,
                 "CTRL-SAME": load(world, same[0])["old"] if same else None,
                 "CTRL-IND": [lf["old"][0] for lf in ind]}
    meta = {"diff": list(diff) if diff else None, "same": list(same) if same else None,
            "ind_families": [lf["family"] for lf in ind]}
    return life, donor_ops, meta


def evaluate_structured(key, life, donor_ops, n_eval=N_NEW, keep_pred=False):
    donors = {arm: (donor_bank(ops) if ops is not None else None) for arm, ops in donor_ops.items()}
    own, ops = run_focal(key, life["old"], life["new"], donors, True, True, n_eval=n_eval, keep_pred=keep_pred)
    return own, donors, ops


def run_structured(world, base, j):
    ident = base + j
    life, donor_ops, meta = assemble_structured(world, base, j)
    own, donors, ops = evaluate_structured(f"S{ident}", life, donor_ops)
    return {"kind": "structured", "id": ident, "family": life["family"], **meta, "rmax": own["rmax"], "rho": own["rho"],
            "bank_kinds": own["kinds"], "donor_rmax": {a: b["rmax"] for a, b in donors.items() if b is not None},
            "focal_queries": N_OLD * N_OLD_Q + N_NEW * N_NEW_Q,
            "aux_queries": N_OLD * N_OLD_Q * sum(b is not None for b in donors.values()), "ops": ops}


def run_null(world, base, m):
    ids = [base + 700 + 10 * m + i for i in range(N_OLD + N_NEW)]
    lives = [load(world, s) for s in ids]
    srcs = [lf["old"][0] for lf in lives]
    own, ops = run_focal(f"N{ids[0]}", srcs[:N_OLD], srcs[N_OLD:], {}, False, False)
    return {"kind": "null", "id": ids[0], "source_families": [lf["family"] for lf in lives], "rmax": own["rmax"],
            "rho": own["rho"], "bank_kinds": own["kinds"], "focal_queries": N_OLD * N_OLD_Q + N_NEW * N_NEW_Q,
            "aux_queries": 0, "ops": ops}


def persistent(errors, scale):
    return np.maximum.accumulate((np.asarray(errors, dtype=np.float64) / scale)[::-1])[::-1]


def q_needed(errors, scale, eps):
    """Interval-censored query count (lo, hi]; hi is None when eps is not reached by the last budget."""
    hit = np.flatnonzero(persistent(errors, scale) <= eps)
    if not len(hit):
        return float(K_GRID[-1]), None
    i = int(hit[0])
    return (float(K_GRID[i - 1]) if i else 0.0), float(K_GRID[i])


def interval_median(pairs):
    lo = float(np.median([p[0] for p in pairs]))
    hi = float(np.median([math.inf if p[1] is None else p[1] for p in pairs]))
    return {"lo": lo, "hi": None if hi == math.inf else hi}


def integrated_error(errors, scale):
    errors = np.asarray(errors, dtype=np.float64)
    if errors.shape != (len(K_GRID),) or not np.all(np.isfinite(errors)) or np.any(errors < 0):
        raise RuntimeError("invalid error curve")
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("invalid scale")
    logs = np.log2(np.clip(persistent(errors, scale), 1e-3, 2.0))
    t = np.log2(np.asarray(K_GRID, dtype=np.float64))
    return float(np.sum((logs[:-1] + logs[1:]) * np.diff(t) / 2) / (t[-1] - t[0]))


def median_ci_rank(n):
    k, cdf = 0, 0
    while k <= n:
        cdf += math.comb(n, k)
        if 40 * cdf > 2**n:
            return k
        k += 1
    return k


def statistics(values):
    x = np.sort(np.asarray(values, dtype=np.float64))
    if not np.all(np.isfinite(x)):
        raise RuntimeError("invalid contrast")
    k = median_ci_rank(len(x))
    if not k:
        return {"n": len(x), "med": float(np.median(x)) if len(x) else None,
                "ci_lo": None, "ci_hi": None}
    return {"n": len(x), "med": float(np.median(x)), "ci_lo": float(x[k - 1]),
            "ci_hi": float(x[-k])}


def verdict(g, d, ind, null, harm_struct, harm_null):
    if g["n"] != 24 or ind["n"] != 24 or null["n"] != 16 or not 0 <= d["n"] <= 24:
        raise RuntimeError("incomplete panel")
    for s in (g, ind, null) + ((d,) if d["n"] >= 18 else ()):
        if not all(np.isfinite(s[key]) for key in ("med", "ci_lo", "ci_hi")):
            raise RuntimeError("invalid statistics")
        if not s["ci_lo"] <= s["med"] <= s["ci_hi"]:
            raise RuntimeError("invalid confidence interval")
    if not 0 <= harm_struct <= 96 or not 0 <= harm_null <= 64:
        raise RuntimeError("invalid harm count")
    if null["ci_lo"] >= 0.50:
        return "CONTROL_FAILURE"
    if (g["med"] >= 1 and g["ci_lo"] > 0 and harm_struct <= 14
            and d["n"] >= 18 and d["med"] >= 0.60 and d["ci_lo"] > 0
            and ind["med"] >= 0.60 and ind["ci_lo"] > 0
            and null["med"] >= -0.10 and null["ci_lo"] >= -0.25 and harm_null <= 9
            and null["med"] <= 0.25 and null["ci_hi"] <= 0.50):
        return "PASS"
    if (g["ci_hi"] <= 0.35 or (d["n"] >= 18 and d["ci_hi"] <= 0.25)
            or ind["ci_hi"] <= 0.25 or null["ci_hi"] <= -0.25):
        return "KILL"
    return "INCONCLUSIVE"


def arm_integral(op, arm):
    return integrated_error(op["err"][arm], op["std"])


def life_delta(rec, a, b):
    if a not in rec["ops"][0]["err"] or b not in rec["ops"][0]["err"]:
        return None
    return float(np.mean([arm_integral(op, b) - arm_integral(op, a) for op in rec["ops"]]))


CONTRASTS = {"G": ("structured", "L-REP", "G-GEN"), "D": ("structured", "L-REP", "CTRL-DIFF"),
             "I": ("structured", "L-REP", "CTRL-IND"), "NULL": ("null", "L-REP", "G-GEN"),
             "S": ("structured", "L-REP", "CTRL-SAME"), "E": ("structured", "L-REP", "L-DIRECT"),
             "LIN": ("structured", "L-REP-LIN", "G-GEN"), "NL": ("structured", "L-REP-NL", "G-GEN"),
             "DIRECT_vs_GEN": ("structured", "L-DIRECT", "G-GEN")}


def summarize(records):
    by_kind = {k: [r for r in records if r["kind"] == k] for k in ("structured", "null")}
    con = {name: [v for v in (life_delta(r, a, b) for r in by_kind[kind]) if v is not None]
           for name, (kind, a, b) in CONTRASTS.items()}

    def harm(rs):
        return sum(1 for r in rs for op in r["ops"] if arm_integral(op, "G-GEN") - arm_integral(op, "L-REP") <= HARM)
    routes = {}
    for kind, rs in by_kind.items():
        counts = [[0, 0, 0, 0] for _ in K_GRID]
        for r in rs:
            for op in r["ops"]:
                for i, name in enumerate(op["route"]["L-REP"]):
                    counts[i][0 if name in GEN_ORDER else path_of(name)] += 1
        routes[kind] = counts
    queries = {}
    for kind, rs in by_kind.items():
        queries[kind] = {}
        for a in ("G-GEN", "L-REP", "L-DIRECT", "CTRL-DIFF", "CTRL-SAME", "CTRL-IND"):
            ops = [op for r in rs for op in r["ops"] if a in op["err"]]
            if ops:
                q = {f"Q_needed@{eps:g}": interval_median([q_needed(op["err"][a], op["std"], eps) for op in ops])
                     for eps in (3e-2, 1e-2, 1e-3)}
                q["Q_match_gen48"] = interval_median([q_needed(op["err"][a], op["std"],
                                                               persistent(op["err"]["G-GEN"], op["std"])[-1])
                                                      for op in ops])
                queries[kind][a] = q
    family = {}
    for r in by_kind["structured"]:
        family.setdefault(r["family"], []).append(life_delta(r, "L-REP", "G-GEN"))
    return {"stats": {k: statistics(v) for k, v in con.items()}, "contrasts": con,
            "harm_struct": harm(by_kind["structured"]), "harm_null": harm(by_kind["null"]), "routes": routes,
            "query_efficiency": queries,
            "family_median_G": {f: float(np.median(v)) for f, v in sorted(family.items())}}


def fmt(s):
    if s["med"] is None:
        return f"n={s['n']} med=NA"
    if s["ci_lo"] is None:
        return f"n={s['n']} med={s['med']:+.3f} ci=NA"
    return f"n={s['n']} med={s['med']:+.3f} ci=[{s['ci_lo']:+.3f}, {s['ci_hi']:+.3f}]"


def render(result, dev):
    s, st = result["summary"], result["summary"]["stats"]
    lines = [f"mode={result['mode']} base={result['base']} lifetimes={len(result['records'])}"]
    for r in result["records"]:
        tag = r["family"] if r["kind"] == "structured" else "sources=" + ",".join(r["source_families"])
        deltas = " ".join(f"{name}={life_delta(r, a, b):+.3f}" for name, (kind, a, b) in CONTRASTS.items()
                          if kind == r["kind"] and life_delta(r, a, b) is not None)
        lines.append(f"{r['kind']} id={r['id']} [{tag}] rmax={r['rmax']} {deltas}")
    lines += [f"{name}: {fmt(st[name])}" for name in CONTRASTS]
    lines.append(f"harm_struct={s['harm_struct']}/96 harm_null={s['harm_null']}/64")
    for kind, counts in s["routes"].items():
        lines.append(f"L-REP route counts {kind} (gen,path1,path2,path3) per k {list(K_GRID)}: {counts}")
    lines.append(f"queries focal={result['queries']['focal']} auxiliary={result['queries']['aux']}")
    lines.append(f"worker_process_cpu_s={result['worker_process_cpu_s']:.2f} "
                 f"max_lifetime_cpu_s={result['max_lifetime_cpu_s']:.2f}")
    for kind, arms in s["query_efficiency"].items():
        for arm, q in arms.items():
            lines.append(f"secondary {kind} {arm} median interval: " + " ".join(
                f"{key}=({val['lo']:g}, {'inf)' if val['hi'] is None else format(val['hi'], 'g') + ']'}"
                for key, val in q.items()))
    lines.append("secondary family median G (evaluator-only): "
                 + " ".join(f"{f}={m:+.3f}" for f, m in s["family_median_G"].items()))
    v = verdict(st["G"], st["D"], st["I"], st["NULL"], s["harm_struct"], s["harm_null"])
    if v != "CONTROL_FAILURE" and not (st["NULL"]["med"] <= 0.25 and st["NULL"]["ci_hi"] <= 0.50):
        lines.append("flag: NULL_UPPER_BLOCKED_PASS")
    if v.startswith("PASS"):
        sm, em = st["S"], st["E"]
        lifetime_specific = sm["n"] >= 18 and sm["ci_lo"] is not None and sm["ci_lo"] > 0 and sm["med"] >= 0.25
        lines.append("claim: whole-pipeline transfer from the experience-built response bank (docs/04 §6.5)")
        lines.append("claim scope: lifetime-specific gain supported" if lifetime_specific else
                     "claim scope: self bank beat a different-family bank and an independent bank; "
                     "lifetime specificity unresolved")
        menu = em["ci_lo"] is not None and em["ci_lo"] > 0 and em["med"] >= 0.25
        lines.append("menu comparison: the specified REP readout menu beat the specified DIRECT menu on the same bank"
                     if menu else "menu comparison: REP menu not shown better than DIRECT menu")
    else:
        lines.append("no primary claim: verdict is not PASS; S and E above are secondary comparisons only")
    lines.append("embedding necessity: not tested")
    return lines, v + (" (DEV, non-binding)" if dev else "")


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o))


def write_result(path, payload):
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, default=_jsonable, allow_nan=False)
    os.replace(path + ".tmp", path)


def check_seal(expected=None, folder=HERE):
    expected = SEAL_SHA256 if expected is None else expected
    names = {f"{BLIND_MODULE}.py", f"{BLIND_MODULE}_rationale.md"}
    if set(expected) != names:
        return False
    for name in names:
        try:
            with open(os.path.join(folder, name), "rb") as fh:
                if hashlib.sha256(fh.read()).hexdigest() != expected[name]:
                    return False
        except OSError:
            return False
    return True


def main_preflight(out, seal_ok):
    if seal_ok and JOB_USER_LIMIT is not None:
        return True
    publish(out, ["VERDICT: INVALID/INCOMPLETE (not preregistered: seal hashes unreadable, unset or mismatched, "
                  "or job user limit unset)"])
    return False


def worker(mode, result_path, token):
    t0 = time.process_time()
    expected = {"main": JOB_USER_LIMIT, "dev": DEV_USER_LIMIT}.get(mode)
    limit = own_job_user_limit()
    if expected is None or limit is None or abs(limit - expected) > 1e-6:
        raise RuntimeError("worker must run inside the supervisor job with the frozen user-CPU quota")
    if mode == "main":
        if not check_seal():
            raise RuntimeError("seal hash mismatch")
        world, base = importlib.import_module(BLIND_MODULE), RUN_BASE
    elif mode == "dev":
        world, base = importlib.import_module(DEV_MODULE), DEV_BASE
    else:
        raise RuntimeError(f"unknown worker mode {mode}")
    records = []
    jobs = [("structured", j) for j in range(N_S)] + [("null", m) for m in range(N_N)]
    for kind, n in jobs:
        c = time.process_time()
        rec = run_structured(world, base, n) if kind == "structured" else run_null(world, base, n)
        rec["cpu_s"] = time.process_time() - c
        records.append(rec)
        print(f"{kind} {n} id={rec['id']} cpu_s={rec['cpu_s']:.2f} total_cpu_s={time.process_time() - t0:.2f}",
              flush=True)
    write_result(result_path, {
        "token": token, "complete": True, "mode": mode, "base": base, "records": records,
        "summary": summarize(records),
        "queries": {"focal": sum(r["focal_queries"] for r in records), "aux": sum(r["aux_queries"] for r in records)},
        "worker_process_cpu_s": time.process_time() - t0, "max_lifetime_cpu_s": max(r["cpu_s"] for r in records)})
    return 0


def mock_worker(mode, result_path, token):
    if mode == "crash":
        raise RuntimeError("non-finite or misshapen prediction")
    if mode in ("quick", "late"):
        write_result(result_path, {"token": token, "complete": True, "mock_verdict": "PASS"})
    while mode in ("burn", "late"):
        pass
    return 0


def own_job_user_limit():
    k32 = _kernel32()
    info, size = _JobLimits(), ctypes.c_uint32()
    if not k32.QueryInformationJobObject(None, 2, ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(size)):
        return None
    return info.PerJobUserTimeLimit * 1e-7 if info.LimitFlags & 0x4 else None


class _JobLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32), ("SchedulingClass", ctypes.c_uint32)]


def _kernel32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = ctypes.c_void_p
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_ulonglong)] * 4
    k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.QueryInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
                                            ctypes.POINTER(ctypes.c_uint32)]
    return k


def _process_cpu(k32, handle):
    t = [ctypes.c_ulonglong() for _ in range(4)]
    if not k32.GetProcessTimes(handle, *[ctypes.byref(v) for v in t]):
        raise OSError(ctypes.get_last_error(), "GetProcessTimes failed")
    return t[3].value * 1e-7, t[2].value * 1e-7


STATUS_QUOTA_EXCEEDED = 0xC0000044


def publish(out_path, lines):
    with open(out_path + ".tmp", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(out_path + ".tmp", out_path)
    print("\n".join(lines), flush=True)


def supervise(worker_args, out_path, user_limit, early_stop, publish_cap, render_fn, cpu_origin=0.0, raw_out=None):
    """Start the worker suspended inside a user-CPU-quota job; this process alone publishes one final record.

    Supervisor CPU is charged from cpu_origin (0.0 = process start) up to the publication decision.
    """
    k32 = _kernel32()
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtResumeProcess.argtypes = [ctypes.c_void_p]
    ntdll.NtResumeProcess.restype = ctypes.c_long
    token = os.urandom(16).hex()
    result_path = os.path.join(tempfile.gettempdir(), f"kill_rep_{token}.json")
    log_path = os.path.join(tempfile.gettempdir(), f"kill_rep_{token}.log")
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__)] + list(worker_args)
                                + [result_path, token], stdout=log, stderr=subprocess.STDOUT,
                                creationflags=0x00000004)
    handle = int(proc._handle)
    job = k32.CreateJobObjectW(None, None)
    limits = _JobLimits(PerJobUserTimeLimit=int(round(user_limit * 1e7)), LimitFlags=0x4)
    reason, present_at_kill = None, None
    if not (job and k32.SetInformationJobObject(job, 2, ctypes.byref(limits), ctypes.sizeof(limits))
            and k32.AssignProcessToJobObject(job, handle) and ntdll.NtResumeProcess(handle) == 0):
        k32.TerminateProcess(handle, 3)
        reason = "job_assignment_failed"
    while reason is None and proc.poll() is None:
        user, kernel = _process_cpu(k32, handle)
        if user + kernel + time.process_time() - cpu_origin >= early_stop:
            present_at_kill = os.path.exists(result_path)
            k32.TerminateProcess(handle, 3)
            reason = "cpu_stop"
            break
        time.sleep(0.5)
    proc.wait()
    user, kernel = _process_cpu(k32, handle)
    if job:
        k32.CloseHandle(job)
    result = None
    if reason is None and proc.returncode == STATUS_QUOTA_EXCEEDED:
        reason = "job_user_quota"
    elif reason is None and proc.returncode != 0:
        reason = f"worker_exit_{proc.returncode}"
    if reason is None:
        try:
            with open(result_path, encoding="utf-8") as fh:
                result = json.load(fh)
        except (OSError, ValueError):
            result = None
        if not result or result.get("token") != token or result.get("complete") is not True:
            reason, result = "result_missing", None
    body, v, detail = [], None, []
    if reason is None:
        try:
            body, v = render_fn(result)
        except Exception:
            reason, detail = "render_error", traceback.format_exc().rstrip("\n").splitlines()
    with open(log_path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().rstrip("\n").splitlines() + detail
    pending = raw_out + ".pending" if raw_out and reason is None else None
    if pending:
        try:
            shutil.copyfile(result_path, pending)
        except OSError:
            reason = "raw_prepare_failed"
    sup = time.process_time() - cpu_origin
    total = user + kernel + sup
    if reason is None and total > publish_cap:
        reason = "over_budget"
    if reason is None and pending:
        try:
            os.replace(pending, raw_out)
        except OSError:
            reason = "raw_promotion_failed"
    promoted = reason is None and pending is not None
    if pending and os.path.exists(pending):
        try:
            os.remove(pending)
        except OSError:
            lines.append(f"raw_pending_cleanup_failed={pending}")
    lines += [f"raw_artifact={'promoted' if promoted else 'not_written'}", f"worker_cpu_user_s={user:.3f}", f"worker_cpu_kernel_s={kernel:.3f}",
              f"kappa={kernel / user if user > 0 else float('nan'):.4f}", f"supervisor_cpu_s={sup:.3f}",
              f"total_cpu_s={total:.3f}", f"job_user_limit_s={user_limit}", f"early_stop_s={early_stop}",
              f"publish_cap_s={publish_cap}"]
    if reason is None:
        lines += body
        final = f"VERDICT: {v}"
    else:
        final = f"VERDICT: INVALID/INCOMPLETE ({reason})"
    publish(out_path, lines + [final])
    return {"final": final, "result": result if reason is None else None, "user": user, "kernel": kernel,
            "present_at_kill": present_at_kill}


def run_supervised(mode):
    out = os.path.join(HERE, f"kill_rep_{mode}_output.txt")
    if mode == "main" and not main_preflight(out, check_seal()):
        return 1
    limit = JOB_USER_LIMIT if mode == "main" else DEV_USER_LIMIT
    res = supervise(["worker", mode], out, limit, CPU_EARLY_STOP, CPU_PUBLISH_CAP,
                    lambda r: render(r, mode == "dev"), raw_out=os.path.join(HERE, f"kill_rep_{mode}_raw.json"))
    return 1 if res["final"].startswith("VERDICT: INVALID") else 0


def eval_snapshot(world, ids):
    snap = {}
    for ident in ids:
        life = load(world, ident)
        snap[ident] = (life["family"], [np.asarray(f(EVAL)) for f in list(life["old"]) + list(life["new"])])
    return snap


def snapshot_digest(snap, ids):
    h = hashlib.sha256()
    for ident in ids:
        fam, ys = snap[ident]
        h.update(fam.encode())
        for y in ys:
            h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()


def validate(module):
    if module not in (BLIND_MODULE, DEV_MODULE):
        raise SystemExit(f"validate accepts only {BLIND_MODULE} or {DEV_MODULE}")
    return guarded_validate(lambda: importlib.import_module(module), module, module == BLIND_MODULE)


def guarded_validate(get_world, module, private):
    """For the sealed module, all output it emits (stdout, stderr, warnings) is discarded; only harness lines print."""
    if not private:
        passed, lines = validate_world(get_world(), module, False)
    else:
        sink = io.StringIO()
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                passed, lines = validate_world(get_world(), module, True)
        except Exception:
            passed, lines = False, ["VALIDATE: FAIL (error inside the sealed module; details withheld)"]
    print("\n".join(lines))
    return passed


def validate_world(world, module, private):
    ids = list(VALIDATE_IDS)
    a, b = eval_snapshot(world, ids), eval_snapshot(world, ids[::-1])
    ys = [y for i in ids for y in a[i][1]]
    other = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "digest", module],
                           capture_output=True, text=True)
    design = np.column_stack([np.ones(len(EVAL)), EVAL])
    shapes = all(y.shape == (len(EVAL),) and y.dtype == np.float64 for y in ys)
    finite = shapes and all(np.all(np.isfinite(y)) and y.min() >= 0.0 and y.max() <= 1.0 for y in ys)
    std_min = min(float(y.std()) for y in ys) if finite else float("nan")
    nonaffine = min(float(np.std(y - design @ np.linalg.lstsq(design, y, rcond=None)[0]) / y.std())
                    for y in ys) if finite and std_min > 0 else float("nan")
    eval_ms = []
    for ident in ids:
        life = load(world, ident)
        fs = list(life["old"]) + list(life["new"])
        best_t = math.inf
        for _ in range(5):
            t = time.perf_counter()
            for f in fs:
                f(EVAL)
            best_t = min(best_t, time.perf_counter() - t)
        eval_ms.append(1e3 * best_t)
    checks = {
        "interface_shape_float64": shapes,
        "determinism_in_process": all(a[i][0] == b[i][0] and all(np.array_equal(p, q) for p, q in zip(a[i][1], b[i][1]))
                                      for i in ids),
        "determinism_cross_process": other.returncode == 0 and other.stdout.strip() == snapshot_digest(a, ids),
        "finite_in_unit_interval": finite,
        "std_min>=0.05": std_min >= 0.05,
        "nonaffine_ratio>=1e-3": nonaffine >= 1e-3,
        "eval_ms<=50": max(eval_ms) <= 50.0,
    }
    lines = [f"validate module={module} ids={ids[0]}-{ids[-1]}"]
    lines += [f"{'OK' if ok else 'FAIL'} {name}" for name, ok in checks.items()]
    if not private:
        lines.append(f"diagnostic std_min={std_min:.4f} nonaffine_min={nonaffine:.4f} eval_ms_max={max(eval_ms):.2f} "
                     f"distinct_families={len({a[i][0] for i in ids})}")
    passed = all(checks.values())
    lines.append("VALIDATE: OK" if passed else "VALIDATE: FAIL")
    return passed, lines


def _registry_ranges(obj):
    return [(int(lo), int(hi or lo)) for lo, hi in
            re.findall(r"(?<!\d)(\d{6,7})(?:-(\d{6,7}))?(?!\d)", json.dumps(obj))]


def seed_collision_check():
    with open(REGISTRY, encoding="utf-8") as fh:
        reg = json.load(fh)
    prior_all = [r for key, val in reg.items() if key not in ("collision_check", "v4_kill_rep_assignments")
                 for r in _registry_ranges(val)]
    prior_assigned = [r for key in ("kill_probe_assignments", "development_assignments", "reviewer_probe_assignments",
                                    "p1st004_reserved_reporting") for r in _registry_ranges(reg.get(key, {}))]
    for b in (MAIN_BASE, FOLLOW_BASE, DEV_BASE):
        flat = list(itertools.chain(*panel_ids(b).values()))
        assert len(flat) == len(set(flat)), "duplicate id across roles within a panel"
    panels = [set(itertools.chain(*panel_ids(b).values())) for b in (MAIN_BASE, FOLLOW_BASE, DEV_BASE)]
    small = {SELFTEST_ID, *VALIDATE_IDS}
    sets = panels + [small]
    union = set().union(*sets)
    assert sum(len(s) for s in sets) == len(union), "seed blocks overlap"
    assert not any(lo <= x <= hi for s in panels for x in s for lo, hi in prior_all), "panel seed in prior range"
    assert not any(lo <= x <= hi for x in small for lo, hi in prior_assigned), "small seed already assigned"
    assert len({derive_seed(x) for x in union}) == len(union), "derive_seed collision"
    return len(union)


def _analytic(a, b, c):
    return lambda q: 0.5 + 0.35 * np.sin(np.pi * (a * q[:, 0] + b * q[:, 1]) + c)


def _mock_supervise(mode, render_fn=None, pending_left=False, **kw):
    out = os.path.join(tempfile.gettempdir(), f"kill_rep_selftest_{mode}_{os.urandom(4).hex()}.txt")
    args = dict(user_limit=60.0, early_stop=30.0, publish_cap=60.0)
    args.update(kw)
    raw = out[:-4] + "_raw.json"
    publish(out, ["VERDICT: PASS (stale record from an earlier run)"])
    res = supervise([mode], out, args["user_limit"], args["early_stop"], args["publish_cap"],
                    render_fn or (lambda r: ([], r["mock_verdict"])), cpu_origin=time.process_time(), raw_out=raw)
    with open(out, encoding="utf-8") as fh:
        text = fh.read()
    verdict_lines = [ln for ln in text.splitlines() if ln.startswith("VERDICT:")]
    assert len(verdict_lines) == 1 and verdict_lines[0] == res["final"], (mode, verdict_lines)
    assert os.path.exists(raw + ".pending") == pending_left
    assert ("raw_pending_cleanup_failed=" in text) == pending_left
    res["raw"] = raw
    valid = not res["final"].startswith("VERDICT: INVALID")
    assert os.path.exists(raw) == valid, (mode, res["final"])
    if valid:
        with open(raw, encoding="utf-8") as fh:
            assert json.load(fh)["complete"] is True
    return res


def _burn_render(seconds):
    def render_fn(res):
        t = time.process_time()
        while time.process_time() - t < seconds:
            pass
        return [], res["mock_verdict"]
    return render_fn


class _SelftestWorld:
    """Synthetic two-family world for the assembly test; not a generator draw."""

    def __init__(self, perturb_seed=None):
        self.perturb_seed = perturb_seed

    def make_lifetime(self, seed):
        rng = np.random.default_rng(seed)
        fam = int(rng.integers(2))
        ops = [_analytic(1.0, 0.6, float(c)) if fam == 0 else _analytic(0.3, 1.2, float(c))
               for c in rng.uniform(0.0, 3.0, N_OLD + N_NEW)]
        old = ops[:N_OLD]
        if seed == self.perturb_seed:
            old = [_analytic(0.2, 1.3, float(c)) for c in rng.uniform(0.0, 3.0, N_OLD)]
        return {"old": old, "new": ops[N_OLD:], "family": f"f{fam}"}


class _RaisingWorld:
    def make_lifetime(self, seed):
        warnings.warn("generator-internal warning", RuntimeWarning)
        print("generator-internal stdout")
        print("generator-internal stderr", file=sys.stderr)
        raise ValueError("generator-internal detail")


def selftest():
    t0 = time.process_time()
    log = []
    old = [_analytic(1.0, 0.6, c) for c in (0.0, 0.7, 1.4, 2.1, 2.8, 3.5)]
    new = [_analytic(1.0, 0.6, c) for c in (0.35, 1.05, 1.75, 2.45)]
    own_bank = donor_bank(old)

    # 1. fold isolation, brute-force refit equality, common clipping, non-finite predictions
    x = new_points(f"selftest{SELFTEST_ID}|folds")
    y = new[0](x)
    checked, ran = 0, set()
    for k in (8, 12):
        fl = new_folds(k)
        fk = subset(bank_features(own_bank, x), np.arange(k))
        specs = GEN_SPECS + rep_specs(own_bank["rmax"]) + DIR_SPECS
        for spec in specs:
            if not eligible(spec, min_train(k, fl), own_bank["rmax"]):
                continue
            f_in = None if spec[1] in ("cheb", "lin", "tps", "gp", "gpard") else fk
            p = fold_predictions(spec, x[:k], y[:k], f_in, fl)
            if p is None:
                continue
            assert np.all((p >= 0.0) & (p <= 1.0))
            for te in fl:
                tr = np.setdiff1d(np.arange(k), te)
                m = fit(spec, x[:k][tr], y[:k][tr], subset(f_in, tr), True)
                brute = np.clip(m(x[:k][te], subset(f_in, te)), 0.0, 1.0)
                assert np.max(np.abs(brute - p[te])) <= 1e-11, spec[0]
                y2 = y[:k].copy()
                y2[te] += 0.37
                assert np.array_equal(fold_predict(spec, x[:k], y2, f_in, te), p[te]), spec[0]
            checked += 1
            ran.add(spec[0])
    required = {"gp_iso", "gp_ard", "dir_gp", "dir_resid", "rep_gp_1", "resid_gp_1"}
    assert required <= ran, f"required GP candidates did not run: {sorted(required - ran)}"
    try:
        predict_checked(lambda q, g: np.full(len(q), np.inf), x[:3], None)
        raise AssertionError("infinite prediction accepted")
    except RuntimeError:
        pass
    log.append(f"OK 1 fold isolation + brute-force refit + clipping ({checked} candidate x budget cases, "
               f"incl. {sorted(required)}); +inf prediction raises before clipping")

    # 2. first budget and non-collinearity
    x5 = x[:5]
    fl5 = new_folds(5)
    elig = [s for s in GEN_SPECS if eligible(s, min_train(5, fl5), 0)]
    assert [s[0] for s in elig] == ["cheb_1", "lin_del", "tps", "gp_iso", "gp_ard"]
    cv5 = {s[0]: cv_rmse(s, x5, y[:5], None, fl5) for s in elig}
    assert all(v == math.inf or np.isfinite(v) for v in cv5.values())
    assert all(np.isfinite(cv5[name]) for name in ("lin_del", "tps", "gp_iso", "gp_ard"))
    t = np.linspace(0.1, 0.9, 5)
    xc = np.column_stack([t, 0.3 + 0.4 * t])
    assert all(cv_rmse(s, xc, new[0](xc), None, fl5) == math.inf for s in GEN_SPECS if s[1] in ("tps", "lin"))
    log.append(f"OK 2 k_min=5 candidates run without error (cv: "
               + ", ".join(f"{k}={v:.4g}" for k, v in cv5.items()) + "); collinear input -> tps/lin_del +inf")

    # 3. degenerate bank
    own, ops = run_focal("selftest|degenerate", [old[0]] * N_OLD, new, {}, True, False, n_eval=1)
    assert own["rmax"] == 0
    assert all(name in GEN_ORDER for name in ops[0]["route"]["L-REP"])
    assert len(ops[0]["err"]["L-DIRECT"]) == len(K_GRID)
    log.append("OK 3 degenerate bank rmax=0 -> L-REP falls back to G-GEN; L-DIRECT runs")

    # 4. bank isolation through the structured assembly and evaluation path
    life_a, dops_a, meta_a = assemble_structured(_SelftestWorld(), SELFTEST_ID, 0)
    life_b, dops_b, meta_b = assemble_structured(_SelftestWorld(perturb_seed=derive_seed(SELFTEST_ID)), SELFTEST_ID, 0)
    assert meta_a == meta_b and meta_a["diff"] and meta_a["diff"][1] != life_a["family"]
    assert meta_a["same"] and meta_a["same"][1] == life_a["family"] and len(dops_a["CTRL-IND"]) == N_OLD
    _, donors_a, ops_a = evaluate_structured("selftest|isolation", life_a, dops_a, n_eval=1, keep_pred=True)
    _, donors_b, ops_b = evaluate_structured("selftest|isolation", life_b, dops_b, n_eval=1, keep_pred=True)
    for arm in ("CTRL-DIFF", "CTRL-SAME", "CTRL-IND"):
        fa, fb = eval_features(donors_a[arm]), eval_features(donors_b[arm])
        assert all(np.array_equal(fa[key], fb[key]) for key in ("M", "mbar", "Z")), arm
        assert all(np.array_equal(p, q) for p, q in zip(ops_a[0]["pred"][arm], ops_b[0]["pred"][arm])), arm
        assert ops_a[0]["route"][arm] == ops_b[0]["route"][arm], arm
    assert any(not np.array_equal(p, q) for p, q in zip(ops_a[0]["pred"]["L-REP"], ops_b[0]["pred"]["L-REP"]))
    log.append("OK 4 synthetic world through assemble_structured + evaluate_structured: changing only the focal "
               "lifetime's old operations leaves the assembled DIFF/SAME/IND bank features and full EVAL predictions "
               "bitwise unchanged (L-REP changes)")

    # 5. ILR invariants
    ones = np.ones(len(K_GRID))
    assert integrated_error(ones * 1e-4, 1.0) == integrated_error(ones * 1e-6, 1.0)
    ceiling = integrated_error(ones * 8e-3, 1.0)
    slow = integrated_error(np.geomspace(0.2, 0.02, len(K_GRID)), 1.0)
    assert np.isfinite(ceiling) and slow - ceiling > 0
    blow = np.array([1e-3, 0.5, 0.5, 1.5, 0.5, 0.5, 0.5])
    assert integrated_error(blow, 1.0) == integrated_error(np.array([1.5, 1.5, 1.5, 1.5, 0.5, 0.5, 0.5]), 1.0)
    hit8 = np.array([0.5, 0.009, 0.008, 0.007, 0.006, 0.005, 0.004])
    assert q_needed(hit8, 1.0, 1e-2) == (5.0, 8.0) and q_needed(ones * 0.5, 1.0, 1e-2) == (48.0, None)
    json.dumps(interval_median([(5.0, 8.0), (48.0, None)]), allow_nan=False)
    log.append("OK 5 ILR ceiling finite, floor equality, persistent-tail propagation; censored Q as (lo, hi] with "
               "open end, strict JSON")

    # 6. verdict branches and supervisor publication
    def st(v, n):
        return statistics([v] * n)
    g, d, n0 = st(1.0, 24), st(0.6, 24), st(0.0, 16)
    assert verdict(g, d, d, n0, 0, 0) == "PASS"
    assert verdict(g, d, d, n0, 15, 0) == "INCONCLUSIVE"
    assert verdict(g, d, d, st(0.5, 16), 0, 0) == "CONTROL_FAILURE"
    assert verdict(st(0.35, 24), d, d, n0, 0, 0) == "KILL"
    assert verdict(g, st(0.25, 24), d, n0, 0, 0) == "KILL"
    assert verdict(g, d, st(0.25, 24), n0, 0, 0) == "KILL"
    assert verdict(g, d, d, st(-0.25, 16), 0, 0) == "KILL"
    assert verdict(st(0.7, 24), st(0.6, 17), st(0.4, 24), n0, 0, 0) == "INCONCLUSIVE"
    assert verdict(st(0.3, 24), st(0.6, 17), st(0.4, 24), n0, 0, 0) == "KILL"
    try:
        statistics([float("nan")] * 24)
        raise AssertionError("NaN accepted")
    except RuntimeError:
        pass
    assert _mock_supervise("quick")["final"] == "VERDICT: PASS"
    assert _mock_supervise("quick", render_fn=_burn_render(0.0), publish_cap=2.0)["final"] == "VERDICT: PASS"
    assert (_mock_supervise("quick", render_fn=_burn_render(2.5), publish_cap=2.0)["final"]
            == "VERDICT: INVALID/INCOMPLETE (over_budget)")
    assert _mock_supervise("quick", publish_cap=0.0)["final"] == "VERDICT: INVALID/INCOMPLETE (over_budget)"
    assert _mock_supervise("burn", early_stop=1.5)["final"] == "VERDICT: INVALID/INCOMPLETE (cpu_stop)"
    late = _mock_supervise("late", early_stop=1.5)
    assert late["final"] == "VERDICT: INVALID/INCOMPLETE (cpu_stop)" and late["present_at_kill"] is True
    quota = _mock_supervise("burn", user_limit=1.0, early_stop=30.0)
    assert quota["final"] == "VERDICT: INVALID/INCOMPLETE (job_user_quota)"
    assert _mock_supervise("crash")["final"] == "VERDICT: INVALID/INCOMPLETE (worker_exit_1)"
    real_copy, real_replace, real_remove = shutil.copyfile, os.replace, os.remove

    def partial_copy(src, dst):
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write('{"partial')
        raise OSError("injected copy failure")

    def pending_replace(src, dst):
        if str(src).endswith(".pending"):
            raise OSError("injected replace failure")
        return real_replace(src, dst)

    def pending_remove(path):
        if str(path).endswith(".pending"):
            raise OSError("injected remove failure")
        return real_remove(path)

    try:
        shutil.copyfile = partial_copy
        prep = _mock_supervise("quick")
        shutil.copyfile = real_copy
        os.replace, os.remove = pending_replace, pending_remove
        promo = _mock_supervise("quick", pending_left=True)
    finally:
        shutil.copyfile, os.replace, os.remove = real_copy, real_replace, real_remove
    os.remove(promo["raw"] + ".pending")
    assert prep["final"] == "VERDICT: INVALID/INCOMPLETE (raw_prepare_failed)"
    assert promo["final"] == "VERDICT: INVALID/INCOMPLETE (raw_promotion_failed)"
    direct = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "worker", "dev",
                             os.path.join(tempfile.gettempdir(), "kill_rep_direct.json"), "direct"],
                            capture_output=True, text=True)
    assert direct.returncode != 0 and "supervisor job" in direct.stderr
    log.append("OK 6 verdict branches (PASS, harm block, CONTROL_FAILURE, K1-K4, n_D=17, NaN); single-record "
               "supervisor publication replacing a stale verdict, raw artifact promoted only for valid runs "
               "(injected partial copy -> raw_prepare_failed with staging file removed; injected replace+delete "
               "failure -> raw_promotion_failed, cleanup failure logged, INVALID still published): normal, "
               "render crossing the cap -> over_budget, cap exceeded at entry, "
               "cpu_stop, result written before kill -> not published, job quota -> job_user_quota "
               f"(1.0 s quota terminated at user {quota['user']:.2f} s), worker exception -> worker_exit_1, "
               "direct worker outside the job refused")

    # 7. seeds
    log.append(f"OK 7 seed blocks disjoint, outside prior assignments, derive_seed injective ({seed_collision_check()} ids)")

    # 8. guards
    assert not check_seal({f"{BLIND_MODULE}.py": "0" * 64, f"{BLIND_MODULE}_rationale.md": "0" * 64})
    try:
        validate("kill_tr_tool_knowledge_reuse")
        raise AssertionError("validate accepted a foreign module")
    except SystemExit:
        pass
    opt = subprocess.run([sys.executable, "-O", "-B", os.path.abspath(__file__), "selftest"], capture_output=True)
    assert opt.returncode != 0
    empty = tempfile.mkdtemp(prefix="kill_rep_selftest_")
    names = {f"{BLIND_MODULE}.py": "0" * 64, f"{BLIND_MODULE}_rationale.md": "0" * 64}
    assert check_seal(names, folder=empty) is False
    pre_out = os.path.join(empty, "preflight_output.txt")
    assert main_preflight(pre_out, False) is False
    with open(pre_out, encoding="utf-8") as fh:
        pre_lines = [ln for ln in fh.read().splitlines() if ln.startswith("VERDICT:")]
    assert len(pre_lines) == 1 and pre_lines[0].startswith("VERDICT: INVALID/INCOMPLETE")
    buf, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        warnings.simplefilter("always")
        raised_ok = guarded_validate(lambda: _RaisingWorld(), "selftest-raising", True)
    shown = buf.getvalue() + err.getvalue()
    assert raised_ok is False and "generator-internal" not in shown and "Traceback" not in shown
    assert buf.getvalue().strip() == "VALIDATE: FAIL (error inside the sealed module; details withheld)"
    assert err.getvalue() == ""
    log.append("OK 8 seal mismatch and unreadable seal files refused; failed preflight publishes one INVALID record; "
               "validate allow-list; a sealed module that warns and prints to stdout/stderr before raising yields only "
               "the harness FAIL line on stdout and nothing on stderr; python -O refused")

    log.append(f"SELFTEST: OK cpu_s={time.process_time() - t0:.2f}")
    with open(os.path.join(HERE, "kill_rep_selftest_output.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


def main(argv):
    if not __debug__:
        print("INVALID/INCOMPLETE: python -O is not allowed", file=sys.stderr)
        return 2
    mode = argv[0] if argv else ""
    if mode == "selftest" and len(argv) == 1:
        return selftest()
    if mode == "validate" and len(argv) == 2:
        return 0 if validate(argv[1]) else 1
    if mode in ("dev", "main") and len(argv) == 1:
        return run_supervised(mode)
    if mode == "worker" and len(argv) == 4:
        return worker(*argv[1:])
    if mode == "digest" and len(argv) == 2 and argv[1] in (BLIND_MODULE, DEV_MODULE):
        ids = list(VALIDATE_IDS)
        print(snapshot_digest(eval_snapshot(importlib.import_module(argv[1]), ids), ids))
        return 0
    if mode in ("burn", "quick", "late", "crash") and len(argv) == 3:
        return mock_worker(mode, *argv[1:])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
