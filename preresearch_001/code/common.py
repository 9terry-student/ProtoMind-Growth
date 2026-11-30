"""Shared helpers for ARCHITECTURE-PRERESEARCH-001 exploratory checks.

Exploratory only: numpy, single thread, below-normal priority so the running
R008 study keeps its CPU. Seeds 970001-970999 (collision check: results/SEED_COLLISION_CHECK.json).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import json, sys, time, hashlib
import numpy as np


def lower_priority():
    if sys.platform.startswith("win"):
        try:
            import ctypes
            BELOW_NORMAL = 0x00004000
            h = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(h, BELOW_NORMAL)
        except Exception:
            pass
    else:
        try:
            os.nice(10)
        except Exception:
            pass


def evidence_ridge(Psi, y, m=None, taus=(1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5)):
    """Bayesian linear regression y = Psi r + e, r ~ N(m, sigma^2/tau I), sigma^2 profiled.
    Returns (posterior mean r, chosen tau, log evidence). Evidence chooses tau, so a wrong
    prior mean is down-weighted by data (it cannot be forced on the learner)."""
    n, d = Psi.shape
    if m is None:
        m = np.zeros(d)
    yc = y - Psi @ m
    G = Psi.T @ Psi
    best = None
    for tau in taus:
        # K = I + Psi Psi^T / tau ; use Woodbury via d x d system
        A = G + tau * np.eye(d)
        try:
            L = np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            continue
        b = Psi.T @ yc
        z = np.linalg.solve(L, b)
        quad = yc @ yc - z @ z           # yc^T K^{-1} yc
        logdetK = 2 * np.log(np.diag(L)).sum() - d * np.log(tau)
        s2 = max(quad / n, 1e-300)
        le = -0.5 * (n * np.log(2 * np.pi * s2) + logdetK + n)
        if best is None or le > best[2]:
            r = m + np.linalg.solve(L.T, z)
            best = (r, tau, le)
    return best


def tci(logratios):
    """Mean of log ratios, 95% t interval, back-transformed; wins = count < 0."""
    x = np.asarray(logratios, float)
    n = len(x)
    from math import sqrt
    tcrit = {5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 12: 2.201,
             15: 2.145, 16: 2.131, 20: 2.093, 24: 2.069, 30: 2.045, 40: 2.023}.get(n, 2.0)
    mu, sd = x.mean(), x.std(ddof=1) if n > 1 else 0.0
    h = tcrit * sd / sqrt(n) if n > 1 else 0.0
    return {"n": n, "ratio": float(np.exp(mu)), "lo": float(np.exp(mu - h)),
            "hi": float(np.exp(mu + h)), "wins": int((x < 0).sum())}


def label(c):
    if c["ratio"] <= 0.8 and c["hi"] < 1: return "SUPPORT"
    if c["hi"] < 1: return "SUPERIOR_SMALL"
    if c["lo"] > 1: return "INFERIOR"
    if c["hi"] < 1.10: return "NONINFERIOR"
    return "UNRESOLVED"


def save(name, obj):
    os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results"), exist_ok=True)
    p = os.path.join(os.path.dirname(__file__), "..", "results", name)
    s = json.dumps(obj, indent=1, ensure_ascii=False, default=float)
    open(p, "w", encoding="utf-8").write(s)
    return hashlib.sha256(s.encode()).hexdigest()[:16]
