"""P18 H009 Core Implementation: Compositional Concept Formation, Shared Factor Boundary & Failure Content.

STRICT INFORMATION BOUNDARY:
- NEVER imports world.py or evaluator.py.
- NEVER accepts or inspects any `family` parameter in any class, function, or method.
- Operates ONLY on public numeric observations (x, a, y, x_next), public menus, and numeric goal specs.
- All discovered concepts (oblique gates, nonlinear 1D projections, compositional nodes) are
  fitted solely from experience via PROVIDED_GENERIC_OPERATOR primitives.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize


def _sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _action_stratified_split(rows: List[Dict[str, Any]], val_frac: float = 0.28) -> Tuple[List[int], List[int]]:
    """Deterministic action-stratified train/val split (avoids H007 i%3 aliasing)."""
    by_act: Dict[int, List[int]] = {}
    for idx, r in enumerate(rows):
        by_act.setdefault(int(r["a"]), []).append(idx)
    fit_idx: List[int] = []
    val_idx: List[int] = []
    for a in sorted(by_act.keys()):
        idxs = by_act[a]
        n_val = max(1, int(round(len(idxs) * val_frac))) if len(idxs) >= 3 else 0
        # Spread validation indices uniformly across the action's timeline
        if n_val == 0:
            fit_idx.extend(idxs)
        else:
            step = len(idxs) / float(n_val)
            chosen_pos = {min(len(idxs) - 1, int(round((k + 0.5) * step))) for k in range(n_val)}
            for pos, gi in enumerate(idxs):
                if pos in chosen_pos:
                    val_idx.append(gi)
                else:
                    fit_idx.append(gi)
    if not val_idx and len(rows) >= 4:
        val_idx = [len(rows) - 1]
        fit_idx = list(range(len(rows) - 1))
    return sorted(fit_idx), sorted(val_idx)


def _action_stratified_kfolds(rows: List[Dict[str, Any]], k: int = 3) -> List[Tuple[List[int], List[int]]]:
    by_act: Dict[int, List[int]] = {}
    for idx, r in enumerate(rows):
        by_act.setdefault(int(r["a"]), []).append(idx)
    folds: List[List[int]] = [[] for _ in range(k)]
    for a in sorted(by_act.keys()):
        for pos, gi in enumerate(by_act[a]):
            folds[pos % k].append(gi)
    all_idx = set(range(len(rows)))
    out = []
    for f in folds:
        val = sorted(f)
        tr = sorted(all_idx - set(val))
        if tr and val:
            out.append((tr, val))
    return out


# =============================================================================
# GENERIC RFF & LINEAR RIDGE PRIMITIVE
# =============================================================================


class GenericRFFRidge:
    """Provided generic RFF + linear ridge regressor (action-conditioned)."""

    def __init__(self, dim: int = 4, n_actions: int = 3, out_dim: int = 3, n_rff: int = 16, seed: int = 0, reg: float = 0.08):
        self.dim = int(dim)
        self.n_actions = int(n_actions)
        self.out_dim = int(out_dim)
        self.n_rff = int(n_rff)
        self.reg = float(reg)
        rng = np.random.default_rng(int(seed) * 97 + 13)
        self.W_rff = rng.normal(0.0, 0.85, size=(self.dim, self.n_rff))
        self.b_rff = rng.uniform(0.0, 2.0 * math.pi, size=self.n_rff)
        self.feat_dim = self.n_actions * (1 + self.dim + self.n_rff)
        self.weights = np.zeros((self.feat_dim, self.out_dim), dtype=float)
        self.fitted = False

    def features(self, x: np.ndarray, a: int) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        rff = np.cos(x_arr @ self.W_rff + self.b_rff) * math.sqrt(2.0 / self.n_rff)
        base = np.concatenate([[1.0], x_arr, rff])
        out = np.zeros(self.feat_dim, dtype=float)
        block = len(base)
        out[int(a) * block : (int(a) + 1) * block] = base
        return out

    def fit(self, rows: List[Dict[str, Any]], reg: Optional[float] = None) -> None:
        if not rows:
            return
        lam = self.reg if reg is None else float(reg)
        X = np.array([self.features(np.asarray(r["x"], dtype=float), int(r["a"])) for r in rows])
        Y = np.array([r["y"] for r in rows], dtype=float)
        if Y.ndim == 1:
            Y = Y[:, None]
        A = X.T @ X + lam * np.eye(X.shape[1])
        self.weights = np.linalg.solve(A, X.T @ Y)
        self.fitted = True

    def predict(self, x: np.ndarray, a: int) -> np.ndarray:
        return self.features(x, a) @ self.weights

    def predict_batch(self, rows: List[Dict[str, Any]]) -> np.ndarray:
        X = np.array([self.features(np.asarray(r["x"], dtype=float), int(r["a"])) for r in rows])
        return X @ self.weights

    def param_count(self) -> int:
        return int(self.weights.size)

    def serialize(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "n_actions": self.n_actions,
            "out_dim": self.out_dim,
            "n_rff": self.n_rff,
            "reg": self.reg,
            "W_rff": self.W_rff.tolist(),
            "b_rff": self.b_rff.tolist(),
            "weights": self.weights.tolist(),
            "fitted": bool(self.fitted),
        }

    @classmethod
    def deserialize(cls, d: Dict[str, Any]) -> "GenericRFFRidge":
        obj = cls(d["dim"], d["n_actions"], d["out_dim"], d["n_rff"], seed=0, reg=d["reg"])
        obj.W_rff = np.array(d["W_rff"], dtype=float)
        obj.b_rff = np.array(d["b_rff"], dtype=float)
        obj.weights = np.array(d["weights"], dtype=float)
        obj.fitted = bool(d["fitted"])
        return obj


# =============================================================================
# DISCOVERED CONCEPT REPRESENTATION (ATOMIC & COMPOSITIONAL)
# =============================================================================


def _ridge_1d_basis(s: np.ndarray) -> np.ndarray:
    """Generic 1D nonlinear basis for single-index ridge concept."""
    s = np.asarray(s, dtype=float)
    return np.column_stack(
        [
            np.ones_like(s),
            s,
            np.sin(s),
            np.cos(s),
            np.sin(2.0 * s),
            np.cos(2.0 * s),
            np.sin(3.0 * s),
            np.cos(3.0 * s),
            np.tanh(2.5 * s),
        ]
    )


class ConceptNode:
    """A Core-discovered reusable concept node stored in ConceptBank."""

    def __init__(
        self,
        cid: str,
        kind: str,
        discovered_stage: str,
        params: Dict[str, Any],
        parent_ids: Optional[List[str]] = None,
        oos_gain: float = 0.0,
    ):
        self.cid = str(cid)
        self.kind = str(kind)  # "oblique_gate", "oblique_ridge", "compositional"
        self.discovered_stage = str(discovered_stage)
        self.params = copy.deepcopy(params)
        self.parent_ids = list(parent_ids or [])
        self.oos_gain = float(oos_gain)
        self.revision_count = 0
        self.active = True

    def evaluate(self, x: np.ndarray, a: int) -> float:
        x_arr = np.asarray(x, dtype=float)
        if self.kind == "oblique_gate":
            w = np.asarray(self.params["w"], dtype=float)
            tau = float(self.params["tau"])
            beta = float(self.params["beta"])
            pol = float(self.params.get("polarity", 1.0))
            val = float(_sigmoid(pol * beta * (float(np.dot(w, x_arr)) - tau)))
            return 2.0 * val - 1.0  # signed [-1, 1] representation
        if self.kind == "oblique_ridge":
            u = np.asarray(self.params["u"], dtype=float)
            theta = np.asarray(self.params["theta"], dtype=float)
            xa = np.concatenate([x_arr, [0.38 * (int(a) - 1)]])
            s = np.array([float(np.dot(u, xa))], dtype=float)
            return float((_ridge_1d_basis(s) @ theta)[0])
        return 0.0

    def param_count(self) -> int:
        if self.kind == "oblique_gate":
            return len(self.params["w"]) + 2
        if self.kind == "oblique_ridge":
            return len(self.params["u"]) + len(self.params["theta"])
        if self.kind == "compositional":
            return int(self.params.get("n_weights", 0))
        return 0

    def serialize(self) -> Dict[str, Any]:
        return {
            "cid": self.cid,
            "kind": self.kind,
            "discovered_stage": self.discovered_stage,
            "params": copy.deepcopy(self.params),
            "parent_ids": list(self.parent_ids),
            "oos_gain": self.oos_gain,
            "revision_count": self.revision_count,
            "active": self.active,
        }

    @classmethod
    def deserialize(cls, d: Dict[str, Any]) -> "ConceptNode":
        n = cls(
            cid=d["cid"],
            kind=d["kind"],
            discovered_stage=d["discovered_stage"],
            params=d["params"],
            parent_ids=d["parent_ids"],
            oos_gain=d["oos_gain"],
        )
        n.revision_count = int(d["revision_count"])
        n.active = bool(d["active"])
        return n


# =============================================================================
# GENERIC CONCEPT DISCOVERY OPERATORS (PROVIDED_GENERIC_OPERATOR)
# =============================================================================


def _fit_linear_action_model(rows: List[Dict[str, Any]], dim: int, n_actions: int, out_dim: int, reg: float = 0.05) -> np.ndarray:
    block = 1 + dim
    X = np.zeros((len(rows), n_actions * block), dtype=float)
    Y = np.array([r["y"] for r in rows], dtype=float)
    for i, r in enumerate(rows):
        a = int(r["a"])
        X[i, a * block : (a + 1) * block] = np.concatenate([[1.0], np.asarray(r["x"], dtype=float)])
    return np.linalg.solve(X.T @ X + reg * np.eye(X.shape[1]), X.T @ Y)


def _predict_linear_action_model(W: np.ndarray, x: np.ndarray, a: int, dim: int) -> np.ndarray:
    block = 1 + dim
    feat = np.concatenate([[1.0], np.asarray(x, dtype=float)])
    return feat @ W[int(a) * block : (int(a) + 1) * block]


def _discover_oblique_gate(
    rows: List[Dict[str, Any]], dim: int, n_actions: int, out_dim: int, rng: np.random.Generator
) -> Tuple[Optional[Dict[str, Any]], float]:
    """Generic residual oblique-gate extractor: finds sharp hyperplane step sigma(beta*(w.x - tau))."""
    fit_idx, val_idx = _action_stratified_split(rows, 0.25)
    fit_rows = [rows[i] for i in fit_idx]
    val_rows = [rows[i] for i in val_idx]

    W_lin = _fit_linear_action_model(fit_rows, dim, n_actions, out_dim, reg=0.05)
    # Out-of-sample baseline MSE on val_rows
    val_res_base = np.array([np.asarray(r["y"]) - _predict_linear_action_model(W_lin, r["x"], r["a"], dim) for r in val_rows])
    base_val_mse = float(np.mean(val_res_base ** 2))

    X_fit = np.array([r["x"] for r in fit_rows], dtype=float)
    A_fit = np.array([int(r["a"]) for r in fit_rows], dtype=int)
    Y_fit = np.array([r["y"] for r in fit_rows], dtype=float)
    X_val = np.array([r["x"] for r in val_rows], dtype=float)
    A_val = np.array([int(r["a"]) for r in val_rows], dtype=int)
    Y_val = np.array([r["y"] for r in val_rows], dtype=float)

    # Compute linear residuals on fit_rows to initialize candidate directions
    R_fit = np.array([Y_fit[i] - _predict_linear_action_model(W_lin, X_fit[i], A_fit[i], dim) for i in range(len(fit_rows))])

    # Candidate initial directions: SVD of X_fit weighted by residual norms + per-action linear coeffs + random starts
    cand_dirs = []
    # Top principal direction of (X_fit^T R_fit)
    M = X_fit.T @ R_fit
    u_svd, _, _ = np.linalg.svd(M, full_matrices=False)
    for col in range(min(dim, u_svd.shape[1])):
        cand_dirs.append(u_svd[:, col])
    # Also linear action coefficients themselves (since a step along w has linear projection along w!)
    block = 1 + dim
    lin_dirs = np.vstack([W_lin[a * block + 1 : (a + 1) * block].T for a in range(n_actions)])
    _, _, vt = np.linalg.svd(lin_dirs, full_matrices=False)
    for row in range(min(3, vt.shape[0])):
        cand_dirs.append(vt[row])
    for _ in range(10):
        v = rng.normal(0.0, 1.0, size=dim)
        cand_dirs.append(v / (float(np.linalg.norm(v)) + 1e-12))

    def eval_gate(w_vec: np.ndarray, tau: float, beta: float) -> Tuple[float, np.ndarray]:
        wn = w_vec / (float(np.linalg.norm(w_vec)) + 1e-12)
        g_fit = 2.0 * _sigmoid(beta * (X_fit @ wn - tau)) - 1.0
        # Joint linear + gate fit on fit_rows
        blk = 2 + dim
        Phi = np.zeros((len(fit_rows), n_actions * blk), dtype=float)
        for i in range(len(fit_rows)):
            a = A_fit[i]
            Phi[i, a * blk : (a + 1) * blk] = np.concatenate([[1.0], X_fit[i], [g_fit[i]]])
        W_aug = np.linalg.solve(Phi.T @ Phi + 0.03 * np.eye(Phi.shape[1]), Phi.T @ Y_fit)
        pred_fit = Phi @ W_aug
        return float(np.mean((Y_fit - pred_fit) ** 2)), W_aug

    # Coarse screening over candidate directions & thresholds
    best_init = (1e18, cand_dirs[0], 0.0)
    for d0 in cand_dirs:
        dn = d0 / (float(np.linalg.norm(d0)) + 1e-12)
        for tau0 in (-0.30, -0.10, 0.10, 0.30):
            loss, _ = eval_gate(dn, tau0, 12.0)
            if loss < best_init[0]:
                best_init = (loss, dn, tau0)

    # Continuous refinement via Powell/Nelder-Mead on (w, tau)
    p0 = np.concatenate([best_init[1], [best_init[2]]])

    def obj(p: np.ndarray) -> float:
        w_v = p[:dim]
        tau_v = float(np.clip(p[dim], -0.8, 0.8))
        loss, _ = eval_gate(w_v, tau_v, 14.0)
        return loss

    res = minimize(obj, p0, method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-3, "fatol": 1e-4})
    w_opt = res.x[:dim]
    w_opt = w_opt / (float(np.linalg.norm(w_opt)) + 1e-12)
    if w_opt[0] < 0:
        w_opt = -w_opt
        tau_opt = -float(np.clip(res.x[dim], -0.8, 0.8))
        pol = -1.0
    else:
        tau_opt = float(np.clip(res.x[dim], -0.8, 0.8))
        pol = 1.0

    # Evaluate strictly out-of-sample on val_rows
    g_fit = 2.0 * _sigmoid(pol * 14.0 * (X_fit @ w_opt - tau_opt)) - 1.0
    g_val = 2.0 * _sigmoid(pol * 14.0 * (X_val @ w_opt - tau_opt)) - 1.0
    blk = 2 + dim
    Phi_f = np.zeros((len(fit_rows), n_actions * blk), dtype=float)
    for i in range(len(fit_rows)):
        a = A_fit[i]
        Phi_f[i, a * blk : (a + 1) * blk] = np.concatenate([[1.0], X_fit[i], [g_fit[i]]])
    W_aug = np.linalg.solve(Phi_f.T @ Phi_f + 0.03 * np.eye(Phi_f.shape[1]), Phi_f.T @ Y_fit)

    Phi_v = np.zeros((len(val_rows), n_actions * blk), dtype=float)
    for i in range(len(val_rows)):
        a = A_val[i]
        Phi_v[i, a * blk : (a + 1) * blk] = np.concatenate([[1.0], X_val[i], [g_val[i]]])
    val_mse = float(np.mean((Y_val - Phi_v @ W_aug) ** 2))
    rel_gain = (base_val_mse - val_mse) / (base_val_mse + 1e-9)

    params = {"w": w_opt.tolist(), "tau": tau_opt, "beta": 14.0, "polarity": pol}
    return params, float(rel_gain)


def _discover_oblique_ridge(
    rows: List[Dict[str, Any]], dim: int, n_actions: int, out_dim: int, rng: np.random.Generator
) -> Tuple[Optional[Dict[str, Any]], float]:
    """Generic single-index 1D nonlinear projection extractor: g(u . [x, 0.38*(a-1)])."""
    fit_idx, val_idx = _action_stratified_split(rows, 0.25)
    fit_rows = [rows[i] for i in fit_idx]
    val_rows = [rows[i] for i in val_idx]

    W_lin = _fit_linear_action_model(fit_rows, dim, n_actions, out_dim, reg=0.05)
    val_res_base = np.array([np.asarray(r["y"]) - _predict_linear_action_model(W_lin, r["x"], r["a"], dim) for r in val_rows])
    base_val_mse = float(np.mean(val_res_base ** 2))

    XA_fit = np.array([np.concatenate([r["x"], [0.38 * (int(r["a"]) - 1)]]) for r in fit_rows], dtype=float)
    X_fit = np.array([r["x"] for r in fit_rows], dtype=float)
    A_fit = np.array([int(r["a"]) for r in fit_rows], dtype=int)
    Y_fit = np.array([r["y"] for r in fit_rows], dtype=float)

    XA_val = np.array([np.concatenate([r["x"], [0.38 * (int(r["a"]) - 1)]]) for r in val_rows], dtype=float)
    X_val = np.array([r["x"] for r in val_rows], dtype=float)
    A_val = np.array([int(r["a"]) for r in val_rows], dtype=int)
    Y_val = np.array([r["y"] for r in val_rows], dtype=float)

    R_fit = np.array([Y_fit[i] - _predict_linear_action_model(W_lin, X_fit[i], A_fit[i], dim) for i in range(len(fit_rows))])

    # Extract principal residual scalar direction in output space (action-aligned)
    # Use multi-start search over unit vector u in R^(dim+1)
    d_in = dim + 1
    cand_u = []
    # Include SVD of XA_fit^T R_fit
    u_svd, _, _ = np.linalg.svd(XA_fit.T @ R_fit, full_matrices=False)
    for col in range(min(d_in, u_svd.shape[1])):
        cand_u.append(u_svd[:, col])
    # Also pure state SVD + action unit shift
    block = 1 + dim
    lin_dirs = np.vstack([W_lin[a * block + 1 : (a + 1) * block].T for a in range(n_actions)])
    _, _, vt = np.linalg.svd(lin_dirs, full_matrices=False)
    for row in range(min(3, vt.shape[0])):
        for a_coeff in (0.6, 1.0, -0.6):
            v = np.concatenate([vt[row], [a_coeff]])
            cand_u.append(v / (float(np.linalg.norm(v)) + 1e-12))
    for _ in range(18):
        v = rng.normal(0.0, 1.0, size=d_in)
        cand_u.append(v / (float(np.linalg.norm(v)) + 1e-12))

    # For a given u, fit 1D ridge basis jointly per action? Better: shared scalar g(s) across actions!
    # We approximate shared scalar g(s) by projecting R_fit onto a learned action-output loading vector via 2-step ALS.
    def fit_shared_1d(u_vec: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        un = u_vec / (float(np.linalg.norm(u_vec)) + 1e-12)
        s_f = XA_fit @ un
        B_f = _ridge_1d_basis(s_f)
        # Step 1: fit unconstrained B_f -> per-(a, out) residuals, then rank-1 SVD to get shared 1D function g(s)!
        # Actually, to avoid overfitting on 36 fit samples, solve alternating rank-1:
        #   R_fit[i, k] ~ c[a_i, k] * (B_f[i] @ theta)
        # Initialize c[a, k] from top singular vector of action-stacked residual correlations
        C = np.ones((n_actions, out_dim), dtype=float)
        for a in range(n_actions):
            mask = A_fit == a
            if np.sum(mask) >= 3:
                _, _, vta = np.linalg.svd(R_fit[mask], full_matrices=False)
                C[a] = vta[0]
        # Align signs of C across actions using first fit
        for _it in range(3):
            # Solve for theta given C
            denom = np.sum(C[A_fit] ** 2, axis=1) + 1e-6
            target_g = np.sum(R_fit * C[A_fit], axis=1) / denom
            theta = np.linalg.solve(B_f.T @ B_f + 0.08 * np.eye(B_f.shape[1]), B_f.T @ target_g)
            g_hat = B_f @ theta
            gnorm = float(np.std(g_hat)) + 1e-6
            theta = theta / gnorm
            g_hat = g_hat / gnorm
            # Solve for C[a, :] given g_hat
            for a in range(n_actions):
                mask = A_fit == a
                if np.sum(mask) >= 2:
                    ga = g_hat[mask]
                    C[a] = (ga @ R_fit[mask]) / (float(np.dot(ga, ga)) + 0.05)
        pred_R = g_hat[:, None] * C[A_fit]
        loss = float(np.mean((R_fit - pred_R) ** 2))
        return loss, theta, C

    best_u = cand_u[0]
    best_loss = 1e18
    for u0 in cand_u:
        loss, _, _ = fit_shared_1d(u0)
        if loss < best_loss:
            best_loss = loss
            best_u = u0

    def obj(u_v: np.ndarray) -> float:
        loss, _, _ = fit_shared_1d(u_v)
        return loss

    res = minimize(obj, best_u, method="Nelder-Mead", options={"maxiter": 180, "xatol": 1e-3, "fatol": 1e-4})
    u_opt = res.x / (float(np.linalg.norm(res.x)) + 1e-12)
    if u_opt[0] < 0:
        u_opt = -u_opt

    # Refit theta on fit_rows and evaluate strictly out-of-sample on val_rows!
    _, theta_opt, _ = fit_shared_1d(u_opt)
    g_fit = _ridge_1d_basis(XA_fit @ u_opt) @ theta_opt
    g_val = _ridge_1d_basis(XA_val @ u_opt) @ theta_opt

    blk = 2 + dim
    Phi_f = np.zeros((len(fit_rows), n_actions * blk), dtype=float)
    for i in range(len(fit_rows)):
        a = A_fit[i]
        Phi_f[i, a * blk : (a + 1) * blk] = np.concatenate([[1.0], X_fit[i], [g_fit[i]]])
    W_aug = np.linalg.solve(Phi_f.T @ Phi_f + 0.03 * np.eye(Phi_f.shape[1]), Phi_f.T @ Y_fit)

    Phi_v = np.zeros((len(val_rows), n_actions * blk), dtype=float)
    for i in range(len(val_rows)):
        a = A_val[i]
        Phi_v[i, a * blk : (a + 1) * blk] = np.concatenate([[1.0], X_val[i], [g_val[i]]])
    val_mse = float(np.mean((Y_val - Phi_v @ W_aug) ** 2))
    rel_gain = (base_val_mse - val_mse) / (base_val_mse + 1e-9)

    params = {"u": u_opt.tolist(), "theta": theta_opt.tolist()}
    return params, float(rel_gain)


# =============================================================================
# COMPOSITIONAL CORE (PHASE 1 & PHASE 4)
# =============================================================================


class CompositionalCore:
    """ProtoMind H009 Compositional Core with:
    - Generic atomic concept discovery (oblique gate / single-index ridge)
    - Generic compositional concept formation reusing earlier concepts as inputs
    - Explicit concept-to-concept DAG dependency edges
    - Pre-discovery vs post-discovery causal interventions
    - Upstream refutation attribution & selective downstream propagation
    - Epistemic scope variance monitor (HOLD on unidentifiable regions)
    - Full-state serialization & deterministic replay
    """

    def __init__(
        self,
        seed: int = 0,
        dim: int = 4,
        n_actions: int = 3,
        out_dim: int = 3,
        arm: str = "COMPOSITION_FULL",
    ):
        self.seed = int(seed)
        self.dim = int(dim)
        self.n_actions = int(n_actions)
        self.out_dim = int(out_dim)
        self.arm = str(arm)
        self.rng = np.random.default_rng(self.seed * 131 + 17)

        # Policy flags derived solely from arm mode (NEVER from world family!)
        self.allow_atomic_discovery = self.arm not in ("STATIC_WITH_REVISION", "FIXED_COMPOSITION", "RANDOM_COMPOSITION")
        self.allow_composition = self.arm not in ("STATIC_WITH_REVISION", "COMPOSITION_BLOCK")
        self.use_fixed_random_concepts = self.arm in ("FIXED_COMPOSITION", "RANDOM_COMPOSITION")

        # Concept bank & explicit DAG edges
        self.concept_bank: Dict[str, ConceptNode] = {}
        self.concept_order: List[str] = []
        self.concept_edges: List[Dict[str, Any]] = []  # [{"src": cid1, "dst": cid3, "stage": "C", "channels": [0, 1]}]
        self.concept_counter = 0

        # Causal intervention overrides (Pre- or Post-discovery)
        self.blocked_cids: set[str] = set()
        self.swapped_concepts: Dict[str, ConceptNode] = {}
        self.perturbed_cids: Dict[str, float] = {}

        # Stage-level models (base RFF, compositional predictor, transition model, epistemic variance model)
        self.base_models: Dict[str, GenericRFFRidge] = {}
        self.comp_models: Dict[str, Dict[str, Any]] = {}  # stage -> {"active_cids", "channel_weights", "channel_cids", ...}
        self.trans_models: Dict[str, GenericRFFRidge] = {}
        self.var_models: Dict[str, Dict[str, Any]] = {}
        self.rows: Dict[str, List[Dict[str, Any]]] = {}

        # Tracking / accounting
        self.revision_history: List[Dict[str, Any]] = []
        self.discovery_trace: List[Dict[str, Any]] = []
        self.failure_memory: List[Dict[str, Any]] = []
        self.permanent_blacklist: List[str] = []
        self.n_queries_total = 0

        # Pre-generate fixed random concept projections for FIXED_COMPOSITION / RANDOM_COMPOSITION arms
        if self.use_fixed_random_concepts:
            rng_fix = np.random.default_rng(self.seed * 701 + (999 if self.arm == "RANDOM_COMPOSITION" else 111))
            for k in range(2):
                w = rng_fix.normal(0.0, 1.0, size=self.dim)
                w = w / (float(np.linalg.norm(w)) + 1e-12)
                cid = f"fixed_c{k+1}"
                node = ConceptNode(
                    cid=cid,
                    kind="oblique_gate",
                    discovered_stage="FIXED_PRIOR",
                    params={"w": w.tolist(), "tau": float(rng_fix.uniform(-0.2, 0.2)), "beta": 10.0, "polarity": 1.0},
                )
                self.concept_bank[cid] = node
                self.concept_order.append(cid)

    # --- Full-State Checkpointing & Deterministic Replay Contract (H008 Audit 2.3 Fix) ---

    def full_state_dict(self) -> Dict[str, Any]:
        rng_st = self.rng.bit_generator.state
        return {
            "seed": self.seed,
            "dim": self.dim,
            "n_actions": self.n_actions,
            "out_dim": self.out_dim,
            "arm": self.arm,
            "allow_atomic_discovery": self.allow_atomic_discovery,
            "allow_composition": self.allow_composition,
            "use_fixed_random_concepts": self.use_fixed_random_concepts,
            "concept_bank": {k: v.serialize() for k, v in self.concept_bank.items()},
            "concept_order": list(self.concept_order),
            "concept_edges": copy.deepcopy(self.concept_edges),
            "concept_counter": self.concept_counter,
            "blocked_cids": sorted(list(self.blocked_cids)),
            "swapped_concepts": {k: v.serialize() for k, v in self.swapped_concepts.items()},
            "perturbed_cids": copy.deepcopy(self.perturbed_cids),
            "base_models": {k: v.serialize() for k, v in self.base_models.items()},
            "comp_models": copy.deepcopy(self.comp_models),
            "trans_models": {k: v.serialize() for k, v in self.trans_models.items()},
            "var_models": copy.deepcopy(self.var_models),
            "rows": copy.deepcopy(self.rows),
            "revision_history": copy.deepcopy(self.revision_history),
            "discovery_trace": copy.deepcopy(self.discovery_trace),
            "failure_memory": copy.deepcopy(self.failure_memory),
            "permanent_blacklist": list(self.permanent_blacklist),
            "n_queries_total": self.n_queries_total,
            "rng_state": {
                "bit_generator": rng_st["bit_generator"],
                "state": {k: int(v) for k, v in rng_st["state"].items()},
                "has_uint32": int(rng_st["has_uint32"]),
                "uinteger": int(rng_st["uinteger"]),
            },
        }

    def full_state_digest(self) -> str:
        return _sha256(self.full_state_dict())

    def seal_full_state(self) -> Dict[str, Any]:
        st = self.full_state_dict()
        return {"state": st, "digest": _sha256(st)}

    @classmethod
    def restore_full_state(cls, sealed: Dict[str, Any]) -> "CompositionalCore":
        st = sealed["state"]
        expected = sealed["digest"]
        actual = _sha256(st)
        if actual != expected:
            raise ValueError(f"Full-state checkpoint digest mismatch: {actual} != {expected}")
        obj = cls(st["seed"], st["dim"], st["n_actions"], st["out_dim"], st["arm"])
        obj.allow_atomic_discovery = bool(st["allow_atomic_discovery"])
        obj.allow_composition = bool(st["allow_composition"])
        obj.use_fixed_random_concepts = bool(st["use_fixed_random_concepts"])
        obj.concept_bank = {k: ConceptNode.deserialize(v) for k, v in st["concept_bank"].items()}
        obj.concept_order = list(st["concept_order"])
        obj.concept_edges = copy.deepcopy(st["concept_edges"])
        obj.concept_counter = int(st["concept_counter"])
        obj.blocked_cids = set(st["blocked_cids"])
        obj.swapped_concepts = {k: ConceptNode.deserialize(v) for k, v in st["swapped_concepts"].items()}
        obj.perturbed_cids = copy.deepcopy(st["perturbed_cids"])
        obj.base_models = {k: GenericRFFRidge.deserialize(v) for k, v in st["base_models"].items()}
        obj.comp_models = copy.deepcopy(st["comp_models"])
        obj.trans_models = {k: GenericRFFRidge.deserialize(v) for k, v in st["trans_models"].items()}
        obj.var_models = copy.deepcopy(st["var_models"])
        obj.rows = copy.deepcopy(st["rows"])
        obj.revision_history = copy.deepcopy(st["revision_history"])
        obj.discovery_trace = copy.deepcopy(st["discovery_trace"])
        obj.failure_memory = copy.deepcopy(st["failure_memory"])
        obj.permanent_blacklist = list(st["permanent_blacklist"])
        obj.n_queries_total = int(st["n_queries_total"])
        obj.rng.bit_generator.state = copy.deepcopy(st["rng_state"])
        return obj

    # --- Causal Interventions (Pre-Discovery & Post-Discovery) ---

    def block_concept(self, cid: str) -> None:
        self.blocked_cids.add(str(cid))

    def unblock_concept(self, cid: str) -> None:
        self.blocked_cids.discard(str(cid))

    def swap_concept(self, cid: str, foreign_node: ConceptNode) -> None:
        self.swapped_concepts[str(cid)] = copy.deepcopy(foreign_node)

    def perturb_concept(self, cid: str, noise_scale: float = 0.75) -> None:
        self.perturbed_cids[str(cid)] = float(noise_scale)

    def clear_interventions(self) -> None:
        self.blocked_cids.clear()
        self.swapped_concepts.clear()
        self.perturbed_cids.clear()

    def _eval_concept(self, cid: str, x: np.ndarray, a: int) -> float:
        if cid in self.blocked_cids:
            return 0.0
        if cid in self.swapped_concepts:
            return self.swapped_concepts[cid].evaluate(x, a)
        node = self.concept_bank[cid]
        val = node.evaluate(x, a)
        if cid in self.perturbed_cids:
            # Deterministic state-seeded perturbation for reproducible ablation
            h = abs(math.sin(float(np.sum(np.asarray(x) * 13.7)) + int(a) * 3.1))
            val = val + self.perturbed_cids[cid] * (2.0 * h - 1.0)
        return float(val)

    def _active_atomic_cids(self) -> List[str]:
        return [
            cid
            for cid in self.concept_order
            if self.concept_bank[cid].active
            and self.concept_bank[cid].kind in ("oblique_gate", "oblique_ridge")
            and cid not in self.blocked_cids
        ]

    # --- Generic Compositional Feature Builder ---

    def _build_comp_features(
        self, x: np.ndarray, a: int, cids: List[str], term_mode: str = "full"
    ) -> Tuple[np.ndarray, List[Tuple[str, Tuple[str, ...]]]]:
        """Build generic compositional feature vector for a single (x, a) given upstream cids.
        Returns (feature_vec, term_specs) where each term_spec records which upstream cids it uses!
        """
        x_arr = np.asarray(x, dtype=float)
        zs = [self._eval_concept(cid, x_arr, a) for cid in cids]
        feats: List[float] = [1.0] + x_arr.tolist()
        specs: List[Tuple[str, Tuple[str, ...]]] = [("bias", ())] + [(f"x{d}", ()) for d in range(self.dim)]

        # Linear concept terms z_i
        for i, cid in enumerate(cids):
            feats.append(zs[i])
            specs.append((f"z:{cid}", (cid,)))
        # Quadratic concept terms z_i^2
        for i, cid in enumerate(cids):
            feats.append(zs[i] ** 2)
            specs.append((f"z2:{cid}", (cid,)))
        if term_mode == "full":
            # Pairwise bilinear products z_i * z_j (generic, NEVER hardcoded to specific world!)
            for i in range(len(cids)):
                for j in range(i + 1, len(cids)):
                    feats.append(zs[i] * zs[j])
                    specs.append((f"prod:{cids[i]}*{cids[j]}", (cids[i], cids[j])))
            # State-concept modulation x_d * z_i
            for i, cid in enumerate(cids):
                for d in range(self.dim):
                    feats.append(float(x_arr[d]) * zs[i])
                    specs.append((f"x{d}*{cid}", (cid,)))

        return np.array(feats, dtype=float), specs

    def _fit_action_comp_channel(
        self, rows: List[Dict[str, Any]], cids: List[str], ch: int, reg: float = 0.06, term_mode: str = "full"
    ) -> Tuple[np.ndarray, List[Tuple[str, Tuple[str, ...]]]]:
        sample_f, specs = self._build_comp_features(np.asarray(rows[0]["x"]), int(rows[0]["a"]), cids, term_mode=term_mode)
        blk = len(sample_f)
        X = np.zeros((len(rows), self.n_actions * blk), dtype=float)
        y = np.array([r["y"][ch] for r in rows], dtype=float)
        for i, r in enumerate(rows):
            a = int(r["a"])
            f, _ = self._build_comp_features(np.asarray(r["x"]), a, cids, term_mode=term_mode)
            X[i, a * blk : (a + 1) * blk] = f
        w = np.linalg.solve(X.T @ X + reg * np.eye(X.shape[1]), X.T @ y)
        return w, specs

    def _predict_action_comp_channel(
        self, w: np.ndarray, x: np.ndarray, a: int, cids: List[str], term_mode: str = "full"
    ) -> float:
        f, _ = self._build_comp_features(x, a, cids, term_mode=term_mode)
        blk = len(f)
        return float(f @ w[int(a) * blk : (int(a) + 1) * blk])

    def _screen_channel_concept_subset(
        self, rows: List[Dict[str, Any]], avail_cids: List[str], ch: int, base_cv_mse: float
    ) -> Optional[Dict[str, Any]]:
        """Screen candidate subsets of upstream concepts via 3-fold action-stratified OOS CV + BIC penalty.
        Avoids spurious edges: e.g. on a c2-only channel, selects ONLY [c2] rather than [c1, c2]!
        """
        folds = _action_stratified_kfolds(rows, k=3)
        if not folds or not avail_cids:
            return None

        # Candidate subsets: each singleton [c_i], plus pairs/full up to len 3
        subsets: List[Tuple[List[str], str]] = []
        for cid in avail_cids:
            subsets.append(([cid], "single"))
            subsets.append(([cid], "full"))
        if len(avail_cids) >= 2:
            subsets.append((list(avail_cids), "full"))

        best_choice = None
        # Penalize extra parameters via BIC-like factor so simpler/exact subsets win cleanly
        best_score = base_cv_mse * 0.90  # Must beat base RFF by at least 10% OOS CV!

        for sub_cids, mode in subsets:
            sq_errs = []
            for tr_idx, va_idx in folds:
                tr_r = [rows[i] for i in tr_idx]
                va_r = [rows[i] for i in va_idx]
                w, _ = self._fit_action_comp_channel(tr_r, sub_cids, ch, reg=0.06, term_mode=mode)
                for r in va_r:
                    pred = self._predict_action_comp_channel(w, np.asarray(r["x"]), int(r["a"]), sub_cids, term_mode=mode)
                    sq_errs.append((pred - float(r["y"][ch])) ** 2)
            cv_mse = float(np.mean(sq_errs))
            # Mild complexity penalty per extra upstream concept so unrelated concepts aren't spuriously attached
            bic_pen = 1.0 + 0.045 * len(sub_cids) + (0.04 if mode == "full" else 0.0)
            pen_score = cv_mse * bic_pen
            if pen_score < best_score:
                best_score = pen_score
                best_choice = {"cids": list(sub_cids), "mode": mode, "cv_mse": cv_mse}

        if best_choice is None:
            return None
        w_full, specs = self._fit_action_comp_channel(
            rows, best_choice["cids"], ch, reg=0.05, term_mode=best_choice["mode"]
        )
        best_choice["weights"] = w_full.tolist()
        best_choice["n_terms"] = len(specs)
        return best_choice

    # --- Epistemic Scope Variance Monitor (Unidentifiable Region HOLD) ---

    def _fit_epistemic_scope_monitor(self, stage: str, rows: List[Dict[str, Any]]) -> None:
        """Fit out-of-sample residual variance predictor to detect unidentifiable high-variance regions."""
        fit_idx, val_idx = _action_stratified_split(rows, 0.30)
        fit_r = [rows[i] for i in fit_idx]
        val_r = [rows[i] for i in val_idx]
        if len(fit_r) < 8 or len(val_r) < 4:
            self.var_models[stage] = {"enabled": False}
            return

        # Compute OOS squared residuals using a temporary model trained ONLY on fit_r (no in-sample leakage!)
        tmp_base = GenericRFFRidge(self.dim, self.n_actions, self.out_dim, n_rff=16, seed=self.seed + ord(stage))
        tmp_base.fit(fit_r, reg=0.08)

        # If stage has approved comp_model, refit on fit_r for accurate OOS residual estimation
        cm = self.comp_models.get(stage)
        val_sq = []
        for r in val_r:
            x = np.asarray(r["x"], dtype=float)
            a = int(r["a"])
            y = np.asarray(r["y"], dtype=float)
            if cm and cm.get("approved"):
                pred = np.zeros(self.out_dim, dtype=float)
                for ch in range(self.out_dim):
                    ch_spec = cm["channels"][ch]
                    if ch_spec is not None:
                        w_ch, _ = self._fit_action_comp_channel(fit_r, ch_spec["cids"], ch, reg=0.06, term_mode=ch_spec["mode"])
                        pred[ch] = self._predict_action_comp_channel(w_ch, x, a, ch_spec["cids"], term_mode=ch_spec["mode"])
                    else:
                        pred[ch] = tmp_base.predict(x, a)[ch]
            else:
                pred = tmp_base.predict(x, a)
            val_sq.append(float(np.mean((y - pred) ** 2)))

        val_sq_arr = np.array(val_sq, dtype=float)
        # Fit simple linear model predicting log(1 + sq_err) from x on OOS val_r
        Xv = np.array([np.concatenate([[1.0], np.asarray(r["x"], dtype=float)]) for r in val_r])
        yv = np.log1p(val_sq_arr)
        w_var = np.linalg.solve(Xv.T @ Xv + 0.5 * np.eye(Xv.shape[1]), Xv.T @ yv)
        # Only activate HOLD detector if OOS residuals exhibit genuine high-variance heterogeneity!
        high_var_detected = bool(np.percentile(val_sq_arr, 80) > 0.65 and np.mean(val_sq_arr) > 0.28)
        self.var_models[stage] = {
            "enabled": high_var_detected,
            "w_var": w_var.tolist(),
            "threshold": math.log1p(0.55),
            "oos_mean_sq": float(np.mean(val_sq_arr)),
            "oos_p80_sq": float(np.percentile(val_sq_arr, 80)),
        }

    def should_hold(self, stage: str, x: np.ndarray) -> bool:
        vm = self.var_models.get(stage)
        if not vm or not vm.get("enabled"):
            return False
        w_var = np.asarray(vm["w_var"], dtype=float)
        feat = np.concatenate([[1.0], np.asarray(x, dtype=float)])
        pred_log_var = float(feat @ w_var)
        return bool(pred_log_var > float(vm["threshold"]))

    # --- Main Stage Learning (Stages A, B, C) ---

    def learn_stage(self, stage: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Learn from public stage rows (x, a, y, x_next), discovering atomic or compositional concepts."""
        self.rows[stage] = copy.deepcopy(rows)
        self.n_queries_total += len(rows)

        # 1. Fit base RFF model & transition model
        base = GenericRFFRidge(self.dim, self.n_actions, self.out_dim, n_rff=16, seed=self.seed + ord(stage))
        base.fit(rows, reg=0.08)
        self.base_models[stage] = base

        if rows and "x_next" in rows[0]:
            t_rows = [{"x": r["x"], "a": r["a"], "y": r["x_next"]} for r in rows]
            tm = GenericRFFRidge(self.dim, self.n_actions, self.dim, n_rff=12, seed=self.seed + ord(stage) + 500)
            tm.fit(t_rows, reg=0.06)
            self.trans_models[stage] = tm

        # Compute base RFF 3-fold OOS CV MSE per channel
        folds = _action_stratified_kfolds(rows, k=3)
        base_ch_cv = []
        for ch in range(self.out_dim):
            errs = []
            for tr_idx, va_idx in folds:
                tr_r = [rows[i] for i in tr_idx]
                va_r = [rows[i] for i in va_idx]
                tb = GenericRFFRidge(self.dim, self.n_actions, self.out_dim, n_rff=16, seed=self.seed + ord(stage))
                tb.fit(tr_r, reg=0.08)
                for r in va_r:
                    p = tb.predict(np.asarray(r["x"]), int(r["a"]))[ch]
                    errs.append((float(p) - float(r["y"][ch])) ** 2)
            base_ch_cv.append(float(np.mean(errs)))

        summary: Dict[str, Any] = {
            "stage": stage,
            "base_cv_mse": float(np.mean(base_ch_cv)),
            "discovered_concept": None,
            "compositional_approved": False,
            "used_parent_cids": [],
        }

        # 2. Try compositional reuse of previously discovered concepts (if enabled and bank non-empty!)
        avail_cids = self._active_atomic_cids()
        comp_approved_any = False
        if self.allow_composition and avail_cids:
            ch_specs: List[Optional[Dict[str, Any]]] = []
            used_parents: set[str] = set()
            comp_ch_cv = []
            for ch in range(self.out_dim):
                spec = self._screen_channel_concept_subset(rows, avail_cids, ch, base_ch_cv[ch])
                ch_specs.append(spec)
                if spec is not None:
                    comp_approved_any = True
                    used_parents.update(spec["cids"])
                    comp_ch_cv.append(spec["cv_mse"])
                else:
                    comp_ch_cv.append(base_ch_cv[ch])

            if comp_approved_any:
                self.concept_counter += 1
                comp_cid = f"c{self.concept_counter}_{stage}_comp"
                n_w = sum(len(s["weights"]) for s in ch_specs if s is not None)
                cnode = ConceptNode(
                    cid=comp_cid,
                    kind="compositional",
                    discovered_stage=stage,
                    params={"stage": stage, "n_weights": n_w},
                    parent_ids=sorted(list(used_parents)),
                    oos_gain=float((np.mean(base_ch_cv) - np.mean(comp_ch_cv)) / (np.mean(base_ch_cv) + 1e-9)),
                )
                self.concept_bank[comp_cid] = cnode
                self.concept_order.append(comp_cid)
                # Record explicit concept-to-concept DAG edges with per-channel dependency
                for pid in sorted(list(used_parents)):
                    dep_chs = [ch for ch, s in enumerate(ch_specs) if s is not None and pid in s["cids"]]
                    self.concept_edges.append(
                        {"src": pid, "dst": comp_cid, "stage": stage, "channels": dep_chs}
                    )
                self.comp_models[stage] = {
                    "approved": True,
                    "comp_cid": comp_cid,
                    "channels": ch_specs,
                    "comp_cv_mse": float(np.mean(comp_ch_cv)),
                }
                summary["compositional_approved"] = True
                summary["discovered_concept"] = comp_cid
                summary["used_parent_cids"] = sorted(list(used_parents))
                self.discovery_trace.append(
                    {
                        "stage": stage,
                        "event": "APPROVE_COMPOSITIONAL_CONCEPT",
                        "cid": comp_cid,
                        "parents": sorted(list(used_parents)),
                        "oos_gain": cnode.oos_gain,
                    }
                )

        # 3. If NOT using composition (or no composition approved) and atomic discovery is allowed,
        #    run generic atomic concept discovery (oblique_gate vs oblique_ridge) on residuals!
        if self.allow_atomic_discovery and not comp_approved_any and len(rows) >= 24:
            gate_params, gate_gain = _discover_oblique_gate(rows, self.dim, self.n_actions, self.out_dim, self.rng)
            ridge_params, ridge_gain = _discover_oblique_ridge(rows, self.dim, self.n_actions, self.out_dim, self.rng)

            best_kind = None
            best_params = None
            best_gain = 0.0
            if gate_gain >= ridge_gain and gate_gain > 0.30:
                best_kind, best_params, best_gain = "oblique_gate", gate_params, gate_gain
            elif ridge_gain > 0.30:
                best_kind, best_params, best_gain = "oblique_ridge", ridge_params, ridge_gain

            if best_kind is not None and best_params is not None:
                self.concept_counter += 1
                cid = f"c{self.concept_counter}_{stage}"
                node = ConceptNode(
                    cid=cid,
                    kind=best_kind,
                    discovered_stage=stage,
                    params=best_params,
                    parent_ids=[],
                    oos_gain=best_gain,
                )
                self.concept_bank[cid] = node
                self.concept_order.append(cid)
                # Fit stage predictor using this newly discovered atomic concept!
                ch_specs = []
                for ch in range(self.out_dim):
                    w_ch, specs = self._fit_action_comp_channel(rows, [cid], ch, reg=0.04, term_mode="single")
                    ch_specs.append({"cids": [cid], "mode": "single", "weights": w_ch.tolist(), "n_terms": len(specs)})
                self.comp_models[stage] = {
                    "approved": True,
                    "comp_cid": cid,
                    "channels": ch_specs,
                    "atomic_only": True,
                }
                summary["discovered_concept"] = cid
                self.discovery_trace.append(
                    {"stage": stage, "event": "APPROVE_ATOMIC_CONCEPT", "cid": cid, "kind": best_kind, "oos_gain": best_gain}
                )

        # 4. Fit epistemic scope variance monitor strictly out-of-sample
        self._fit_epistemic_scope_monitor(stage, rows)
        return summary

    # --- Continuous Stage D Revision & Selective Upstream-to-Downstream Propagation (Phase 4) ---

    def learn_continuous_stage_d(self, rows_d: List[Dict[str, Any]], prev_stage: str = "C") -> Dict[str, Any]:
        """Continuous Stage D following C: detects upstream concept refutation, revises ONLY
        the broken upstream concept & its DAG-dependent downstream channels, preserving invariant concepts!
        """
        self.rows["D"] = copy.deepcopy(rows_d)
        self.n_queries_total += len(rows_d)

        # Evaluate Stage C predictor on Stage D data per channel BEFORE revising
        pre_ch_mse = []
        for ch in range(self.out_dim):
            errs = []
            for r in rows_d:
                p = self.predict(prev_stage, np.asarray(r["x"]), int(r["a"]))[ch]
                errs.append((float(p) - float(r["y"][ch])) ** 2)
            pre_ch_mse.append(float(np.mean(errs)))

        # Copy transition model & update with combined C+D data
        t_rows = [{"x": r["x"], "a": r["a"], "y": r["x_next"]} for r in rows_d if "x_next" in r]
        if t_rows:
            tm = GenericRFFRidge(self.dim, self.n_actions, self.dim, n_rff=12, seed=self.seed + ord("D") + 500)
            tm.fit(t_rows, reg=0.06)
            self.trans_models["D"] = tm

        # Fit fallback base RFF on D
        base_d = GenericRFFRidge(self.dim, self.n_actions, self.out_dim, n_rff=16, seed=self.seed + ord("D"))
        base_d.fit(rows_d, reg=0.08)
        self.base_models["D"] = base_d

        # Check if Stage C model already fits Stage D well (no law refutation -> e.g. unseen combination!)
        broken_channels = [ch for ch, m in enumerate(pre_ch_mse) if m > 0.35]
        cm_prev = self.comp_models.get(prev_stage)

        if not broken_channels:
            # No upstream refutation! Preserve Stage C compositional structure and gently refine on C+D
            if cm_prev and cm_prev.get("approved"):
                combined = self.rows.get(prev_stage, []) + rows_d
                new_chs = []
                for ch, spec in enumerate(cm_prev["channels"]):
                    if spec is not None:
                        w_ch, _ = self._fit_action_comp_channel(
                            combined, spec["cids"], ch, reg=0.05, term_mode=spec["mode"]
                        )
                        ns = copy.deepcopy(spec)
                        ns["weights"] = w_ch.tolist()
                        new_chs.append(ns)
                    else:
                        new_chs.append(None)
                self.comp_models["D"] = {
                    "approved": True,
                    "comp_cid": cm_prev["comp_cid"],
                    "channels": new_chs,
                    "propagated_from": prev_stage,
                }
            self._fit_epistemic_scope_monitor("D", rows_d)
            return {
                "stage": "D",
                "shift_detected": False,
                "broken_channels": [],
                "revised_upstream_cid": None,
                "preserved_channels": list(range(self.out_dim)),
                "pre_ch_mse": pre_ch_mse,
            }

        # Shift / refutation detected!
        preserved_channels = [ch for ch in range(self.out_dim) if ch not in broken_channels]
        revised_upstream_cid = None

        if cm_prev and cm_prev.get("approved") and self.allow_composition:
            # Generic DAG attribution: find upstream concept connected to broken channels
            # and NOT responsible for unbroken/preserved channels!
            broken_parents: set[str] = set()
            preserved_parents: set[str] = set()
            for ch in broken_channels:
                spec = cm_prev["channels"][ch]
                if spec is not None:
                    broken_parents.update(spec["cids"])
            for ch in preserved_channels:
                spec = cm_prev["channels"][ch]
                if spec is not None:
                    preserved_parents.update(spec["cids"])

            suspect_cids = sorted(list(broken_parents - preserved_parents))
            if not suspect_cids:
                suspect_cids = sorted(list(broken_parents))

            # Revise the suspect upstream concept on Stage D broken-channel observations!
            if suspect_cids:
                target_cid = suspect_cids[0]
                node = self.concept_bank[target_cid]
                # Construct rows focusing on broken channels to re-estimate upstream concept
                sub_rows_d = [
                    {"x": r["x"], "a": r["a"], "y": [r["y"][ch] for ch in broken_channels]} for r in rows_d
                ]
                if node.kind == "oblique_gate":
                    # Re-optimize threshold & polarity (and direction) on Stage D
                    # First test fast polarity/threshold shift along existing direction w, plus full oblique search
                    w_old = np.asarray(node.params["w"], dtype=float)
                    best_cfg = None
                    best_err = 1e18
                    # Test candidate (polarity, tau) grid using Stage D compositional fit on broken channels
                    old_params = copy.deepcopy(node.params)
                    for pol_try in (-1.0, 1.0):
                        for tau_try in np.linspace(-0.75, 0.75, 19):
                            node.params["polarity"] = float(pol_try)
                            node.params["tau"] = float(tau_try)
                            tot_e = 0.0
                            for ch in broken_channels:
                                spec = cm_prev["channels"][ch]
                                if spec is not None:
                                    w_ch, _ = self._fit_action_comp_channel(
                                        rows_d, spec["cids"], ch, reg=0.06, term_mode=spec["mode"]
                                    )
                                    for r in rows_d:
                                        p = self._predict_action_comp_channel(
                                            w_ch, np.asarray(r["x"]), int(r["a"]), spec["cids"], term_mode=spec["mode"]
                                        )
                                        tot_e += (p - float(r["y"][ch])) ** 2
                            if tot_e < best_err:
                                best_err = tot_e
                                best_cfg = (float(pol_try), float(tau_try))
                    if best_cfg is not None:
                        node.params["polarity"] = best_cfg[0]
                        node.params["tau"] = best_cfg[1]
                        node.revision_count += 1
                        revised_upstream_cid = target_cid
                        self.revision_history.append(
                            {
                                "stage": "D",
                                "event": "REVISE_UPSTREAM_CONCEPT_AND_PROPAGATE",
                                "revised_cid": target_cid,
                                "old_params": old_params,
                                "new_params": copy.deepcopy(node.params),
                                "broken_channels": broken_channels,
                                "preserved_channels": preserved_channels,
                            }
                        )
                    else:
                        node.params = old_params

            # Selectively propagate revision ONLY to channels depending on revised_upstream_cid;
            # keep preserved channels frozen from Stage C!
            new_chs: List[Optional[Dict[str, Any]]] = []
            for ch in range(self.out_dim):
                spec = cm_prev["channels"][ch]
                if ch in preserved_channels and spec is not None:
                    # PRESERVED UNTOUCHED from Stage C!
                    new_chs.append(copy.deepcopy(spec))
                elif spec is not None:
                    w_ch, _ = self._fit_action_comp_channel(
                        rows_d, spec["cids"], ch, reg=0.05, term_mode=spec["mode"]
                    )
                    ns = copy.deepcopy(spec)
                    ns["weights"] = w_ch.tolist()
                    new_chs.append(ns)
                else:
                    new_chs.append(None)
            self.comp_models["D"] = {
                "approved": True,
                "comp_cid": cm_prev["comp_cid"],
                "channels": new_chs,
                "revised_upstream_cid": revised_upstream_cid,
                "preserved_channels": preserved_channels,
            }
        else:
            # Static or blocked arm: simply resets base RFF on Stage D
            self.revision_history.append(
                {"stage": "D", "event": "RESET_STATIC_LOCAL_ON_D", "broken_channels": broken_channels}
            )

        self._fit_epistemic_scope_monitor("D", rows_d)
        return {
            "stage": "D",
            "shift_detected": True,
            "broken_channels": broken_channels,
            "revised_upstream_cid": revised_upstream_cid,
            "preserved_channels": preserved_channels,
            "pre_ch_mse": pre_ch_mse,
        }

    # --- Prediction & 3-Step Goal Planning ---

    def predict(self, stage: str, x: np.ndarray, a: int) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        base_pred = self.base_models[stage].predict(x_arr, int(a))
        cm = self.comp_models.get(stage)
        if not cm or not cm.get("approved"):
            return base_pred
        out = np.copy(base_pred)
        for ch, spec in enumerate(cm["channels"]):
            if spec is not None:
                w = np.asarray(spec["weights"], dtype=float)
                out[ch] = self._predict_action_comp_channel(w, x_arr, int(a), spec["cids"], term_mode=spec["mode"])
        return out

    def predict_holdout(self, stage: str, inputs: List[Dict[str, Any]]) -> Tuple[List[List[float]], List[bool]]:
        preds = []
        holds = []
        for item in inputs:
            x = np.asarray(item["x"], dtype=float)
            a = int(item["a"])
            preds.append(self.predict(stage, x, a).tolist())
            holds.append(self.should_hold(stage, x))
        return preds, holds

    def plan_goal(self, stage: str, x0: List[float], reward_weights: List[float], target: float, horizon: int = 3) -> List[int]:
        """Exact brute-force 3-step rollout over public numeric reward_weights & target (ZERO family info)."""
        rw = np.asarray(reward_weights, dtype=float)
        tm = self.trans_models.get(stage)
        best_ret = -1e18
        best_seq = [0] * horizon

        def recurse(depth: int, cur_x: np.ndarray, acc_ret: float, seq: List[int]) -> None:
            nonlocal best_ret, best_seq
            if depth == horizon:
                if acc_ret > best_ret:
                    best_ret = acc_ret
                    best_seq = list(seq)
                return
            for a in range(self.n_actions):
                y_hat = self.predict(stage, cur_x, a)
                sc = float(np.dot(rw, y_hat))
                step_r = -((sc - target) ** 2)
                nxt_x = np.clip(tm.predict(cur_x, a), -1.45, 1.45) if tm is not None else cur_x
                seq.append(a)
                recurse(depth + 1, nxt_x, acc_ret + step_r, seq)
                seq.pop()

        recurse(0, np.asarray(x0, dtype=float), 0.0, [])
        return best_seq

    def param_count(self, stage: str) -> int:
        total = self.base_models[stage].param_count() if stage in self.base_models else 0
        if stage in self.trans_models:
            total += self.trans_models[stage].param_count()
        for node in self.concept_bank.values():
            total += node.param_count()
        cm = self.comp_models.get(stage)
        if cm and cm.get("approved"):
            for s in cm["channels"]:
                if s is not None:
                    total += len(s["weights"])
        return int(total)


# =============================================================================
# PHASE 2 CORE: HIGH-FANOUT SHARED FACTOR WITH GATED SELECTIVE ROUTING (H9-A)
# =============================================================================


class HighFanoutSharedCore:
    """Core learner for Phase 2 (H9-A): discovers pre-shift shared loading vector l via SVD,
    then performs gated post-shift residual routing (pooled shared factor update when aligned,
    selective per-channel local revision when unaligned/private/misspecified).
    """

    def __init__(self, seed: int, K: int, dim: int = 4, n_rff: int = 12):
        self.seed = int(seed)
        self.K = int(K)
        self.dim = int(dim)
        self.n_rff = int(n_rff)
        rng = np.random.default_rng(self.seed * 61 + 11)
        self.W_rff = rng.normal(0.0, 0.85, size=(self.dim + 1, self.n_rff))
        self.b_rff = rng.uniform(0.0, 2.0 * math.pi, size=self.n_rff)
        self.feat_dim = 1 + self.dim + self.n_rff
        self.W_pre = np.zeros((self.feat_dim, self.K), dtype=float)
        self.W_eff = np.zeros((self.feat_dim, self.K), dtype=float)
        self.loadings_hat = np.zeros(self.K, dtype=float)
        self.pre_ch_var = np.ones(self.K, dtype=float) * 0.25
        self.last_route = "NONE"
        self.last_alignment = 0.0

    def _phi(self, x: np.ndarray, a: int) -> np.ndarray:
        xa = np.concatenate([np.asarray(x, dtype=float), [float(a - 1) * 0.6]])
        rff = np.cos(xa @ self.W_rff + self.b_rff) * math.sqrt(2.0 / self.n_rff)
        return np.concatenate([[1.0], np.asarray(x, dtype=float), rff])

    def fit_pre(self, pre_rows: List[Dict[str, Any]]) -> None:
        X = np.array([self._phi(r["x"], int(r["a"])) for r in pre_rows])
        Y = np.array([r["y"] for r in pre_rows], dtype=float)
        self.W_pre = np.linalg.solve(X.T @ X + 0.12 * np.eye(X.shape[1]), X.T @ Y)
        self.W_eff = np.copy(self.W_pre)

        # Estimate per-channel baseline OOS residual variance via split
        split = max(8, int(0.75 * len(pre_rows)))
        W_tr = np.linalg.solve(X[:split].T @ X[:split] + 0.12 * np.eye(X.shape[1]), X[:split].T @ Y[:split])
        R_val = Y[split:] - X[split:] @ W_tr
        self.pre_ch_var = np.maximum(0.04, np.mean(R_val ** 2, axis=0))

        # Discover shared loading vector l_hat via top right singular vector of fitted pre-shift signal
        Y_hat_pre = X @ self.W_pre
        _, _, vt = np.linalg.svd(Y_hat_pre - np.mean(Y_hat_pre, axis=0, keepdims=True), full_matrices=False)
        self.loadings_hat = vt[0] * math.sqrt(self.K)

    def adapt_post(self, post_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n_post = len(post_rows)
        self.W_eff = np.copy(self.W_pre)
        if n_post == 0:
            return {"route": "NONE", "alignment": 0.0, "n_revised_channels": 0}

        X = np.array([self._phi(r["x"], int(r["a"])) for r in post_rows])
        Y = np.array([r["y"] for r in post_rows], dtype=float)
        R = Y - X @ self.W_pre  # (n_post, K)

        l_norm = float(np.linalg.norm(self.loadings_hat)) + 1e-12
        l_unit = self.loadings_hat / l_norm

        # Measure fraction of post-shift residual energy aligned with pre-shift shared loading l_unit
        proj_vec = R @ l_unit  # (n_post,)
        tot_energy = float(np.sum(R ** 2)) + 1e-12
        aligned_energy = float(np.sum(proj_vec ** 2))
        alignment = aligned_energy / tot_energy
        self.last_alignment = alignment

        # Adaptive threshold: random orthogonal shift has expected alignment ~ 1/K
        align_thresh = max(0.32, min(0.55, 3.2 / float(self.K) + 0.15))
        per_ch_err = np.mean(R ** 2, axis=0)
        ch_ratio = per_ch_err / (self.pre_ch_var + 1e-6)
        shifted_mask = ch_ratio > 2.0

        if alignment >= align_thresh and float(np.mean(shifted_mask)) >= 0.45:
            # SHARED FACTOR UPDATE: project residual across ALL K outputs onto l_unit!
            # Averages independent cross-channel noise by factor K while using only n_post states!
            lam_shared = 0.25 if n_post <= 3 else (0.18 if n_post <= 6 else 0.12)
            delta_u = np.linalg.solve(X.T @ X + lam_shared * np.eye(X.shape[1]), X.T @ proj_vec)
            self.W_eff = self.W_pre + np.outer(delta_u, l_unit)
            # If n_post is ample (>=12), allow gentle empirical residual refinement on remaining orthogonal residual
            if n_post >= 12:
                R_rem = R - np.outer(X @ delta_u, l_unit)
                rem_ratio = np.mean(R_rem ** 2, axis=0) / (self.pre_ch_var + 1e-6)
                extra_mask = rem_ratio > 2.2
                if np.any(extra_mask):
                    dW_rem = np.linalg.solve(X.T @ X + 0.35 * np.eye(X.shape[1]), X.T @ R_rem[:, extra_mask])
                    self.W_eff[:, extra_mask] += dW_rem
            self.last_route = "SHARED_FACTOR_POOLED"
            return {"route": self.last_route, "alignment": alignment, "n_revised_channels": self.K}

        # SELECTIVE PER-CHANNEL LOCAL REVISION (protects invariant channels & avoids misspecified over-sharing!)
        n_rev = int(np.sum(shifted_mask))
        if n_rev > 0:
            lam_loc = 0.45 if n_post <= 6 else 0.18
            dW = np.linalg.solve(X.T @ X + lam_loc * np.eye(X.shape[1]), X.T @ R[:, shifted_mask])
            self.W_eff[:, shifted_mask] += dW
            self.last_route = "SELECTIVE_LOCAL_ONLY"
        else:
            self.last_route = "HOLD_NO_SHIFT"
        return {"route": self.last_route, "alignment": alignment, "n_revised_channels": n_rev}

    def predict_batch(self, inputs: List[Dict[str, Any]]) -> np.ndarray:
        X = np.array([self._phi(r["x"], int(r["a"])) for r in inputs])
        return X @ self.W_eff

    def param_count(self) -> int:
        return int(self.W_eff.size + self.loadings_hat.size)


# =============================================================================
# PHASE 3 CORE: HYPOTHESIS-RE-EXECUTING FAILURE MEMORY CORE (H9-C)
# =============================================================================


class FailureContentCore:
    """Core learner for Phase 3 (H9-C) that stores ACTUAL SERIALIZED REFUTED HYPOTHESIS PREDICTORS
    and re-executes them on Stage D menu candidates to pick hypothesis-discriminating queries.
    """

    def __init__(self, seed: int, arm: str, dim: int = 4, n_actions: int = 3, out_dim: int = 2):
        self.seed = int(seed)
        self.arm = str(arm)
        self.dim = int(dim)
        self.n_actions = int(n_actions)
        self.out_dim = int(out_dim)
        self.rng = np.random.default_rng(self.seed * 173 + 29)

        self.model_A = GenericRFFRidge(dim, n_actions, out_dim, n_rff=16, seed=seed + 10, reg=0.06)
        self.model_C = GenericRFFRidge(dim, n_actions, out_dim, n_rff=16, seed=seed + 10, reg=0.06)
        self.model_D = GenericRFFRidge(dim, n_actions, out_dim, n_rff=16, seed=seed + 10, reg=0.06)

        self.rows_A: List[Dict[str, Any]] = []
        self.rows_C: List[Dict[str, Any]] = []
        self.rows_D: List[Dict[str, Any]] = []

        # Failure memory stores FULL serialized refuted hypothesis predictors!
        self.failure_memory: List[Dict[str, Any]] = []
        self.permanent_blacklist: set[str] = set()
        self.reapproved_hyp_id: Optional[str] = None
        self.used_reapproved_predictor: bool = False

    def learn_stage_a(self, rows_a: List[Dict[str, Any]]) -> None:
        self.rows_A = copy.deepcopy(rows_a)
        self.model_A.fit(rows_a, reg=0.06)

    def learn_stage_c(self, rows_c: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.rows_C = copy.deepcopy(rows_c)
        # Lock pre-refutation predictions of h_0 (model_A) on Stage C!
        preds_a_on_c = self.model_A.predict_batch(rows_c)
        y_c = np.array([r["y"] for r in rows_c], dtype=float)
        ref_mse = float(np.mean((preds_a_on_c - y_c) ** 2))
        lock_sha = _sha256(np.round(preds_a_on_c, 6).tolist())

        # Fit new Stage C predictor h_C
        self.model_C.fit(rows_c, reg=0.06)
        c_mse = float(np.mean((self.model_C.predict_batch(rows_c) - y_c) ** 2))

        refuted = ref_mse > max(0.30, 3.0 * c_mse)
        if refuted:
            hyp_id = f"hyp_A_{self.seed}"
            entry = {
                "hyp_id": hyp_id,
                "refuted_at_stage": "C",
                "refutation_mse": ref_mse,
                "locked_pre_refutation_sha256": lock_sha,
                # FULL callable serialized predictor (NOT just a boolean flag or leverage score!)
                "predictor": self.model_A.serialize(),
                "competing_predictor": self.model_C.serialize(),
                "falsifying_examples": rows_c[:6],
            }
            self.failure_memory.append(entry)
            if self.arm == "PERMANENT_REJECTION":
                self.permanent_blacklist.add(hyp_id)

        # Initialize D predictor from C
        self.model_D = GenericRFFRidge.deserialize(self.model_C.serialize())
        return {"refuted": refuted, "refutation_mse": ref_mse, "locked_pre_refutation_sha256": lock_sha}

    def inject_shuffled_failure_memory(self, foreign_memory: List[Dict[str, Any]]) -> None:
        """Used strictly for FAILURE_CONTENT_SHUFFLED ablation: replaces stored hypothesis content
        with a real serialized refuted hypothesis from a different world!
        """
        self.failure_memory = copy.deepcopy(foreign_memory)

    def _compute_leverage(self, x_cand: np.ndarray, a_cand: int, ref_rows: List[Dict[str, Any]]) -> float:
        X_ref = np.array([self.model_C.features(np.asarray(r["x"]), int(r["a"])) for r in ref_rows])
        cov_inv = np.linalg.inv(X_ref.T @ X_ref + 0.15 * np.eye(X_ref.shape[1]))
        phi = self.model_C.features(x_cand, a_cand)
        return float(phi @ cov_inv @ phi)

    def select_next_menu_query(self, menu_D: List[Dict[str, Any]], queried_ids: set[int]) -> int:
        """Select next menu item in Stage D strictly according to arm policy."""
        avail = [m for m in menu_D if int(m["menu_id"]) not in queried_ids]
        if not avail:
            return int(menu_D[0]["menu_id"])

        if self.arm == "RANDOM_QUERY":
            pick = avail[int(self.rng.integers(0, len(avail)))]
            return int(pick["menu_id"])

        # Prepare leverage matrix over Stage C + already queried Stage D rows
        hist_rows = self.rows_C + self.rows_D
        X_ref = np.array([self.model_C.features(np.asarray(r["x"]), int(r["a"])) for r in hist_rows])
        cov_inv = np.linalg.inv(X_ref.T @ X_ref + 0.15 * np.eye(X_ref.shape[1]))

        # Also track raw state norm leverage (what pure global leverage maximizes!)
        X_raw = np.array([np.asarray(r["x"], dtype=float) for r in hist_rows])
        raw_cov_inv = np.linalg.inv(X_raw.T @ X_raw + 0.15 * np.eye(self.dim))

        # Deserialize stored refuted hypothesis predictors if arm uses hypothesis content
        refuted_models: List[GenericRFFRidge] = []
        if self.arm in ("FAILURE_CONTENT_FULL", "FAILURE_CONTENT_SHUFFLED", "PERMANENT_REJECTION") and self.failure_memory:
            for mem in self.failure_memory:
                refuted_models.append(GenericRFFRidge.deserialize(mem["predictor"]))

        best_id = int(avail[0]["menu_id"])
        best_score = -1e18

        # Diversity penalty so we don't pick redundant nearly-identical points
        q_xs = [np.asarray(r["x"], dtype=float) for r in self.rows_D]

        for m in avail:
            mid = int(m["menu_id"])
            x = np.asarray(m["x"], dtype=float)
            a = int(m["a"])

            raw_lev = float(x @ raw_cov_inv @ x)
            rff_lev = float(self.model_C.features(x, a) @ cov_inv @ self.model_C.features(x, a))
            novelty = min([float(np.linalg.norm(x - qx)) for qx in q_xs]) if q_xs else 1.0

            if self.arm == "GLOBAL_LEVERAGE":
                score = raw_lev + 0.15 * rff_lev + 0.05 * novelty

            elif self.arm == "FAILURE_EXISTS_ONLY":
                # H008's exact flaw: checks only `if self.failure_memory:` and boosts global leverage!
                fm_flag = 1.0 if len(self.failure_memory) > 0 else 0.0
                score = (0.25 * fm_flag + 1.0) * raw_lev + 0.15 * rff_lev + 0.05 * novelty

            elif self.arm in ("FAILURE_CONTENT_BLOCK", "EXPERIENCE_REPLAY"):
                # Blocks failure memory content: balanced uncertainty / novelty exploration
                score = 0.35 * rff_lev + 0.30 * novelty + float(self.rng.uniform(0.0, 0.08))

            elif self.arm in ("FAILURE_CONTENT_FULL", "FAILURE_CONTENT_SHUFFLED", "PERMANENT_REJECTION"):
                # ACTUAL RE-EXECUTION OF STORED REFUTED HYPOTHESIS PREDICTOR!
                cur_pred = self.model_D.predict(x, a)
                disagree = 0.0
                for rm in refuted_models:
                    ref_pred = rm.predict(x, a)
                    disagree = max(disagree, float(np.linalg.norm(cur_pred - ref_pred)))
                # Hypothesis-specific disagreement drives selection (+ small novelty for coverage)
                score = disagree + 0.12 * novelty
            else:
                score = float(self.rng.random())

            if score > best_score:
                best_score = score
                best_id = mid

        return best_id

    def observe_d_and_update(self, row_d: Dict[str, Any]) -> None:
        self.rows_D.append(copy.deepcopy(row_d))
        self.reapproved_hyp_id = None
        self.used_reapproved_predictor = False

        # Candidate 1: Fit Stage D model from D observations (shrunk toward model_C for stability)
        # Solve residual delta on top of model_C so unchanged directions are preserved!
        res_rows = []
        for r in self.rows_D:
            base_p = self.model_C.predict(np.asarray(r["x"]), int(r["a"]))
            res_rows.append({"x": r["x"], "a": r["a"], "y": (np.asarray(r["y"]) - base_p).tolist()})
        delta_m = GenericRFFRidge(self.dim, self.n_actions, self.out_dim, n_rff=16, seed=self.seed + 10, reg=0.18)
        delta_m.fit(res_rows, reg=0.18)
        self.model_D = GenericRFFRidge.deserialize(self.model_C.serialize())
        self.model_D.weights = self.model_C.weights + delta_m.weights

        if self.arm == "EXPERIENCE_REPLAY":
            # Replays A + C + weighted D buffer
            buf = self.rows_A[-12:] + self.rows_C[-12:] + self.rows_D * 3
            self.model_D.fit(buf, reg=0.08)
            return

        # Candidate 2: Test stored refuted hypotheses for RE-APPROVAL (only if content enabled & not blacklisted!)
        if self.arm in ("FAILURE_CONTENT_FULL", "FAILURE_CONTENT_SHUFFLED") and self.failure_memory and len(self.rows_D) >= 3:
            y_d = np.array([r["y"] for r in self.rows_D], dtype=float)
            c_err = float(np.mean((self.model_C.predict_batch(self.rows_D) - y_d) ** 2))
            for mem in self.failure_memory:
                hid = str(mem["hyp_id"])
                if hid in self.permanent_blacklist:
                    continue
                rm = GenericRFFRidge.deserialize(mem["predictor"])
                rm_err = float(np.mean((rm.predict_batch(self.rows_D) - y_d) ** 2))
                # Re-approve refuted hypothesis if it cleanly explains Stage D observations!
                if rm_err < 0.14 and rm_err < 0.35 * c_err:
                    self.reapproved_hyp_id = hid
                    self.used_reapproved_predictor = True
                    # Fine-tune residual on top of re-approved hypothesis!
                    res_rm = []
                    for r in self.rows_D:
                        bp = rm.predict(np.asarray(r["x"]), int(r["a"]))
                        res_rm.append({"x": r["x"], "a": r["a"], "y": (np.asarray(r["y"]) - bp).tolist()})
                    dm = GenericRFFRidge(self.dim, self.n_actions, self.out_dim, n_rff=16, seed=self.seed + 10, reg=0.35)
                    dm.fit(res_rm, reg=0.35)
                    self.model_D = GenericRFFRidge.deserialize(rm.serialize())
                    self.model_D.weights = rm.weights + dm.weights
                    break

    def predict_d_batch(self, inputs: List[Dict[str, Any]]) -> np.ndarray:
        return self.model_D.predict_batch(inputs)

    def param_count(self) -> int:
        mem_p = sum(len(m["predictor"]["weights"]) * len(m["predictor"]["weights"][0]) for m in self.failure_memory)
        return int(self.model_D.param_count() + mem_p)
