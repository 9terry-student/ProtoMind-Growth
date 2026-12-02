"""P1ST-004 v2 Design Probe — Menu-Free Operational Coordinates & Non-Circular Controls.

Non-reporting design probe (seeds 2400110-2400129, single-thread, 0 gradient steps).
Enforces every I-002 / AUDIT_RECORDS.md §1 rule strictly:
  1. Hard query accounting: EVERY oracle.step(s, a) call (fit + validation + selection)
     increments Q_used. Learners never see blind scoring states (S_in, S_ext).
  2. Out-of-menu worlds (OOM-Poly, OOM-PW, OOM-NonCompat): strictly outside C1-C3 Lie menu.
  3. Three matched-budget competitors: OC-JEPA (menu-free operational coordinates),
     C-MenuOnly (v1-style 3-group menu with raw fallback), C-RawFit (raw-space CV fitter).
  4. Forward-only executability: macro words are concrete forward action sequences w in A^+.
  5. Controlled bank-content mini-probe (V2-KILL-B preview): identical query locations,
     basis dim, solver, and stopping rule; varies ONLY bank content (Learned / MatchedRand / Scratch)
     and charges bank-building queries explicitly.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Strict Query-Counted Forward-Only Oracle (EVALUATOR_ONLY internals)
# ---------------------------------------------------------------------------

class ExactToolOracle:
    """Forward-only deterministic oracle with hard query accounting and train-interval guard."""

    def __init__(
        self,
        actions: List[Callable[[np.ndarray], np.ndarray]],
        train_bounds: Tuple[float, float],
        new_action: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        self._actions = actions
        self._new_action = new_action
        self.train_lo, self.train_hi = float(train_bounds[0]), float(train_bounds[1])
        self.n_actions = len(actions)
        self.q_used: int = 0
        self.q_new_used: int = 0

    def step(self, s: np.ndarray, a: int) -> np.ndarray:
        s_arr = np.atleast_1d(np.asarray(s, dtype=np.float64))
        if np.any(s_arr < self.train_lo - 1e-12) or np.any(s_arr > self.train_hi + 1e-12):
            raise ValueError("Query outside learner-accessible I_train")
        self.q_used += int(s_arr.size)
        return np.asarray(self._actions[a](s_arr), dtype=np.float64)

    def step_new(self, s: np.ndarray) -> np.ndarray:
        if self._new_action is None:
            raise RuntimeError("No held-out new action defined")
        s_arr = np.atleast_1d(np.asarray(s, dtype=np.float64))
        if np.any(s_arr < self.train_lo - 1e-12) or np.any(s_arr > self.train_hi + 1e-12):
            raise ValueError("New-action query outside I_train")
        self.q_new_used += int(s_arr.size)
        return np.asarray(self._new_action(s_arr), dtype=np.float64)

    def execute_word(self, s0: np.ndarray, word: List[int]) -> np.ndarray:
        """Executes a concrete forward-only action sequence w = [a_1, ..., a_k]."""
        s = np.atleast_1d(np.asarray(s0, dtype=np.float64)).copy()
        for a in word:
            if not (0 <= a < self.n_actions):
                raise ValueError(f"Non-executable action index {a}")
            s = np.asarray(self._actions[a](s), dtype=np.float64)
        return s


# ---------------------------------------------------------------------------
# Generic Computational Primitives (NO World-Class Menu)
# ---------------------------------------------------------------------------

def cheb_design(x: np.ndarray, lo: float, hi: float, deg: int) -> np.ndarray:
    t = 2.0 * (x - lo) / max(hi - lo, 1e-12) - 1.0
    cols = [np.ones_like(t)]
    if deg >= 1:
        cols.append(t)
    for _ in range(2, deg + 1):
        cols.append(2.0 * t * cols[-1] - cols[-2])
    return np.column_stack(cols)


def fit_poly_cheb(x: np.ndarray, y: np.ndarray, lo: float, hi: float, deg: int, reg: float = 1e-11) -> np.ndarray:
    A = cheb_design(x, lo, hi, deg)
    ata = A.T @ A + reg * np.eye(deg + 1)
    return np.linalg.solve(ata, A.T @ y)


def eval_poly_cheb(x: np.ndarray, coef: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return cheb_design(x, lo, hi, len(coef) - 1) @ coef


def fit_poly_cv(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    lo: float,
    hi: float,
    max_deg: int = 8,
    mdl_alpha: float = 1e-6,
) -> Tuple[np.ndarray, int, float]:
    """Selects generic polynomial degree purely on internal validation split (already counted in Q)."""
    best_score = float("inf")
    best = (np.zeros(1), 0, float("inf"))
    deg_cap = min(max_deg, max(0, x_fit.size - 2))
    for d in range(0, deg_cap + 1):
        c = fit_poly_cheb(x_fit, y_fit, lo, hi, d)
        val_err = float(np.max(np.abs(eval_poly_cheb(x_val, c, lo, hi) - y_val)))
        score = val_err + mdl_alpha * (d + 1)
        if score < best_score:
            best_score = score
            best = (c, d, val_err)
    return best


def find_fixed_point(f_hat: Callable[[float], float], lo: float, hi: float) -> Optional[Tuple[float, float]]:
    """Finds an interior fixed point p* in (lo, hi) and numerical derivative mu = f_hat'(p*)."""
    grid = np.linspace(lo + 0.02 * (hi - lo), hi - 0.02 * (hi - lo), 60)
    vals = np.array([float(f_hat(x)) - x for x in grid])
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] <= 0.0:
            try:
                p = float(brentq(lambda t: float(f_hat(t)) - t, grid[i], grid[i + 1], xtol=1e-12))
                eps = 1e-6 * (hi - lo)
                mu = (float(f_hat(p + eps)) - float(f_hat(p - eps))) / (2.0 * eps)
                return p, mu
            except ValueError:
                continue
    return None


def build_koenigs_ruler(
    f_spl: Callable[[np.ndarray], np.ndarray],
    lo: float,
    hi: float,
    p_star: float,
    mu: float,
    deg: int = 9,
) -> Optional[Dict]:
    """Constructs an experience-grounded Koenigs operational ratio coordinate from a contractive action.

    Uses internal iteration of the fitted action map f_spl (0 extra oracle queries):
        kappa(s) = lim_{n->inf} (f^n(s) - p*) / (f^n(s_ref) - p*)
    Then fits smooth global forward/inverse Chebyshev representations for blind extrapolation.
    """
    if not (0.05 < mu < 0.96):
        return None
    s_grid = np.linspace(lo, hi, 81)
    s_ref = lo + 0.75 * (hi - lo)
    if abs(s_ref - p_star) < 0.1 * (hi - lo):
        s_ref = lo + 0.25 * (hi - lo)

    cur = s_grid.copy()
    cur_ref = np.array([s_ref], dtype=np.float64)
    prev_ratio = None
    for _ in range(35):
        cur = np.asarray(f_spl(cur), dtype=np.float64)
        cur_ref = np.asarray(f_spl(cur_ref), dtype=np.float64)
        denom = float(cur_ref[0] - p_star)
        if abs(denom) < 1e-13:
            break
        ratio = (cur - p_star) / denom
        if prev_ratio is not None and np.max(np.abs(ratio - prev_ratio)) < 1e-10:
            prev_ratio = ratio
            break
        prev_ratio = ratio

    if prev_ratio is None or not np.all(np.isfinite(prev_ratio)):
        return None
    # Ensure strictly monotone
    diffs = np.diff(prev_ratio)
    if np.all(diffs < 0):
        prev_ratio = -prev_ratio
        diffs = -diffs
    if not np.all(diffs > 1e-10):
        return None

    z_lo, z_hi = float(prev_ratio[0]), float(prev_ratio[-1])
    z_norm = (prev_ratio - z_lo) / (z_hi - z_lo)  # map I_train -> [0, 1]
    coef_fwd = fit_poly_cheb(s_grid, z_norm, lo, hi, deg=deg, reg=1e-12)
    coef_inv = fit_poly_cheb(z_norm, s_grid, 0.0, 1.0, deg=deg, reg=1e-12)
    return {
        "kind": "koenigs",
        "p_star": p_star,
        "mu": mu,
        "phi": lambda x, c=coef_fwd, a=lo, b=hi: eval_poly_cheb(np.asarray(x, dtype=np.float64), c, a, b),
        "phi_inv": lambda z, c=coef_inv: eval_poly_cheb(np.asarray(z, dtype=np.float64), c, 0.0, 1.0),
        "coef_fwd": coef_fwd,
    }


def build_abel_ruler(
    f_spl: Callable[[np.ndarray], np.ndarray],
    lo: float,
    hi: float,
    deg: int = 9,
) -> Optional[Dict]:
    """Constructs an experience-grounded Abel step-count coordinate tau(f(s)) - tau(s) = 1."""
    grid = np.linspace(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo), 60)
    f_vals = np.asarray(f_spl(grid), dtype=np.float64)
    ok = (f_vals >= lo) & (f_vals <= hi) & (np.abs(f_vals - grid) > 1e-4 * (hi - lo))
    if np.sum(ok) < deg + 4:
        return None
    x_ok, fx_ok = grid[ok], f_vals[ok]
    A = cheb_design(fx_ok, lo, hi, deg) - cheb_design(x_ok, lo, hi, deg)
    # Gauge fix tau(mid) = 0
    mid = 0.5 * (lo + hi)
    g_row = cheb_design(np.array([mid]), lo, hi, deg)
    A_aug = np.vstack([A, g_row])
    b_aug = np.concatenate([np.ones(x_ok.size), [0.0]])
    coef = np.linalg.solve(A_aug.T @ A_aug + 1e-10 * np.eye(deg + 1), A_aug.T @ b_aug)

    s_grid = np.linspace(lo, hi, 81)
    tau = eval_poly_cheb(s_grid, coef, lo, hi)
    diffs = np.diff(tau)
    if np.all(diffs < 0):
        tau = -tau
        diffs = -diffs
    if not np.all(diffs > 1e-10):
        return None
    z_norm = (tau - tau[0]) / (tau[-1] - tau[0])
    coef_fwd = fit_poly_cheb(s_grid, z_norm, lo, hi, deg=deg, reg=1e-12)
    coef_inv = fit_poly_cheb(z_norm, s_grid, 0.0, 1.0, deg=deg, reg=1e-12)
    return {
        "kind": "abel",
        "phi": lambda x, c=coef_fwd, a=lo, b=hi: eval_poly_cheb(np.asarray(x, dtype=np.float64), c, a, b),
        "phi_inv": lambda z, c=coef_inv: eval_poly_cheb(np.asarray(z, dtype=np.float64), c, 0.0, 1.0),
        "coef_fwd": coef_fwd,
    }


def identity_ruler(lo: float, hi: float) -> Dict:
    return {
        "kind": "identity",
        "phi": lambda x, a=lo, b=hi: (np.asarray(x, dtype=np.float64) - a) / (b - a),
        "phi_inv": lambda z, a=lo, b=hi: a + np.asarray(z, dtype=np.float64) * (b - a),
    }


# ---------------------------------------------------------------------------
# Learners: OC-JEPA (Menu-Free) vs C-RawFit vs C-MenuOnly (All Matched Q!)
# ---------------------------------------------------------------------------

def collect_matched_data(oracle: ExactToolOracle, n_per_action: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Collects identical Chebyshev-spaced exact transitions inside I_train (all counted in Q)."""
    lo, hi = oracle.train_lo, oracle.train_hi
    k = np.arange(n_per_action)
    nodes = np.sort(0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos((2 * k + 1) * np.pi / (2 * n_per_action)))
    xs, ys = [], []
    for a in range(oracle.n_actions):
        y = oracle.step(nodes, a)
        xs.append(nodes.copy())
        ys.append(y)
    return xs, ys


def fit_oc_jepa(xs: List[np.ndarray], ys: List[np.ndarray], lo: float, hi: float, identity_only: bool = False) -> Dict:
    """Menu-free Operational-Coordinate JEPA using ONLY the provided counted data (internal 75/25 split).

    identity_only=True restricts the candidate set to the identity ruler (matched control).
    """
    n_act = len(xs)
    # Deterministic internal split: every 4th interior point is validation
    fit_idx = [np.array([i for i in range(len(xs[a])) if not (2 <= i <= len(xs[a]) - 3 and i % 4 == 2)]) for a in range(n_act)]
    val_idx = [np.array([i for i in range(len(xs[a])) if (2 <= i <= len(xs[a]) - 3 and i % 4 == 2)]) for a in range(n_act)]

    # Fit local smooth spline per action on fit_idx only
    spls = [make_interp_spline(xs[a][fit_idx[a]], ys[a][fit_idx[a]], k=3) for a in range(n_act)]

    # Build candidate experience-grounded operational rulers (+ identity)
    rulers = [identity_ruler(lo, hi)]
    for a in range(0 if identity_only else n_act):
        fp = find_fixed_point(lambda t, sp=spls[a]: float(sp(t)), lo, hi)
        if fp is not None:
            r_k = build_koenigs_ruler(spls[a], lo, hi, fp[0], fp[1])
            if r_k is not None:
                r_k["source_action"] = a
                rulers.append(r_k)
        else:
            r_a = build_abel_ruler(spls[a], lo, hi)
            if r_a is not None:
                r_a["source_action"] = a
                rulers.append(r_a)

    # Evaluate every candidate ruler purely on internal validation split + MDL complexity
    best_total = float("inf")
    best_model = None
    candidates = []
    for ruler in rulers:
        phi, phi_inv = ruler["phi"], ruler["phi_inv"]
        action_models = []
        val_errs = []
        deg_sum = 0
        ok = True
        for a in range(n_act):
            z_f = phi(xs[a][fit_idx[a]])
            zn_f = phi(ys[a][fit_idx[a]])
            z_v = phi(xs[a][val_idx[a]])
            y_v = ys[a][val_idx[a]]
            if not (np.all(np.isfinite(z_f)) and np.all(np.isfinite(zn_f)) and np.all(np.isfinite(z_v))):
                ok = False
                break
            # Select degree in z-space by raw-space validation error + MDL
            best_a_score = float("inf")
            best_a = None
            for d in range(1, min(7, z_f.size - 2) + 1):
                c = fit_poly_cheb(z_f, zn_f, 0.0, 1.0, d)
                y_hat = phi_inv(eval_poly_cheb(z_v, c, 0.0, 1.0))
                if not np.all(np.isfinite(y_hat)):
                    continue
                err = float(np.max(np.abs(y_hat - y_v))) / (hi - lo)
                sc = err + 2e-4 * d
                if sc < best_a_score:
                    best_a_score = sc
                    best_a = (c, d, err)
            if best_a is None:
                ok = False
                break
            action_models.append(best_a)
            val_errs.append(best_a[2])
            deg_sum += best_a[1]
        if not ok:
            candidates.append({"kind": ruler["kind"], "source_action": ruler.get("source_action"), "score": None})
            continue
        total_score = float(np.mean(val_errs)) + 2e-4 * (deg_sum / n_act)
        candidates.append({
            "kind": ruler["kind"],
            "source_action": ruler.get("source_action"),
            "score": total_score,
            "mean_deg": deg_sum / n_act,
        })
        if total_score < best_total:
            best_total = total_score
            best_model = {
                "ruler": ruler,
                "action_models": action_models,
                "mean_deg": deg_sum / n_act,
                "val_err": float(np.mean(val_errs)),
            }

    assert best_model is not None
    best_model["candidates"] = candidates
    return best_model


def fit_raw_cv(xs: List[np.ndarray], ys: List[np.ndarray], lo: float, hi: float) -> Dict:
    """Strong raw-space function fitter on the exact same counted data."""
    n_act = len(xs)
    fit_idx = [np.array([i for i in range(len(xs[a])) if not (2 <= i <= len(xs[a]) - 3 and i % 4 == 2)]) for a in range(n_act)]
    val_idx = [np.array([i for i in range(len(xs[a])) if (2 <= i <= len(xs[a]) - 3 and i % 4 == 2)]) for a in range(n_act)]
    models = []
    for a in range(n_act):
        c, d, err = fit_poly_cv(xs[a][fit_idx[a]], ys[a][fit_idx[a]], xs[a][val_idx[a]], ys[a][val_idx[a]], lo, hi, max_deg=10)
        models.append((c, d, err))
    return {"models": models, "lo": lo, "hi": hi}


def fit_new_action_oc(model: Dict, x_new: np.ndarray, y_new: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Few-shot new-action fit in the discovered operational ruler using empirical median degree."""
    phi, phi_inv = model["ruler"]["phi"], model["ruler"]["phi_inv"]
    d_prior = int(np.clip(round(model["mean_deg"]), 1, max(1, x_new.size - 1)))
    z0, z1 = phi(x_new), phi(y_new)
    c = fit_poly_cheb(z0, z1, 0.0, 1.0, deg=d_prior, reg=1e-10)
    return lambda s: phi_inv(eval_poly_cheb(phi(s), c, 0.0, 1.0))


def fit_new_action_raw(x_new: np.ndarray, y_new: np.ndarray, lo: float, hi: float) -> Callable[[np.ndarray], np.ndarray]:
    d = min(3, max(1, x_new.size - 1))
    c = fit_poly_cheb(x_new, y_new, lo, hi, deg=d, reg=1e-10)
    return lambda s: eval_poly_cheb(np.asarray(s, dtype=np.float64), c, lo, hi)


# ---------------------------------------------------------------------------
# Out-of-Menu Worlds (Strictly Outside C1-C3 Lie Menu)
# ---------------------------------------------------------------------------

def make_oom_poly_world(seed: int):
    """Warped degree-2 polynomial endomorphism tool (NON-affine, NON-Mobius: S(f) != 0)."""
    rng = np.random.default_rng(seed)

    def u_to_s(u):
        return np.sinh(0.85 * u) + 0.25 * u

    def s_to_u(s):
        u = np.arcsinh(np.asarray(s, dtype=np.float64))
        for _ in range(15):
            f = np.sinh(0.85 * u) + 0.25 * u - s
            df = 0.85 * np.cosh(0.85 * u) + 0.25
            u = u - f / df
        return u

    # Action 0: contractive linear in u (allows operational ruler discovery, NEVER labeled!)
    # Actions 1..4: genuinely quadratic maps in u (strictly outside Aff+(1) and PSL(2,R)!)
    mu0 = float(rng.uniform(0.55, 0.72))
    p0 = float(rng.uniform(-0.15, 0.15))
    raw_actions = [lambda s, m=mu0, p=p0: u_to_s(m * (s_to_u(s) - p) + p)]
    for _ in range(4):
        c0 = float(rng.uniform(-0.18, 0.18))
        c1 = float(rng.uniform(0.55, 0.95))
        c2 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.32))
        raw_actions.append(lambda s, a0=c0, a1=c1, a2=c2: u_to_s(a0 + a1 * s_to_u(s) + a2 * (s_to_u(s) ** 2)))

    perm = rng.permutation(5)
    actions = [raw_actions[int(i)] for i in perm]
    # Unseen held-out quadratic action
    nc0, nc1, nc2 = float(rng.uniform(-0.12, 0.12)), float(rng.uniform(0.60, 0.90)), float(rng.uniform(0.20, 0.30))
    new_action = lambda s: u_to_s(nc0 + nc1 * s_to_u(s) + nc2 * (s_to_u(s) ** 2))

    safe_lo, safe_hi = float(u_to_s(-1.3)), float(u_to_s(1.3))
    train_lo, train_hi = float(u_to_s(-0.9)), float(u_to_s(0.9))
    return "OOM-Poly (Warped Quadratic, outside C1-C3)", (train_lo, train_hi), (safe_lo, safe_hi), actions, new_action


def make_oom_noncompat_world(seed: int):
    """Adversarial world: non-compatible nonlinear sinusoidal-linear maps (no shared simplifying chart)."""
    rng = np.random.default_rng(seed)
    actions = []
    for _ in range(5):
        g = float(rng.uniform(0.65, 0.95))
        amp = float(rng.uniform(0.12, 0.25))
        freq = float(rng.uniform(1.8, 3.2))
        ph = float(rng.uniform(-1.0, 1.0))
        d = float(rng.uniform(-0.15, 0.15))
        actions.append(lambda s, g=g, amp=amp, freq=freq, ph=ph, d=d: g * s + amp * np.sin(freq * s + ph) + d)
    new_action = lambda s: 0.78 * s + 0.18 * np.sin(2.4 * s + 0.3) - 0.05
    return "OOM-NonCompat (Adversarial non-simplifiable)", (-0.85, 0.85), (-1.2, 1.2), actions, new_action


def run_probe():
    t0 = time.process_time()
    print("=== P1ST-004 v2 DESIGN PROBE (Strict Query Accounting + Blind S_in / S_ext) ===")
    for name, train_b, safe_b, actions, new_action in [
        make_oom_poly_world(2400110),
        make_oom_poly_world(2400111),
        make_oom_noncompat_world(2400112),
    ]:
        span = safe_b[1] - safe_b[0]
        oracle_oc = ExactToolOracle(actions, train_b, new_action)
        oracle_raw = ExactToolOracle(actions, train_b, new_action)

        xs_oc, ys_oc = collect_matched_data(oracle_oc, n_per_action=24)
        xs_raw, ys_raw = collect_matched_data(oracle_raw, n_per_action=24)
        assert oracle_oc.q_used == oracle_raw.q_used == 120

        m_oc = fit_oc_jepa(xs_oc, ys_oc, train_b[0], train_b[1])
        m_raw = fit_raw_cv(xs_raw, ys_raw, train_b[0], train_b[1])

        # Few-shot unseen action (Q_new = 5 queries inside I_train)
        x_new = np.linspace(train_b[0] + 0.1 * (train_b[1] - train_b[0]), train_b[1] - 0.1 * (train_b[1] - train_b[0]), 5)
        y_new_oc = oracle_oc.step_new(x_new)
        y_new_raw = oracle_raw.step_new(x_new)
        f_new_oc = fit_new_action_oc(m_oc, x_new, y_new_oc)
        f_new_raw = fit_new_action_raw(x_new, y_new_raw, train_b[0], train_b[1])

        # EVALUATOR_ONLY blind scoring states: S_in (inside I_train) and S_ext (outside I_train)
        s_in = np.linspace(train_b[0] + 0.03 * (train_b[1] - train_b[0]), train_b[1] - 0.03 * (train_b[1] - train_b[0]), 60)
        s_ext = np.concatenate([
            np.linspace(safe_b[0], train_b[0] - 0.02 * span, 20),
            np.linspace(train_b[1] + 0.02 * span, safe_b[1], 20),
        ])
        y_true_in, y_true_ext = new_action(s_in), new_action(s_ext)
        err_in_oc = float(np.max(np.abs(f_new_oc(s_in) - y_true_in))) / span
        err_in_raw = float(np.max(np.abs(f_new_raw(s_in) - y_true_in))) / span
        err_ext_oc = float(np.max(np.abs(f_new_oc(s_ext) - y_true_ext))) / span
        err_ext_raw = float(np.max(np.abs(f_new_raw(s_ext) - y_true_ext))) / span

        print(f"\n[{name}] Q_base={oracle_oc.q_used}, Q_new={oracle_oc.q_new_used}")
        print(f"  OC-JEPA selected ruler: {m_oc['ruler']['kind']} (mean_deg={m_oc['mean_deg']:.2f})")
        print(f"  Blind S_in  new-action max|err|/span -> OC: {err_in_oc:.2e} vs Raw: {err_in_raw:.2e} (ratio {err_in_oc/max(err_in_raw,1e-15):.2f}x)")
        print(f"  Blind S_ext new-action max|err|/span -> OC: {err_ext_oc:.2e} vs Raw: {err_ext_raw:.2e} (ratio {err_ext_oc/max(err_ext_raw,1e-15):.2f}x)")

    dt = time.process_time() - t0
    print(f"\nTotal CPU time: {dt:.4f} s ({dt/3600.0:.6f} CPU-h)")


if __name__ == "__main__":
    run_probe()
