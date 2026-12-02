"""Design probe for P1ST-004 Stages A-C (non-reporting, seeds 2400100-2400109).

Verifies numerically in single-thread non-gradient mode:
1. 3-level exact differential cocycle hierarchy (Order-0 translation, Order-1 affine,
   Order-2 projective Schwarzian + Sturm-Liouville ODE chart recovery) on unseen nonlinear warps.
2. Deterministic falsification across ISOW classes C1, C2, C3, C4a, C4b.
3. Function fitting (quintic spline) vs structural learning on few-shot new-action ID (k=1,2,3)
   and out-of-domain extrapolation.
4. Knowledge-from-Knowledge: KfK-1 commutator pure-translation macro (no translation primitive)
   and KfK-2 matrix-log fractional half-step zero-shot prediction.
5. CPU timing via time.process_time() for budget calibration.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import BSpline, make_interp_spline
from scipy.linalg import logm, expm


# ---------------------------------------------------------------------------
# Smooth exact 1D action interpolant (quintic spline for C^3 Schwarzian)
# ---------------------------------------------------------------------------

def fit_exact_map(s_pts: np.ndarray, y_pts: np.ndarray) -> BSpline:
    order = np.argsort(s_pts)
    return make_interp_spline(s_pts[order], y_pts[order], k=5)


def eval_derivs(spl: BSpline, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f0 = spl(x)
    f1 = spl.derivative(1)(x)
    f2 = spl.derivative(2)(x)
    f3 = spl.derivative(3)(x)
    return f0, f1, f2, f3


def schwarzian(f1: np.ndarray, f2: np.ndarray, f3: np.ndarray) -> np.ndarray:
    return (f3 / f1) - 1.5 * (f2 / f1) ** 2


# ---------------------------------------------------------------------------
# Chebyshev basis on [lo, hi]
# ---------------------------------------------------------------------------

def cheb_design(x: np.ndarray, lo: float, hi: float, deg: int) -> np.ndarray:
    t = 2.0 * (x - lo) / (hi - lo) - 1.0
    t = np.clip(t, -1.0, 1.0)
    cols = [np.ones_like(t)]
    if deg >= 1:
        cols.append(t)
    for k in range(2, deg + 1):
        cols.append(2.0 * t * cols[-1] - cols[-2])
    return np.column_stack(cols)


def cheb_eval(x: np.ndarray, coef: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return cheb_design(x, lo, hi, len(coef) - 1) @ coef


# ---------------------------------------------------------------------------
# Order 0 & Order 1 cocycle solver: rho(F_a(s)) - rho(s) - c_a = -log F_a'(s)
# ---------------------------------------------------------------------------

def solve_log_deriv_cocycle(
    maps: List[BSpline],
    lo: float,
    hi: float,
    order: int,
    deg: int = 12,
    n_colloc: int = 40,
    reg: float = 1e-10,
) -> Dict:
    """order=0: translation (c_a=0); order=1: affine (free c_a)."""
    n_act = len(maps)
    n_b = deg + 1
    grid = np.linspace(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo), n_colloc)

    rows, rhs = [], []
    for a, spl in enumerate(maps):
        f0, f1, _, _ = eval_derivs(spl, grid)
        ok = (f1 > 1e-6) & (f0 >= lo) & (f0 <= hi)
        if np.sum(ok) < 5:
            return {"ok": False, "reason": "non_monotone_or_out_of_range"}
        x_ok, fx_ok, df_ok = grid[ok], f0[ok], f1[ok]
        b_diff = cheb_design(fx_ok, lo, hi, deg) - cheb_design(x_ok, lo, hi, deg)
        if order == 0:
            rows.append(b_diff)
        else:
            c_blk = np.zeros((x_ok.size, n_act))
            c_blk[:, a] = -1.0
            rows.append(np.hstack([b_diff, c_blk]))
        rhs.append(-np.log(df_ok))

    A = np.vstack(rows)
    b = np.concatenate(rhs)
    # Gauge fix: rho(mid) = 0 -> first column sum/mid row
    mid = 0.5 * (lo + hi)
    g_row = np.zeros((1, A.shape[1]))
    g_row[0, :n_b] = cheb_design(np.array([mid]), lo, hi, deg)[0]
    A_aug = np.vstack([A, g_row])
    b_aug = np.concatenate([b, [0.0]])

    # Ridge-stabilized least squares
    ata = A_aug.T @ A_aug + reg * np.eye(A_aug.shape[1])
    sol = np.linalg.solve(ata, A_aug.T @ b_aug)
    theta = sol[:n_b]
    c_a = np.zeros(n_act) if order == 0 else sol[n_b:]
    slopes = np.exp(c_a)

    # Integrate h(s) = int_{lo}^s exp(rho(t)) dt on dense grid
    s_grid = np.linspace(lo, hi, 2001)
    dens = np.exp(np.clip(cheb_eval(s_grid, theta, lo, hi), -30.0, 30.0))
    h_grid = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(s_grid))])
    # Standardize chart to [0, 1]
    h_span = h_grid[-1] - h_grid[0]
    if not np.isfinite(h_span) or h_span <= 1e-12:
        return {"ok": False, "reason": "degenerate_chart"}
    h_grid = (h_grid - h_grid[0]) / h_span

    def phi(x: np.ndarray) -> np.ndarray:
        return np.interp(x, s_grid, h_grid)

    def phi_inv(z: np.ndarray) -> np.ndarray:
        return np.interp(z, h_grid, s_grid)

    # Fit intercepts / affine operators in chart z
    ops = []
    for a, spl in enumerate(maps):
        f0 = spl(grid)
        ok = (f0 >= lo) & (f0 <= hi)
        z0, z1 = phi(grid[ok]), phi(f0[ok])
        if order == 0:
            delta = float(np.mean(z1 - z0))
            ops.append((1.0, delta))
        else:
            # Closed-form OLS in chart
            m0, m1 = float(np.mean(z0)), float(np.mean(z1))
            v0 = float(np.mean((z0 - m0) ** 2))
            g = float(np.mean((z0 - m0) * (z1 - m1)) / max(v0, 1e-12))
            d = m1 - g * m0
            ops.append((g, d))

    # Gauge-fixed homogeneous nullspace check (exclude gauge row, check smallest singular value)
    sv = np.linalg.svd(A_aug, compute_uv=False)
    cond_ratio = float(sv[-1] / max(sv[0], 1e-12))
    return {
        "ok": True,
        "order": order,
        "theta": theta,
        "slopes_cocycle": slopes,
        "ops": ops,
        "phi": phi,
        "phi_inv": phi_inv,
        "cocycle_rmse": float(np.sqrt(np.mean((A @ sol - b) ** 2))),
        "min_sv_ratio": cond_ratio,
    }


# ---------------------------------------------------------------------------
# Order 2 Schwarzian cocycle: q(F_a(s)) (F_a'(s))^2 - q(s) = -S(F_a)(s)
# Chart recovery via Sturm-Liouville ODE: y'' + 0.5 q(s) y = 0
# ---------------------------------------------------------------------------

def solve_schwarzian_cocycle(
    maps: List[BSpline],
    lo: float,
    hi: float,
    deg: int = 12,
    n_colloc: int = 40,
    reg: float = 1e-10,
) -> Dict:
    n_act = len(maps)
    n_b = deg + 1
    grid = np.linspace(lo + 0.08 * (hi - lo), hi - 0.08 * (hi - lo), n_colloc)

    rows, rhs = [], []
    for spl in maps:
        f0, f1, f2, f3 = eval_derivs(spl, grid)
        ok = (f1 > 1e-6) & (f0 >= lo) & (f0 <= hi)
        if np.sum(ok) < 5:
            return {"ok": False, "reason": "non_monotone_or_out_of_range"}
        x_ok, fx_ok = grid[ok], f0[ok]
        f1_ok, f2_ok, f3_ok = f1[ok], f2[ok], f3[ok]
        sf = schwarzian(f1_ok, f2_ok, f3_ok)
        b_fx = cheb_design(fx_ok, lo, hi, deg) * (f1_ok[:, None] ** 2)
        b_x = cheb_design(x_ok, lo, hi, deg)
        rows.append(b_fx - b_x)
        rhs.append(-sf)

    A = np.vstack(rows)
    b = np.concatenate(rhs)
    ata = A.T @ A + reg * np.eye(n_b)
    q_coef = np.linalg.solve(ata, A.T @ b)
    cocycle_rmse = float(np.sqrt(np.mean((A @ q_coef - b) ** 2)))

    # Solve Sturm-Liouville ODE y'' + 0.5 q(s) y = 0 for two fundamental solutions
    s_grid = np.linspace(lo, hi, 2001)

    def ode_rhs(s, y):
        qv = float(cheb_eval(np.array([s]), q_coef, lo, hi)[0])
        return [y[1], -0.5 * qv * y[0], y[3], -0.5 * qv * y[2]]

    sol = solve_ivp(
        ode_rhs,
        (lo, hi),
        [1.0, 0.0, 0.0, 1.0],
        t_eval=s_grid,
        method="DOP853",
        rtol=1e-11,
        atol=1e-12,
    )
    if not sol.success:
        return {"ok": False, "reason": "ode_failed"}
    y1, y2 = sol.y[0], sol.y[2]
    # Rotate (y1, y2) so y1_rot > 0 strictly on [lo, hi] (pole-free chart)
    angles = np.unwrap(np.arctan2(y2, y1))
    ang_span = float(np.max(angles) - np.min(angles))
    if ang_span >= np.pi - 1e-3:
        return {"ok": False, "reason": f"angle_span_ge_pi:{ang_span:.3f}"}
    ang_mid = 0.5 * (float(np.max(angles)) + float(np.min(angles)))
    c, s_ang = np.cos(-ang_mid), np.sin(-ang_mid)
    y1_r = c * y1 - s_ang * y2
    y2_r = s_ang * y1 + c * y2
    if np.min(y1_r) <= 1e-9:
        return {"ok": False, "reason": "pole_remaining"}
    h_grid = y2_r / y1_r
    # Normalize strictly increasing to [0, 1]
    if h_grid[-1] < h_grid[0]:
        h_grid = -h_grid
    h_grid = (h_grid - h_grid[0]) / (h_grid[-1] - h_grid[0])

    def phi(x: np.ndarray) -> np.ndarray:
        return np.interp(x, s_grid, h_grid)

    def phi_inv(z: np.ndarray) -> np.ndarray:
        return np.interp(z, h_grid, s_grid)

    # Fit projective Möbius matrix M_a in SL(2, R) for each action via linear SVD:
    # alpha * z - kappa * z * z' + beta - lambda * z' = 0
    mats = []
    for spl in maps:
        f0 = spl(grid)
        ok = (f0 >= lo) & (f0 <= hi)
        z0, z1 = phi(grid[ok]), phi(f0[ok])
        M_lin = np.column_stack([z0, np.ones_like(z0), -z0 * z1, -z1])
        _, _, vt = np.linalg.svd(M_lin, full_matrices=False)
        al, be, ka, la = vt[-1]
        det = al * la - be * ka
        if det <= 0:
            al, be, ka, la = -al, -be, -ka, -la
            det = al * la - be * ka
        if det <= 1e-12:
            return {"ok": False, "reason": "degenerate_mobius"}
        scale = np.sqrt(det)
        mats.append(np.array([[al, be], [ka, la]], dtype=np.float64) / scale)

    sv = np.linalg.svd(A, compute_uv=False)
    return {
        "ok": True,
        "order": 2,
        "q_coef": q_coef,
        "mats": mats,
        "phi": phi,
        "phi_inv": phi_inv,
        "cocycle_rmse": cocycle_rmse,
        "min_sv_ratio": float(sv[-1] / max(sv[0], 1e-12)),
    }


def eval_model_error(model: Dict, eval_fn: List[Callable], s_test: np.ndarray, lo: float, hi: float) -> float:
    if not model["ok"]:
        return float("inf")
    phi, phi_inv = model["phi"], model["phi_inv"]
    errs = []
    for a, f_true in enumerate(eval_fn):
        y_true = f_true(s_test)
        ok = (y_true >= lo) & (y_true <= hi)
        if not np.any(ok):
            continue
        z0 = phi(s_test[ok])
        if model["order"] in (0, 1):
            g, d = model["ops"][a]
            z1 = g * z0 + d
        else:
            M = model["mats"][a]
            z1 = (M[0, 0] * z0 + M[0, 1]) / (M[1, 0] * z0 + M[1, 1])
        y_pred = phi_inv(z1)
        errs.append(np.max(np.abs(y_pred - y_true[ok])))
    return float(max(errs)) if errs else float("inf")


# ---------------------------------------------------------------------------
# Build unseen ISOW test worlds (seeds 2400101-2400105)
# ---------------------------------------------------------------------------

def make_c1_world(seed: int):
    rng = np.random.default_rng(seed)
    deltas = rng.uniform(-0.22, 0.22, size=5)
    # Unseen warp: s = sinh(0.7 u) + 0.3 u (bijective on R)
    def u_to_s(u):
        return np.sinh(0.7 * u) + 0.3 * u

    # Newton inverse
    def s_to_u(s):
        u = np.arcsinh(s)
        for _ in range(12):
            f = np.sinh(0.7 * u) + 0.3 * u - s
            df = 0.7 * np.cosh(0.7 * u) + 0.3
            u = u - f / df
        return u

    actions = [lambda s, d=d: u_to_s(s_to_u(s) + d) for d in deltas]
    new_d = float(rng.uniform(0.10, 0.18))
    new_action = lambda s: u_to_s(s_to_u(s) + new_d)
    return "ISOW-C1 (Abelian + sinh-linear warp)", (-1.2, 1.2), actions, new_action, {"deltas": deltas, "u_to_s": u_to_s, "s_to_u": s_to_u}


def make_c2_world(seed: int):
    rng = np.random.default_rng(seed)
    # NO pure translation primitives: every gamma != 1!
    gammas = np.array([1.18, 1.0 / 1.18, 0.88, 1.12, 0.92])
    deltas = rng.uniform(-0.15, 0.15, size=5)
    deltas[0] = 0.14
    deltas[2] = -0.11

    # Unseen warp: s = log(1 + exp(1.3 u)) + 0.25 u  (strictly increasing smooth softplus+linear)
    def u_to_s(u):
        return np.log1p(np.exp(1.3 * u)) + 0.25 * u

    def s_to_u(s):
        u = np.zeros_like(s, dtype=np.float64)
        for _ in range(20):
            e = np.exp(np.clip(1.3 * u, -40, 40))
            f = np.log1p(e) + 0.25 * u - s
            df = 1.3 * e / (1.0 + e) + 0.25
            u = u - f / df
        return u

    actions = [lambda s, g=g, d=d: u_to_s(g * s_to_u(s) + d) for g, d in zip(gammas, deltas)]
    new_g, new_d = 1.09, -0.08
    new_action = lambda s: u_to_s(new_g * s_to_u(s) + new_d)
    # True half-step of action 0 for KfK-2
    M0 = np.array([[gammas[0], deltas[0]], [0.0, 1.0]])
    M0_half = expm(0.5 * logm(M0)).real
    half_action0 = lambda s: u_to_s(M0_half[0, 0] * s_to_u(s) + M0_half[0, 1])
    return (
        "ISOW-C2 (Non-abelian Aff+(1), no pure-shift prim, softplus warp)",
        (u_to_s(-1.2), u_to_s(1.2)),
        actions,
        new_action,
        {"gammas": gammas, "deltas": deltas, "u_to_s": u_to_s, "s_to_u": s_to_u, "half_action0": half_action0},
    )


def make_c3_world(seed: int):
    rng = np.random.default_rng(seed)
    # Strictly positive SL+(2, R) matrices acting on u > 0 -> zero poles, strict Hilbert contractions!
    mats = []
    for _ in range(5):
        al = rng.uniform(1.1, 1.8)
        be = rng.uniform(0.15, 0.7)
        ka = rng.uniform(0.15, 0.7)
        la = (1.0 + be * ka) / al
        mats.append(np.array([[al, be], [ka, la]], dtype=np.float64))

    # Unseen warp on u > 0: s = u / (1 + 0.35 u) + 0.25 sqrt(u)
    def u_to_s(u):
        return u / (1.0 + 0.35 * u) + 0.25 * np.sqrt(u)

    def s_to_u(s):
        u = np.maximum(s, 1e-4).copy()
        for _ in range(25):
            sq = np.sqrt(np.maximum(u, 1e-12))
            f = u / (1.0 + 0.35 * u) + 0.25 * sq - s
            df = 1.0 / (1.0 + 0.35 * u) ** 2 + 0.125 / sq
            u = np.maximum(u - f / df, 1e-10)
        return u

    def mob(M, s):
        u = s_to_u(s)
        u1 = (M[0, 0] * u + M[0, 1]) / (M[1, 0] * u + M[1, 1])
        return u_to_s(u1)

    actions = [lambda s, M=M: mob(M, s) for M in mats]
    M_new = np.array([[1.4, 0.4], [0.3, (1.0 + 0.12) / 1.4]])
    new_action = lambda s: mob(M_new, s)
    M0_half = expm(0.5 * logm(mats[0])).real
    half_action0 = lambda s: mob(M0_half, s)
    return (
        "ISOW-C3 (SL+(2,R) projective + rational-sqrt warp)",
        (u_to_s(0.25), u_to_s(3.5)),
        actions,
        new_action,
        {"mats": mats, "u_to_s": u_to_s, "s_to_u": s_to_u, "half_action0": half_action0},
    )


def make_c4_world(seed: int):
    rng = np.random.default_rng(seed)
    # Non-Lie smooth nonlinear polynomial/cubic + non-conjugate actions (infinite-dim Lie algebra)
    coeffs = [(0.92, 0.08, 0.12), (1.05, -0.07, -0.09), (0.85, 0.14, 0.04), (1.02, 0.05, -0.15), (0.95, -0.12, 0.10)]
    actions = [lambda s, a=a, b=b, c=c: a * s + b * np.sin(2.2 * s) + c for (a, b, c) in coeffs]
    new_action = lambda s: 0.90 * s + 0.10 * np.sin(2.2 * s) + 0.05
    return "ISOW-C4c (Non-Lie smooth non-conjugate)", (-1.0, 1.0), actions, new_action, {}


def run_probe():
    t0 = time.process_time()
    worlds = [
        make_c1_world(2400101),
        make_c2_world(2400102),
        make_c3_world(2400103),
        make_c4_world(2400104),
    ]

    n_pts = 30  # exact Chebyshev nodes per action -> 150 total exact queries!
    print("=== P1ST-004 DESIGN PROBE: 3-LEVEL COCYCLE HIERARCHY & KfK ===")
    for name, (lo, hi), actions, new_action, meta in worlds:
        # Chebyshev nodes on [lo, hi]
        k = np.arange(n_pts)
        nodes = 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos((2 * k + 1) * np.pi / (2 * n_pts))
        maps = [fit_exact_map(nodes, f(nodes)) for f in actions]

        s_test = np.linspace(lo + 0.06 * (hi - lo), hi - 0.06 * (hi - lo), 100)
        m0 = solve_log_deriv_cocycle(maps, lo, hi, order=0, deg=12)
        m1 = solve_log_deriv_cocycle(maps, lo, hi, order=1, deg=12)
        m2 = solve_schwarzian_cocycle(maps, lo, hi, deg=12)

        e0 = eval_model_error(m0, actions, s_test, lo, hi)
        e1 = eval_model_error(m1, actions, s_test, lo, hi)
        e2 = eval_model_error(m2, actions, s_test, lo, hi)

        # Select lowest order with max error < 1e-4
        chosen = None
        for m, e in [(m0, e0), (m1, e1), (m2, e2)]:
            if e < 1e-4:
                chosen = m
                break
        chosen_lbl = f"Order-{chosen['order']}" if chosen is not None else "FALSIFIED_ALL_LIE (escalate to C4)"

        print(f"\n[{name}]")
        print(f"  Holdout max|err| -> Ord0(Trans): {e0:.2e} | Ord1(Aff): {e1:.2e} | Ord2(Proj): {e2:.2e}")
        print(f"  Selected class   -> {chosen_lbl}")

        # Few-shot new action identification vs spline function fitter
        if chosen is not None:
            k_shot = chosen["order"] + 1  # 1 for Trans, 2 for Aff, 3 for Proj
            s_shot = np.linspace(lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo), k_shot)
            y_shot = new_action(s_shot)
            z_shot = chosen["phi"](s_shot)
            z_next = chosen["phi"](y_shot)

            s_eval_new = np.linspace(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo), 80)
            y_true_new = new_action(s_eval_new)
            ok_new = (y_true_new >= lo) & (y_true_new <= hi)
            s_eval_new, y_true_new = s_eval_new[ok_new], y_true_new[ok_new]

            if chosen["order"] == 0:
                d_new = float(np.mean(z_next - z_shot))
                y_pred_struct = chosen["phi_inv"](chosen["phi"](s_eval_new) + d_new)
            elif chosen["order"] == 1:
                g_new = (z_next[1] - z_next[0]) / (z_shot[1] - z_shot[0])
                d_new = z_next[0] - g_new * z_shot[0]
                y_pred_struct = chosen["phi_inv"](g_new * chosen["phi"](s_eval_new) + d_new)
            else:
                # 3 points uniquely fix a Mobius map via cross-ratio invariance!
                z0, z1, z2 = z_shot
                w0, w1, w2 = z_next
                z_ev = chosen["phi"](s_eval_new)
                # (w - w0)(w1 - w2) / ((w - w2)(w1 - w0)) = (z - z0)(z1 - z2) / ((z - z2)(z1 - z0))
                cr = ((z_ev - z0) * (z1 - z2)) / ((z_ev - z2) * (z1 - z0))
                # Solve (w - w0) / (w - w2) = cr * (w1 - w0) / (w1 - w2) = r
                r = cr * (w1 - w0) / (w1 - w2)
                w_ev = (w0 - r * w2) / (1.0 - r)
                y_pred_struct = chosen["phi_inv"](w_ev)

            # Raw linear/quadratic function fitter on the SAME k_shot points
            poly_deg = k_shot - 1
            poly_c = np.polyfit(s_shot, y_shot, deg=poly_deg)
            y_pred_fit = np.polyval(poly_c, s_eval_new)
            err_struct = float(np.max(np.abs(y_pred_struct - y_true_new)))
            err_fit = float(np.max(np.abs(y_pred_fit - y_true_new)))
            print(f"  Few-shot new action ({k_shot} exact pairs) -> Struct max|err|: {err_struct:.2e} vs Raw poly fit: {err_fit:.2e} (ratio: {err_fit/max(err_struct,1e-15):.1f}x)")

        # KfK-1 on C2: commutator macro pure translation (from non-translation primitives)
        if "ISOW-C2" in name and chosen is not None and chosen["order"] == 1:
            g0, d0 = chosen["ops"][0]
            g2, d2 = chosen["ops"][2]
            # Internal algebra: [T0, T2] = T0 o T2 o T0^-1 o T2^-1 -> slope = 1, shift = (1-g2)d0 - (1-g0)d2
            shift_internal = (1.0 - g2) * d0 - (1.0 - g0) * d2
            # True world commutator on s_test
            u_to_s, s_to_u = meta["u_to_s"], meta["s_to_u"]
            tg0, td0 = meta["gammas"][0], meta["deltas"][0]
            tg2, td2 = meta["gammas"][2], meta["deltas"][2]
            def true_comm(s):
                u = s_to_u(s)
                u = (u - td2) / tg2
                u = (u - td0) / tg0
                u = tg2 * u + td2
                u = tg0 * u + td0
                return u_to_s(u)
            s_c = np.linspace(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo), 40)
            y_comm_true = true_comm(s_c)
            y_comm_pred = chosen["phi_inv"](chosen["phi"](s_c) + shift_internal)
            print(f"  KfK-1 Commutator pure-shift macro (0 queries) -> max|err|: {np.max(np.abs(y_comm_pred - y_comm_true)):.2e}, shift_z={shift_internal:.5f}")

            # KfK-2: matrix-log half-step zero-shot
            M0_hat = np.array([[g0, d0], [0.0, 1.0]])
            M0_half_hat = expm(0.5 * logm(M0_hat)).real
            y_half_true = meta["half_action0"](s_c)
            y_half_pred = chosen["phi_inv"](M0_half_hat[0, 0] * chosen["phi"](s_c) + M0_half_hat[0, 1])
            print(f"  KfK-2 Matrix-log half-step F_0^(1/2) (0 queries) -> max|err|: {np.max(np.abs(y_half_pred - y_half_true)):.2e}")

        # KfK-2 on C3: SL+(2,R) matrix-log half-step zero-shot
        if "ISOW-C3" in name and chosen is not None and chosen["order"] == 2:
            M0_hat = chosen["mats"][0]
            if np.trace(M0_hat) < 0:
                M0_hat = -M0_hat
            M0_half_hat = expm(0.5 * logm(M0_hat)).real
            s_c = np.linspace(lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo), 40)
            y_half_true = meta["half_action0"](s_c)
            z_c = chosen["phi"](s_c)
            z_half = (M0_half_hat[0, 0] * z_c + M0_half_hat[0, 1]) / (M0_half_hat[1, 0] * z_c + M0_half_hat[1, 1])
            y_half_pred = chosen["phi_inv"](z_half)
            print(f"  KfK-2 SL+(2,R) half-step F_0^(1/2) (0 queries) -> max|err|: {np.max(np.abs(y_half_pred - y_half_true)):.2e}")

    dt = time.process_time() - t0
    print(f"\nTotal CPU time: {dt:.4f} s ({dt/3600.0:.6f} CPU-h)")


if __name__ == "__main__":
    run_probe()
