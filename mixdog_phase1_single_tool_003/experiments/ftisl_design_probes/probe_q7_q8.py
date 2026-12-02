"""Bounded non-gradient numerical sanity probe for Q7/Q8 advisor design (dev seeds 2303100-2303105)."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import BSpline, make_lsq_spline

REPO = r"C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo"
sys.path.insert(0, REPO)

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner, GeneralRKHSFeatureMap, parallel_sum_psd, _split_psd_subspaces, _schur_solve, _reconstruct_w
from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool.eval.scalar_worlds import (
    create_world_spec, render_observation, _u_to_raw_s, _echo_from_action, _step_nuisance,
)
from mixdog_phase1_single_tool_002.core.lc_jepa import CocycleChart, _quantile_knots, latent_trajectories
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import sample_with_state_step, step_sow5
from mixdog_phase1_single_tool_003.core.lc2 import LC2


def make_random_affine_generators(rng, n_actions=6):
    # Random non-commuting Aff+(1) generators kept well-conditioned on [-1.5, 1.5]
    gens = [(1.0, 0.0)]  # optional anchor? No, make all 6 random!
    gens = []
    for i in range(n_actions):
        if i % 2 == 0:
            g = float(np.exp(rng.uniform(-0.22, 0.22)))
        else:
            g = float(np.exp(rng.uniform(-0.25, 0.25)))
        d = float(rng.uniform(-0.38, 0.38))
        gens.append((g, d))
    return gens


def build_custom_world(seed, sensor_type, generators, sigma=0.01, n_ep=180, horizon=5, state_step=None):
    spec = create_world_spec(sensor_type, seed, sigma)
    spec.generators = generators
    rng = np.random.default_rng(seed + 10000)
    if state_step is None:
        def step_fn(sp, u, act):
            out = np.empty_like(u)
            for a in range(sp.n_actions):
                m = act == a
                if np.any(m):
                    g, d = sp.generators[a]
                    out[m] = g * u[m] + d
            return out
    else:
        step_fn = state_step
    ds = sample_with_state_step(spec, n_ep, horizon, rng, state_step=step_fn)
    return spec, ds


def dpr_fit(obs, actions, slopes, offsets, n_actions, *, ridge=1e-2, annihilate_echo=True, use_poly2=False):
    """Echo-Annihilating Dynamical-Projection Regression for sensory-map recalibration."""
    n, width, d = obs.shape
    # Standardize obs features
    x_flat = obs.reshape(-1, d)
    mu = x_flat.mean(axis=0)
    sd = np.maximum(x_flat.std(axis=0), 1e-8)
    xn = (obs - mu) / sd
    if use_poly2:
        # Linear + quadratic features (d + d*(d+1)//2 = 65 features)
        ii, jj = np.triu_indices(d)
        quad = xn[..., ii] * xn[..., jj]
        psi = np.concatenate([xn, quad], axis=-1)
    else:
        psi = xn
    p = psi.shape[-1]

    # Build Gamma and Delta for each episode
    # z_{e,t} = Gamma_{e,t} * z_{e,0} + Delta_{e,t}
    gam = np.ones((n, width))
    delt = np.zeros((n, width))
    for t in range(width - 1):
        a = actions[:, t]
        gam[:, t + 1] = gam[:, t] * slopes[a]
        delt[:, t + 1] = slopes[a] * delt[:, t] + offsets[a]

    # Project out Gamma_e per episode: P_perp(v) = v - (v.g / g.g) * g
    g_norm2 = np.sum(gam * gam, axis=1, keepdims=True)

    def proj_gam(arr):
        # arr: (n, width, ...)
        dot = np.sum(arr * gam[..., None], axis=1, keepdims=True)
        return arr - (dot / g_norm2[..., None]) * gam[..., None]

    # Target y = P_perp(Delta)
    y = proj_gam(delt[..., None])[..., 0].ravel()
    X_psi = proj_gam(psi).reshape(-1, p)
    X_one = proj_gam(np.ones((n, width, 1))).reshape(-1, 1)

    if annihilate_echo:
        # Lag-1 action one-hot indicator E_{e,t} for t>=1
        E = np.zeros((n, width, n_actions))
        for t in range(1, width):
            E[np.arange(n), t, actions[:, t - 1]] = 1.0
        X_echo = proj_gam(E).reshape(-1, n_actions)
        # Unpenalized nuisance block U = [X_one, X_echo]
        U = np.hstack([X_one, X_echo])
    else:
        U = X_one

    # FWL projection: project out col(U) via SVD
    u_svd, s_svd, _ = np.linalg.svd(U, full_matrices=False)
    keep = s_svd > 1e-10 * (s_svd[0] if len(s_svd) else 1.0)
    Q_u = u_svd[:, keep]
    Xp = X_psi - Q_u @ (Q_u.T @ X_psi)
    yp = y - Q_u @ (Q_u.T @ y)

    # Ridge solve for w
    A = Xp.T @ Xp + ridge * len(yp) * np.eye(p)
    w = np.linalg.solve(A, Xp.T @ yp)
    # Recover intercept b (and beta) from unprojected residual
    res = y - X_psi @ w
    coef_u = np.linalg.lstsq(U, res, rcond=None)[0]
    b = float(coef_u[0])

    def predict_m(obs_in):
        xn_in = (obs_in - mu) / sd
        if use_poly2:
            ii, jj = np.triu_indices(d)
            psi_in = np.concatenate([xn_in, xn_in[..., ii] * xn_in[..., jj]], axis=-1)
        else:
            psi_in = xn_in
        return psi_in @ w + b

    return predict_m, w, b


def dpr_eval_r2_dyn(pred_fn, obs, actions, slopes, offsets, n_actions):
    """Observable-only echo-purged dynamical R^2 on held-out episodes."""
    n, width, _ = obs.shape
    m = pred_fn(obs)
    gam = np.ones((n, width))
    delt = np.zeros((n, width))
    for t in range(width - 1):
        a = actions[:, t]
        gam[:, t + 1] = gam[:, t] * slopes[a]
        delt[:, t + 1] = slopes[a] * delt[:, t] + offsets[a]
    g_norm2 = np.sum(gam * gam, axis=1, keepdims=True)
    def proj(v):
        return v - (np.sum(v * gam, axis=1, keepdims=True) / g_norm2) * gam
    y = proj(delt).ravel()
    yhat = proj(m).ravel()
    # Project out lag-1 action indicators + constant so pure echo gets R^2 = 0
    E = np.zeros((n, width, n_actions))
    for t in range(1, width):
        E[np.arange(n), t, actions[:, t - 1]] = 1.0
    U_list = [proj(np.ones((n, width))).ravel()[:, None]]
    for a in range(n_actions):
        U_list.append(proj(E[:, :, a]).ravel()[:, None])
    U = np.hstack(U_list)
    u_svd, s_svd, _ = np.linalg.svd(U, full_matrices=False)
    Q_u = u_svd[:, s_svd > 1e-10 * s_svd[0]]
    yp = y - Q_u @ (Q_u.T @ y)
    ep = (y - yhat) - Q_u @ (Q_u.T @ (y - yhat))
    return float(1.0 - np.sum(ep**2) / max(np.sum(yp**2), 1e-12))


def scalar_j_cert(m_ep, actions, slopes, offsets, n_actions, chart=None):
    """Observable-only 1D Controllable-Trajectory Score J_cert on held-out episodes."""
    # Rollout prediction in m-space with inferred z0
    n, width = m_ep.shape
    z_ep = chart.h(m_ep) if chart is not None else m_ep
    gains = np.column_stack((np.ones(n), np.cumprod(slopes[actions], axis=1)))
    offs = latent_trajectories(np.zeros(n), actions, slopes, offsets)
    z0 = np.sum(gains * (z_ep - offs), axis=1) / np.sum(gains * gains, axis=1)
    z_hat = latent_trajectories(z0, actions, slopes, offsets)
    m_hat = chart.h_inv(z_hat) if chart is not None else z_hat
    e_model = float(np.mean((m_hat - m_ep) ** 2))
    # 1-step E_null (predict m_{t+1} from m_t via degree-2 poly, ignoring actions)
    x0 = m_ep[:, :-1].ravel()
    x1 = m_ep[:, 1:].ravel()
    X_null = np.column_stack([np.ones_like(x0), x0, x0**2])
    c_null = np.linalg.lstsq(X_null, x1, rcond=None)[0]
    e_null = float(np.mean((x1 - X_null @ c_null) ** 2))
    # 1-step E_no_state (predict m_{t+1} from action alone)
    a_flat = actions.ravel()
    pred_ns = np.zeros_like(x1)
    for a in range(n_actions):
        mask = a_flat == a
        if np.any(mask):
            pred_ns[mask] = np.mean(x1[mask])
    e_no_state = float(np.mean((x1 - pred_ns) ** 2))
    return e_model / max(min(e_null, e_no_state), 1e-12), e_model / max(float(np.var(m_ep)), 1e-12)


def test_q7_dpr():
    print("=== CHECK 1: Q7 Echo-Annihilating DPR for Sensory-Map Change ===")
    t0 = time.process_time()
    rng = np.random.default_rng(2303100)
    gens = make_random_affine_generators(rng, 6)
    gens_wrong = make_random_affine_generators(np.random.default_rng(2303199), 6)

    # Parent: SOW-1, train LC2 to get genuine learned operators!
    _, ds_parent = build_custom_world(2303101, "SOW-1", gens, sigma=0.01, n_ep=180, horizon=5)
    lc2_parent = LC2()
    diag_p = lc2_parent.fit(ds_parent.batch)
    p_slopes = np.array([op.a for op in lc2_parent.operators_])
    p_offsets = np.array([op.b for op in lc2_parent.operators_])
    print(f"Parent LC2 status={diag_p.status}, cpu={diag_p.fit_cpu_seconds:.2f}s")

    # Wrong-knowledge operators: from a DIFFERENT random world's LC2
    _, ds_wrong_parent = build_custom_world(2303102, "SOW-1", gens_wrong, sigma=0.01, n_ep=180, horizon=5)
    lc2_wrong = LC2()
    lc2_wrong.fit(ds_wrong_parent.batch)
    w_slopes = np.array([op.a for op in lc2_wrong.operators_])
    w_offsets = np.array([op.b for op in lc2_wrong.operators_])

    # New lifetime: SAME dynamics (gens), NEW nonlinear sensor (SOW-2 with new random R)
    _, ds_new_full = build_custom_world(2303103, "SOW-2", gens, sigma=0.01, n_ep=240, horizon=5)
    _, ds_new_eval = build_custom_world(2303104, "SOW-2", gens, sigma=0.01, n_ep=120, horizon=8)
    # Make sure ds_new_eval uses the SAME spec (same R) as ds_new_full!
    spec_new = create_world_spec("SOW-2", 2303103, 0.01)
    spec_new.generators = gens
    def step_fn(sp, u, act):
        out = np.empty_like(u)
        for a in range(sp.n_actions):
            m = act == a
            if np.any(m):
                g, d = sp.generators[a]
                out[m] = g * u[m] + d
        return out
    ds_new_full = sample_with_state_step(spec_new, 240, 5, np.random.default_rng(2303110), state_step=step_fn)
    ds_new_eval = sample_with_state_step(spec_new, 120, 8, np.random.default_rng(2303111), state_step=step_fn)

    for n_adapt in (15, 30, 60, 120):
        tr_obs = ds_new_full.batch.obs[:n_adapt]
        tr_act = ds_new_full.batch.actions[:n_adapt]
        # 70/30 split for DPR train / select
        nt = max(8, int(round(0.7 * n_adapt)))
        # Select ridge + feature type (linear vs poly2) on select split using echo-purged R2_dyn
        best_true = (-1e9, None)
        for use_p2 in (False, True):
            for reg in (1e-4, 1e-3, 1e-2, 1e-1):
                fn, _, _ = dpr_fit(tr_obs[:nt], tr_act[:nt], p_slopes, p_offsets, 6, ridge=reg, annihilate_echo=True, use_poly2=use_p2)
                r2 = dpr_eval_r2_dyn(fn, tr_obs[nt:], tr_act[nt:], p_slopes, p_offsets, 6)
                if r2 > best_true[0]:
                    best_true = (r2, fn)
        r2_sel_true, fn_true = best_true

        # Ablation: DPR WITHOUT echo annihilation (linear + poly2)
        best_noecho = (-1e9, None)
        for use_p2 in (False, True):
            for reg in (1e-4, 1e-3, 1e-2, 1e-1):
                fn, _, _ = dpr_fit(tr_obs[:nt], tr_act[:nt], p_slopes, p_offsets, 6, ridge=reg, annihilate_echo=False, use_poly2=use_p2)
                r2 = dpr_eval_r2_dyn(fn, tr_obs[nt:], tr_act[nt:], p_slopes, p_offsets, 6)
                if r2 > best_noecho[0]:
                    best_noecho = (r2, fn)
        _, fn_noecho = best_noecho

        # Wrong-knowledge DPR
        best_wrong = (-1e9, None)
        for use_p2 in (False, True):
            for reg in (1e-4, 1e-3, 1e-2, 1e-1):
                fn, _, _ = dpr_fit(tr_obs[:nt], tr_act[:nt], w_slopes, w_offsets, 6, ridge=reg, annihilate_echo=True, use_poly2=use_p2)
                r2 = dpr_eval_r2_dyn(fn, tr_obs[nt:], tr_act[nt:], w_slopes, w_offsets, 6)
                if r2 > best_wrong[0]:
                    best_wrong = (r2, fn)
        r2_sel_wrong, fn_wrong = best_wrong

        # Scratch LC2 at matched n_adapt
        lc2_sc = LC2()
        diag_sc = lc2_sc.fit(EpisodeBatch(tr_obs, tr_act, 6))

        # Evaluate correlation with true canonical u on held-out eval + k5 rollout NMSE
        u_ev = ds_new_eval.canonical_u
        m_true_ev = fn_true(ds_new_eval.batch.obs)
        m_noecho_ev = fn_noecho(ds_new_eval.batch.obs)
        m_wrong_ev = fn_wrong(ds_new_eval.batch.obs)
        corr_true = abs(np.corrcoef(m_true_ev.ravel(), u_ev.ravel())[0, 1])
        corr_noecho = abs(np.corrcoef(m_noecho_ev.ravel(), u_ev.ravel())[0, 1])
        corr_wrong = abs(np.corrcoef(m_wrong_ev.ravel(), u_ev.ravel())[0, 1])

        # k5 rollout using fn_true + p_slopes/p_offsets
        z_roll = latent_trajectories(m_true_ev[:, 0], ds_new_eval.batch.actions[:, :5], p_slopes, p_offsets)[:, -1]
        # Affine gauge fit on train
        m_tr = fn_true(tr_obs)
        u_tr = ds_new_full.canonical_u[:n_adapt]
        c1, c0 = np.polyfit(m_tr.ravel(), u_tr.ravel(), 1)
        k5_dpr = float(np.mean((c1 * z_roll + c0 - u_ev[:, 5])**2) / np.var(u_ev[:, 5]))

        j_true, _ = scalar_j_cert(fn_true(tr_obs[nt:]), tr_act[nt:], p_slopes, p_offsets, 6)
        j_wrong, _ = scalar_j_cert(fn_wrong(tr_obs[nt:]), tr_act[nt:], w_slopes, w_offsets, 6)

        if diag_sc.status not in ("UNAVAILABLE", "ABSTAIN"):
            z_sc_tr = lc2_sc.encode(tr_obs.reshape(-1, 10))
            sc1, sc0 = np.polyfit(z_sc_tr, u_tr.ravel(), 1)
            z_sc_k5 = lc2_sc.rollout_latent(ds_new_eval.batch.obs[:, 0], ds_new_eval.batch.actions[:, :5])
            k5_sc = float(np.mean((sc1 * z_sc_k5 + sc0 - u_ev[:, 5])**2) / np.var(u_ev[:, 5]))
            sc_str = f"k5={k5_sc:.4f} ({diag_sc.status[:10]})"
        else:
            sc_str = f"FAIL({diag_sc.status}:{diag_sc.reason[:18]})"

        print(f"N={n_adapt:3d} | DPR_true: corr={corr_true:.4f} k5={k5_dpr:.4f} R2dyn={r2_sel_true:.3f} J={j_true:.3f} "
              f"| no_echo: corr={corr_noecho:.4f} | DPR_wrong: corr={corr_wrong:.4f} R2dyn={r2_sel_wrong:.3f} J={j_wrong:.3f} "
              f"| Scratch_LC2: {sc_str}")
    print(f"Check 1 CPU: {time.process_time()-t0:.2f}s\n")


def test_q8_psl2_and_s1():
    print("=== CHECK 2: Q8 Unseen Structures (PSL(2,R) Mobius + S1 Periodic 2D Lift) ===")
    t0 = time.process_time()

    # 2A: Circular S1 tool embedded in 10D with nuisances + action echo!
    # theta_{t+1} = theta_t + omega_a (mod 2*pi), s = (cos(theta), sin(theta))
    rng = np.random.default_rng(2303105)
    raw_m = rng.standard_normal((10, 10))
    q_mat, r_mat = np.linalg.qr(raw_m)
    rot = q_mat * np.where(np.diag(r_mat) >= 0, 1.0, -1.0)[None, :]
    omegas = np.array([0.0, 0.45, -0.45, 0.9, -0.9, 1.35])
    n_ep, H = 180, 5
    theta = np.empty((n_ep, H + 1))
    actions = rng.integers(0, 6, size=(n_ep, H))
    theta[:, 0] = rng.uniform(-np.pi, np.pi, size=n_ep)
    for t in range(H):
        theta[:, t + 1] = theta[:, t] + omegas[actions[:, t]]
    nu = np.empty((n_ep, H + 1, 4))
    echo = np.empty((n_ep, H + 1, 2))
    phi0 = rng.uniform(0, 2 * np.pi, size=n_ep)
    rad0 = rng.uniform(0.6, 1.4, size=n_ep)
    nu[:, 0, 0] = rad0 * np.cos(phi0)
    nu[:, 0, 1] = rad0 * np.sin(phi0)
    nu[:, 0, 2] = rng.normal(0, 1, size=n_ep)
    nu[:, 0, 3] = rng.normal(0, 1, size=n_ep)
    echo[:, 0] = _echo_from_action(rng.integers(0, 6, size=n_ep))
    for t in range(H):
        nu[:, t + 1] = _step_nuisance(nu[:, t], 0.73, rng)
        echo[:, t + 1] = _echo_from_action(actions[:, t])
    c_th, s_th = np.cos(theta), np.sin(theta)
    raw = np.stack([
        c_th + 0.25 * nu[..., 2],
        s_th - 0.20 * nu[..., 0],
        0.5 * np.cos(2 * theta) + 0.25 * echo[..., 0],
        0.5 * np.sin(2 * theta) + 0.25 * nu[..., 3],
        nu[..., 0], nu[..., 1], nu[..., 2], nu[..., 3], echo[..., 0], echo[..., 1]
    ], axis=-1)
    obs = raw @ rot.T + rng.normal(0, 0.01, size=raw.shape)
    batch = EpisodeBatch(obs, actions, 6)

    # Check what B2's Schur eigenproblem gives for top-3 eigenvalues/eigenvectors on S1!
    b2 = COJEPALearner(enable_stage2=False, seed=2300501)
    md = b2.fit(batch)
    print(f"S1 B2 1D status={md.status} reason={md.reason}")
    # Directly inspect Schur spectrum using GeneralRKHSFeatureMap on train split (108 ep)
    tr_idx = np.arange(108)
    val_idx = np.arange(108, 144)
    x_tr = obs[tr_idx]
    a_tr = actions[tr_idx]
    fmap = GeneralRKHSFeatureMap()
    fmap.fit(x_tr.reshape(-1, 10), np.random.default_rng(2300501))
    psi_all = fmap.transform(x_tr.reshape(-1, 10)).reshape(len(tr_idx), H + 1, -1)
    psi_t = psi_all[:, :-1].reshape(-1, psi_all.shape[-1])
    psi_tp1 = psi_all[:, 1:].reshape(-1, psi_all.shape[-1])
    act_flat = a_tr.ravel()
    X_n = np.hstack([psi_t, np.ones((len(psi_t), 1))])
    B_n = np.linalg.lstsq(X_n, psi_tp1, rcond=None)[0]
    R_null = psi_tp1 - X_n @ B_n
    S_null = (R_null.T @ R_null) / len(psi_t)
    R_ns = np.empty_like(psi_tp1)
    for a in range(6):
        mask = act_flat == a
        R_ns[mask] = psi_tp1[mask] - psi_tp1[mask].mean(axis=0)
    S_ns = (R_ns.T @ R_ns) / len(psi_t)
    R_act = np.empty_like(psi_tp1)
    for a in range(6):
        mask = act_flat == a
        Xa = np.hstack([psi_t[mask], np.ones((mask.sum(), 1))])
        Ba = np.linalg.lstsq(Xa, psi_tp1[mask], rcond=None)[0]
        R_act[mask] = psi_tp1[mask] - Xa @ Ba
    S_act = (R_act.T @ R_act) / len(psi_t)

    S_cp = parallel_sum_psd(S_null, S_ns)
    pos_vals, u_plus, u_zero = _split_psd_subspaces(S_cp, rel_tol=1e-3)
    w_plus = u_plus / np.sqrt(pos_vals)[None, :]
    eigvals, eigvecs, k_mat = _schur_solve(S_act, w_plus, u_zero, reg=1e-3)
    print(f"S1 Schur top-5 eigenvalues: {np.round(eigvals[:5], 5)}")
    psi_val = fmap.transform(obs[val_idx].reshape(-1, 10))
    W2 = np.column_stack([_reconstruct_w(eigvecs[:, j], w_plus, u_zero, k_mat) for j in range(2)])
    Z2 = psi_val @ W2
    target = np.column_stack([c_th[val_idx].ravel(), s_th[val_idx].ravel()])
    for dim in (1, 2):
        Xd = np.hstack([Z2[:, :dim], np.ones((len(Z2), 1))])
        Bd = np.linalg.lstsq(Xd, target, rcond=None)[0]
        r2 = 1.0 - np.sum((target - Xd @ Bd) ** 2) / np.sum((target - target.mean(0)) ** 2)
        print(f"S1 held-out R^2 predicting (cos theta, sin theta) from top-{dim} Schur dirs: {r2:.5f}")

    # 2B: PSL(2,R) Mobius world vs Aff+(1) + fit PSL(2,R) trajectory model!
    spec_m = create_world_spec("SOW-1", 2303106, 0.01)
    mobius = [
        (1.0, 0.0, 0.0),
        (1.0, 0.35, 0.35),
        (1.0, -0.35, -0.35),
        (1.3, 0.0, 0.25),
        (0.8, 0.15, -0.25),
        (1.15, -0.25, 0.30),
    ]
    def step_mob(sp, u, act):
        out = np.empty_like(u)
        for a in range(6):
            m = act == a
            if np.any(m):
                al, be, ka = mobius[a]
                out[m] = (al * u[m] + be) / (ka * u[m] + 1.0)
        return out
    ds_mob = sample_with_state_step(spec_m, 180, 5, np.random.default_rng(2303107),
                                    state_step=step_mob, init_u_range=(-0.55, 0.55))
    ds_mob_ev = sample_with_state_step(spec_m, 120, 8, np.random.default_rng(2303108),
                                       state_step=step_mob, init_u_range=(-0.55, 0.55))
    lc2_mob = LC2()
    diag_mob = lc2_mob.fit(ds_mob.batch)
    # Compare LC2 k5 NMSE on Mobius world vs fitting PSL(2,R) in LC2's measurement space
    tr_i, sel_i, cert_i = lc2_mob.splits_
    u_tr = ds_mob.canonical_u[tr_i].ravel()
    z_tr = lc2_mob.encode(ds_mob.batch.obs[tr_i].reshape(-1, 10))
    c1, c0 = np.polyfit(z_tr, u_tr, 1)
    z_k5 = lc2_mob.rollout_latent(ds_mob_ev.batch.obs[:, 0], ds_mob_ev.batch.actions[:, :5])
    k5_lc2_mob = float(np.mean((c1 * z_k5 + c0 - ds_mob_ev.canonical_u[:, 5])**2) / np.var(ds_mob_ev.canonical_u[:, 5]))
    print(f"PSL(2,R) world: LC2 status={diag_mob.status}, pred={diag_mob.prediction_kind}, "
          f"delta={diag_mob.structure_delta['mean']:.5f} [{diag_mob.structure_delta['lo']:.5f}, {diag_mob.structure_delta['hi']:.5f}], "
          f"LC2 k5_nmse={k5_lc2_mob:.5f}")

    # 2C: Unseen piecewise-linear kink world (1 action broken with max(0, u))
    spec_k = create_world_spec("SOW-1", 2303109, 0.01)
    gens_k = make_random_affine_generators(np.random.default_rng(2303109), 6)
    spec_k.generators = gens_k
    def step_kink(sp, u, act):
        out = np.empty_like(u)
        for a in range(6):
            m = act == a
            if np.any(m):
                g, d = sp.generators[a]
                out[m] = g * u[m] + d
                if a == 5:
                    out[m] += 0.65 * np.maximum(0.0, u[m]) - 0.15
        return out
    ds_kink = sample_with_state_step(spec_k, 180, 5, np.random.default_rng(2303112), state_step=step_kink)
    lc2_kink = LC2()
    diag_kink = lc2_kink.fit(ds_kink.batch)
    print(f"Piecewise-kink world: LC2 status={diag_kink.status}, pred={diag_kink.prediction_kind}, "
          f"delta={diag_kink.structure_delta['mean']:.5f} [{diag_kink.structure_delta['lo']:.5f}, {diag_kink.structure_delta['hi']:.5f}]")
    print(f"Check 2 CPU: {time.process_time()-t0:.2f}s\n")


if __name__ == "__main__":
    test_q8_psl2_and_s1()
