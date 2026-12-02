"""Focused verification of E2 echo removal, W_obs C4 gate, pole-safe R2, and C5 EL/Hall UCB (seeds 2303132-2303145)."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
import numpy as np
from scipy.optimize import least_squares, brentq
from scipy.sparse import csr_matrix
from scipy.interpolate import BSpline
from scipy.stats import chi2, t as t_dist

REPO = r"C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo"
sys.path.insert(0, REPO)

from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool.eval.scalar_worlds import (
    create_world_spec, render_observation, _u_to_raw_s, _echo_from_action,
)
from mixdog_phase1_single_tool.core.co_jepa_acor import parallel_sum_psd
from mixdog_phase1_single_tool_002.core.lc_jepa import CocycleChart, _quantile_knots, _second_diff, latent_trajectories
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import sample_with_state_step
from mixdog_phase1_single_tool_003.core.lc2 import LC2
from verify_c1_c5_v2 import make_step_affine, sign_flip_pvalue, huber_step_loss


def dpr_e2_clean(obs, actions, slopes, offsets, n_actions, *, ridge=1e-2, alpha_e=50.0, refine_spline=False):
    """DPR-E2: FWL on t=1..T + direct echo-nullspace penalty on w (no beta[a_{t-1}] needed at encoding!)."""
    n, width, d = obs.shape
    x = obs[:, 1:, :]
    T = x.shape[1]
    mu = x.reshape(-1, d).mean(axis=0)
    sd = np.maximum(x.reshape(-1, d).std(axis=0), 1e-8)
    xn = (x - mu) / sd

    gam_full = np.ones((n, width))
    delt_full = np.zeros((n, width))
    for t in range(width - 1):
        a = actions[:, t]
        gam_full[:, t + 1] = gam_full[:, t] * slopes[a]
        delt_full[:, t + 1] = slopes[a] * delt_full[:, t] + offsets[a]

    gam, delt = gam_full[:, 1:], delt_full[:, 1:]
    g_norm2 = np.sum(gam * gam, axis=1, keepdims=True)
    def proj_gam(arr):
        return arr - (np.sum(arr * gam[..., None], axis=1, keepdims=True) / g_norm2[..., None]) * gam[..., None]

    y = proj_gam(delt[..., None])[..., 0].ravel()
    X = proj_gam(xn).reshape(-1, d)
    E = np.zeros((n, T, n_actions))
    for t in range(T):
        E[np.arange(n), t, actions[:, t]] = 1.0
    U = proj_gam(E).reshape(-1, n_actions)
    u_svd, s_svd, _ = np.linalg.svd(U, full_matrices=False)
    Q_u = u_svd[:, s_svd > 1e-10 * (s_svd[0] if len(s_svd) else 1.0)]
    yp = y - Q_u @ (Q_u.T @ y)
    Xp = X - Q_u @ (Q_u.T @ X)

    rho_target = float(np.sum(yp ** 2) / max(np.sum(y ** 2), 1e-15))
    target_var = float(np.mean(yp ** 2))
    rho_const = float(np.mean(proj_gam(np.ones((n, T, 1))) ** 2))
    if not (rho_target > 0.05 and target_var > 1e-4):
        return None, {"identifiable": False, "rho_target": rho_target, "rho_const": rho_const}

    # Forward regression of P_perp(X) on [P_perp(Delta), P_perp(E)] -> centered echo directions H_cent
    Z_des = np.column_stack([y, U])
    coef = np.linalg.lstsq(Z_des, X, rcond=None)[0]
    H_echo = coef[1:, :]
    H_cent = H_echo - H_echo.mean(axis=0, keepdims=True)

    A = Xp.T @ Xp + (alpha_e * len(yp)) * (H_cent.T @ H_cent) + (ridge * len(yp)) * np.eye(d)
    w = np.linalg.solve(A, Xp.T @ yp)
    beta = np.linalg.lstsq(U, y - X @ w, rcond=None)[0]
    b_mean = float(np.mean(beta))

    # Optional 1D monotone spline chart h_new (fixed operators!) if requested
    chart = None
    if refine_spline:
        m_lin = ((obs - mu) / sd) @ w + b_mean
        lo, hi = np.quantile(m_lin, [0.01, 0.99])
        knots = _quantile_knots(m_lin.ravel(), lo, hi, 4)
        ref = float(np.median(m_lin))
        n_b = len(knots) - 4
        basis = np.linalg.svd(np.eye(n_b) - 1 / n_b, full_matrices=False)[0][:, :-1]
        q = n_b - 1
        d2 = np.sqrt(1e-2 * m_lin.size) * (_second_diff(n_b) @ basis)
        # Sparse Jacobian for (theta, scale_a, shift_b, z0) with FIXED (slopes, offsets)
        # Note: h_new maps m_lin -> z (scale + shift included via log_s and shift)
        k_g = q + 2
        row, col = np.indices((m_lin.size, k_g))
        dat = np.arange(m_lin.size)
        rr, rc = np.indices((n_b - 2, q))
        rows = np.r_[row.ravel(), dat, rr.ravel() + m_lin.size]
        cols = np.r_[col.ravel(), k_g + dat // width, rc.ravel()]
        sp_mat = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m_lin.size + n_b - 2, k_g + n))

        def res_sp(p):
            ch = CocycleChart(knots, basis @ p[:q], ref, 1001)
            sc = np.exp(p[q])
            sh = p[q + 1]
            z = latent_trajectories(p[k_g:], actions, slopes, offsets)
            # z_chart = (z - sh) / sc -> m = ch.h_inv(z_chart)
            return np.r_[(ch.h_inv((z - sh) / sc) - m_lin).ravel(), d2 @ p[:q]]

        p0 = np.r_[np.zeros(q), 0.0, ref, m_lin[:, 0]]
        sol = least_squares(res_sp, p0, jac_sparsity=sp_mat, method="trf", x_scale="jac", max_nfev=40)
        ch_fit = CocycleChart(knots, basis @ sol.x[:q], ref, 1001)
        sc_fit, sh_fit = float(np.exp(sol.x[q])), float(sol.x[q + 1])
        chart = (ch_fit, sc_fit, sh_fit)

    def encode(obs_in):
        m = ((obs_in - mu) / sd) @ w + b_mean
        if chart is None:
            return m
        ch_fit, sc_fit, sh_fit = chart
        return sc_fit * ch_fit.h(m) + sh_fit

    return encode, {"identifiable": True, "rho_target": rho_target, "rho_const": rho_const}


def compute_w_obs(obs_tr, act_tr, n_actions, ridge=5e-2):
    """Fixed, model-independent controllable observation metric W_obs = (S_cp - S_act)_+ in R^d."""
    n, width, d = obs_tr.shape
    mu = obs_tr.reshape(-1, d).mean(axis=0)
    sd = np.maximum(obs_tr.reshape(-1, d).std(axis=0), 1e-8)
    xn = (obs_tr - mu) / sd
    x0 = xn[:, :-1, :].reshape(-1, d)
    x1 = xn[:, 1:, :].reshape(-1, d)
    a_flat = act_tr.ravel()
    m = len(x0)

    X_n = np.column_stack([x0, np.ones(m)])
    reg_n = np.eye(d + 1) * (ridge * m); reg_n[-1, -1] = 0.0
    B_n = np.linalg.solve(X_n.T @ X_n + reg_n, X_n.T @ x1)
    R_n = x1 - X_n @ B_n
    S_null = (R_n.T @ R_n) / m

    R_ns = np.empty_like(x1)
    for a in range(n_actions):
        mask = a_flat == a
        R_ns[mask] = x1[mask] - x1[mask].mean(axis=0) if np.any(mask) else x1[mask]
    S_ns = (R_ns.T @ R_ns) / m

    R_act = np.empty_like(x1)
    for a in range(n_actions):
        mask = a_flat == a
        na = int(mask.sum())
        if na > 2:
            Xa = np.column_stack([x0[mask], np.ones(na)])
            ra = np.eye(d + 1) * (ridge * na); ra[-1, -1] = 0.0
            Ba = np.linalg.solve(Xa.T @ Xa + ra, Xa.T @ x1[mask])
            R_act[mask] = x1[mask] - Xa @ Ba
        else:
            R_act[mask] = R_n[mask]
    S_act = (R_act.T @ R_act) / m

    S_cp = parallel_sum_psd(S_null, S_ns, rel_tol=1e-6)
    diff = 0.5 * ((S_cp - S_act) + (S_cp - S_act).T)
    vals, vecs = np.linalg.eigh(diff)
    pos = np.maximum(vals, 0.0)
    W_obs = (vecs * pos[None, :]) @ vecs.T
    tr = float(np.trace(W_obs))
    if tr > 1e-12:
        W_obs /= tr
    return mu, sd, W_obs


def el_mean_bounds(samples, alpha=0.05):
    """Owen's Empirical Likelihood one-sided (1-alpha) LCB and UCB for the population mean (skew-valid)."""
    x = np.asarray(samples, dtype=float)
    n = len(x)
    xmin, xmax = float(x.min()), float(x.max())
    if xmax - xmin < 1e-15:
        return xmin, xmax
    thresh = float(chi2.ppf(1.0 - 2.0 * alpha, df=1))  # 1-sided via 2*alpha chi2_1 (Wilks)

    def neg2loglr(mu):
        d = x - mu
        # Solve sum_i d_i / (1 + lam * d_i) = 0 with 1 + lam * d_i > 0
        lo = (-1.0 + 1e-9) / max(d.max(), 1e-12)
        hi = (-1.0 + 1e-9) / min(d.min(), -1e-12)
        # Note: d.min() < 0 < d.max() strictly inside (xmin, xmax)
        lo_b = -1.0 / d.max() + 1e-11
        hi_b = -1.0 / d.min() - 1e-11
        lam = brentq(lambda l: np.sum(d / (1.0 + l * d)), lo_b, hi_b, maxiter=100)
        return float(2.0 * np.sum(np.log1p(lam * d)))

    xbar = float(np.mean(x))
    eps = 1e-9 * (xmax - xmin)
    # LCB in (xmin, xbar)
    if neg2loglr(xmin + eps) <= thresh:
        lcb = xmin
    else:
        lcb = brentq(lambda m: neg2loglr(m) - thresh, xmin + eps, xbar)
    # UCB in (xbar, xmax)
    if neg2loglr(xmax - eps) <= thresh:
        ucb = xmax
    else:
        ucb = brentq(lambda m: neg2loglr(m) - thresh, xbar, xmax - eps)
    return float(lcb), float(ucb)


def test_c4_fixed():
    print("=== VERIFY 1: C4 W_obs Gate + Linear/Spline DPR on SOW-2 ===")
    t0 = time.process_time()
    rng = np.random.default_rng(2303132)
    gens_id = [(float(np.exp(rng.uniform(-0.22, 0.22))), float(rng.uniform(-0.35, 0.35))) for _ in range(6)]
    gens_wrong = [(float(np.exp(rng.uniform(-0.22, 0.22))), float(rng.uniform(-0.35, 0.35))) for _ in range(6)]

    # Parent LC2 on SOW-1
    sp_p = create_world_spec("SOW-1", 2303133, 0.01); sp_p.generators = gens_id
    ds_p = sample_with_state_step(sp_p, 180, 5, np.random.default_rng(2303134), state_step=make_step_affine(gens_id))
    lc2_p = LC2(); lc2_p.fit(ds_p.batch)
    p_sl, p_of = np.array([op.a for op in lc2_p.operators_]), np.array([op.b for op in lc2_p.operators_])

    sp_pw = create_world_spec("SOW-1", 2303135, 0.01); sp_pw.generators = gens_wrong
    ds_pw = sample_with_state_step(sp_pw, 180, 5, np.random.default_rng(2303136), state_step=make_step_affine(gens_wrong))
    lc2_pw = LC2(); lc2_pw.fit(ds_pw.batch)
    w_sl, w_of = np.array([op.a for op in lc2_pw.operators_]), np.array([op.b for op in lc2_pw.operators_])

    # New lifetime SOW-2: N=60 -> D_recal=30, D_gate=30 (disjoint!)
    sp_s2 = create_world_spec("SOW-2", 2303137, 0.01); sp_s2.generators = gens_id
    ds_new = sample_with_state_step(sp_s2, 60, 5, np.random.default_rng(2303138), state_step=make_step_affine(gens_id))
    obs_rec, act_rec = ds_new.batch.obs[:30], ds_new.batch.actions[:30]
    obs_gate, act_gate = ds_new.batch.obs[30:], ds_new.batch.actions[30:]
    nu_rec, nu_gate = ds_new.nuisance[:30], ds_new.nuisance[30:]

    mu_x, sd_x, W_obs = compute_w_obs(obs_rec, act_rec, 6)
    x_rec_n = (obs_rec - mu_x) / sd_x
    x_gate_n = (obs_gate - mu_x) / sd_x
    k = 5

    # Null baseline: strongly regularized linear ridge x_0 -> x_k
    X0_r = np.column_stack([x_rec_n[:, 0, :], np.ones(len(obs_rec))])
    X0_g = np.column_stack([x_gate_n[:, 0, :], np.ones(len(obs_gate))])
    reg0 = np.eye(11) * 10.0; reg0[-1, -1] = 0.0
    B_null = np.linalg.solve(X0_r.T @ X0_r + reg0, X0_r.T @ x_rec_n[:, k, :])
    pred_null = X0_g @ B_null

    # No-state baseline: ridge action sequence -> x_k
    def act_feat(act_arr):
        n_e = len(act_arr)
        F = np.zeros((n_e, k * 6 + 1))
        for t in range(k):
            F[np.arange(n_e), t * 6 + act_arr[:, t]] = 1.0
        F[:, -1] = 1.0
        return F
    Fa_r, Fa_g = act_feat(act_rec), act_feat(act_gate)
    reg_a = np.eye(Fa_r.shape[1]) * 5.0; reg_a[-1, -1] = 0.0
    B_ns = np.linalg.solve(Fa_r.T @ Fa_r + reg_a, Fa_r.T @ x_rec_n[:, k, :])
    pred_ns = Fa_g @ B_ns

    def wobs_loss(pred_g):
        diff = x_gate_n[:, k, :] - pred_g
        return np.einsum("ij,jk,ik->i", diff, W_obs, diff)

    l_null = wobs_loss(pred_null)
    l_ns = wobs_loss(pred_ns)

    def eval_cand(name, z_r, z_g):
        # Bounded 1D readout: linear + 3 tanh knots (ZERO polynomial blowup!)
        zm, zs = float(np.mean(z_r)), max(float(np.std(z_r)), 1e-8)
        def phi(z):
            u = (z - zm) / zs
            return np.column_stack([np.tanh(u), np.tanh(u - 1.0), np.tanh(u + 1.0), np.clip(u, -3.5, 3.5), np.ones(len(u))])
        Pr, Pg = phi(z_r), phi(z_g)
        reg = np.eye(5) * 2.0; reg[-1, -1] = 0.0
        B = np.linalg.solve(Pr.T @ Pr + reg, Pr.T @ x_rec_n[:, k, :])
        l_c = wobs_loss(Pg @ B)
        rng_p = np.random.default_rng(2303191)
        p_null = sign_flip_pvalue(0.95 * l_null - l_c, rng_p)
        p_ns = sign_flip_pvalue(0.95 * l_ns - l_c, rng_p)
        print(f"  {name:22s}: loss={l_c.mean():.4f} (null={l_null.mean():.4f}, ns={l_ns.mean():.4f}) | "
              f"p_null={p_null:.4f}, p_ns={p_ns:.4f} -> {'PASS' if (p_null < 0.05 and p_ns < 0.05) else 'REJECT'}")

    enc_lin, _ = dpr_e2_clean(obs_rec, act_rec, p_sl, p_of, 6, ridge=1e-2, refine_spline=False)
    eval_cand("True_DPR_E2_lin",
              latent_trajectories(enc_lin(obs_rec[:, 0]), act_rec[:, :k], p_sl, p_of)[:, -1],
              latent_trajectories(enc_lin(obs_gate[:, 0]), act_gate[:, :k], p_sl, p_of)[:, -1])

    enc_spl, _ = dpr_e2_clean(obs_rec, act_rec, p_sl, p_of, 6, ridge=1e-2, refine_spline=True)
    eval_cand("True_DPR_E2_spline",
              latent_trajectories(enc_spl(obs_rec[:, 0]), act_rec[:, :k], p_sl, p_of)[:, -1],
              latent_trajectories(enc_spl(obs_gate[:, 0]), act_gate[:, :k], p_sl, p_of)[:, -1])

    enc_w, _ = dpr_e2_clean(obs_rec, act_rec, w_sl, w_of, 6, ridge=1e-2, refine_spline=False)
    eval_cand("WrongWorld_DPR_E2",
              latent_trajectories(enc_w(obs_rec[:, 0]), act_rec[:, :k], w_sl, w_of)[:, -1],
              latent_trajectories(enc_w(obs_gate[:, 0]), act_gate[:, :k], w_sl, w_of)[:, -1])

    eval_cand("Cheat_PureNuisance", nu_rec[:, 0, 2], nu_gate[:, 0, 2])
    d_r = latent_trajectories(np.zeros(len(obs_rec)), act_rec[:, :k], p_sl, p_of)[:, -1]
    d_g = latent_trajectories(np.zeros(len(obs_gate)), act_gate[:, :k], p_sl, p_of)[:, -1]
    eval_cand("Cheat_PureDrift", d_r, d_g)
    eval_cand("Cheat_NuisPlusDrift", nu_rec[:, 0, 2] + d_r, nu_gate[:, 0, 2] + d_g)
    print(f"Verify 1 CPU: {time.process_time()-t0:.2f}s\n")


def test_r2_warm_and_el():
    print("=== VERIFY 2: Warm-Started Pole-Safe R2 + Owen EL on Huberized Loss ===")
    t0 = time.process_time()
    spec_m = create_world_spec("SOW-1", 2303139, 0.01)
    mobius = [
        (1.0, 0.0, 0.0), (1.0, 0.35, 0.35), (1.0, -0.35, -0.35),
        (1.3, 0.0, 0.25), (0.8, 0.15, -0.25), (1.15, -0.25, 0.30),
    ]
    def step_mob(sp, u, act):
        out = np.empty_like(u)
        for a in range(6):
            m = act == a
            if np.any(m):
                al, be, ka = mobius[a]
                out[m] = (al * u[m] + be) / (ka * u[m] + 1.0)
        return out
    ds_mob = sample_with_state_step(spec_m, 180, 5, np.random.default_rng(2303140),
                                    state_step=step_mob, init_u_range=(-0.55, 0.55))
    ds_ev = sample_with_state_step(spec_m, 120, 8, np.random.default_rng(2303141),
                                   state_step=step_mob, init_u_range=(-0.55, 0.55))
    lc2_m = LC2(); diag_m = lc2_m.fit(ds_mob.batch)
    tr_i, sel_i, cert_i = lc2_m.splits_
    m_tr = lc2_m._measure_batch(ds_mob.batch.slice_episodes(tr_i))
    m_cert = lc2_m._measure_batch(ds_mob.batch.slice_episodes(cert_i))
    m_ev = lc2_m._measure_batch(ds_ev.batch)
    a_tr, a_cert, a_ev = ds_mob.batch.actions[tr_i], ds_mob.batch.actions[cert_i], ds_ev.batch.actions

    # Warm-start R2 from LC2's affine prediction fit!
    f_aff = lc2_m.prediction_
    ch0 = f_aff.chart
    n_tr, width = m_tr.shape
    n_b = len(ch0.theta)
    basis = np.linalg.svd(np.eye(n_b) - 1 / n_b, full_matrices=False)[0][:, :-1]
    q = n_b - 1
    k_glob = q + 18
    d2 = np.sqrt(1e-3 * m_tr.size) * (_second_diff(n_b) @ basis)
    z_tr0 = ch0.h(m_tr)
    z_max_abs = float(np.quantile(np.abs(z_tr0), 0.995)) + 0.5
    c_bound = 0.7 / max(z_max_abs, 1.0)  # guarantees |c_a * z| <= 0.7 -> denominator >= 0.3 on domain!
    regs = n_b - 2
    row, col = np.indices((m_tr.size, k_glob))
    dat = np.arange(m_tr.size)
    rr, rc = np.indices((regs, q))
    rows = np.r_[row.ravel(), dat, rr.ravel() + m_tr.size]
    cols = np.r_[col.ravel(), k_glob + dat // width, rc.ravel()]
    sparsity = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m_tr.size + regs, k_glob + n_tr))

    def unpack(p):
        ch = CocycleChart(ch0.knots, basis @ p[:q], float(np.median(m_tr)), 1001)
        log_det = np.clip(p[q:q + 6], -1.5, 1.5)
        b = p[q + 6:q + 12]
        c = c_bound * np.tanh(p[q + 12:q + 18])
        a = np.exp(log_det) + b * c
        return ch, a, b, c, p[k_glob:]

    def rollout(z0, act, a, b, c):
        z = np.empty((len(z0), act.shape[1] + 1))
        z[:, 0] = z0
        for t in range(act.shape[1]):
            idx = act[:, t]
            den = c[idx] * z[:, t] + 1.0
            den = np.where(np.abs(den) < 0.1, np.where(den >= 0, 0.1, -0.1), den)
            z[:, t + 1] = np.clip((a[idx] * z[:, t] + b[idx]) / den, -30.0, 30.0)
        return z

    p0 = np.r_[basis.T @ ch0.theta, np.log(f_aff.slopes), f_aff.offsets, np.zeros(6), f_aff.initial_states]
    t_r2 = time.process_time()
    sol = least_squares(lambda p: np.r_[(unpack(p)[0].h_inv(rollout(unpack(p)[4], a_tr, *unpack(p)[1:4])) - m_tr).ravel(), d2 @ p[:q]],
                        p0, jac_sparsity=sparsity, method="trf", x_scale="jac", max_nfev=80)
    ch_r2, a_r2, b_r2, c_r2, _ = unpack(sol.x)
    t_r2_cpu = time.process_time() - t_r2

    # Cert errors
    err_aff = f_aff.chart.h_inv(lc2_m._path(f_aff, m_cert, a_cert, fit_initial=True)) - m_cert
    z0_c = ch_r2.h(m_cert[:, 0]).copy()
    for _ in range(15):
        zc = rollout(z0_c, a_cert, a_r2, b_r2, c_r2)
        zp = rollout(z0_c + 1e-5, a_cert, a_r2, b_r2, c_r2)
        rc_v = ch_r2.h_inv(zc) - m_cert
        jc_v = (ch_r2.h_inv(zp) - ch_r2.h_inv(zc)) / 1e-5
        z0_c -= np.sum(rc_v * jc_v, axis=1) / (np.sum(jc_v * jc_v, axis=1) + 1e-10)
    err_r2 = ch_r2.h_inv(rollout(z0_c, a_cert, a_r2, b_r2, c_r2)) - m_cert

    var_tr = float(np.var(m_tr))
    kappa_h = 1.5 * np.sqrt(var_tr)
    delta_h = huber_step_loss(err_aff, kappa_h, var_tr) - huber_step_loss(err_r2, kappa_h, var_tr)
    lcb_el, ucb_el = el_mean_bounds(delta_h, alpha=0.025)

    m_k5_lc2 = lc2_m.rollout_measurement(ds_ev.batch.obs[:, 0], a_ev[:, :5])
    m_k5_r2 = ch_r2.h_inv(rollout(ch_r2.h(m_ev[:, 0]), a_ev[:, :5], a_r2, b_r2, c_r2)[:, -1])
    print(f"  PSL(2,R) warm-R2 cpu={t_r2_cpu:.2f}s (ok={sol.success}) | "
          f"Huber delta={delta_h.mean():.5f} EL-95%=[{lcb_el:.5f}, {ucb_el:.5f}] | "
          f"m-k5: LC2={np.mean((m_k5_lc2-m_ev[:,5])**2)/np.var(m_ev[:,5]):.5f} vs R2={np.mean((m_k5_r2-m_ev[:,5])**2)/np.var(m_ev[:,5]):.5f}")

    # Monte Carlo coverage check of Owen EL UCB vs naive t-UCB on right-skewed sparse mixture at n=36!
    rng_mc = np.random.default_rng(2303142)
    cov_el, cov_t = 0, 0
    n_mc = 1000
    # Sparse right-skewed: 80% N(0, 0.01^2) + 20% Exp(mean=0.05) -> true mean = 0.01
    true_mu = 0.20 * 0.05
    t_crit = float(t_dist.ppf(0.95, df=35))
    for _ in range(n_mc):
        is_hit = rng_mc.random(36) < 0.20
        samp = np.where(is_hit, rng_mc.exponential(0.05, size=36), rng_mc.normal(0.0, 0.005, size=36))
        _, ucb_e = el_mean_bounds(samp, alpha=0.05)
        ucb_t = float(samp.mean() + t_crit * samp.std(ddof=1) / np.sqrt(36))
        cov_el += int(true_mu <= ucb_e)
        cov_t += int(true_mu <= ucb_t)
    print(f"  Skewed sparse mixture (n=36, target 95% UCB): naive t cov={cov_t/n_mc:.3f}, Owen EL cov={cov_el/n_mc:.3f}")
    print(f"Verify 2 CPU: {time.process_time()-t0:.2f}s\n")


if __name__ == "__main__":
    test_c4_fixed()
    test_r2_warm_and_el()
