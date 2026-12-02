"""Bounded verification of revised FTISL v2 spec (C1, C3, C4, C5; seeds 2303114-2303139)."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.interpolate import BSpline
from scipy.stats import t as t_dist

REPO = r"C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo"
sys.path.insert(0, REPO)

from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool.eval.scalar_worlds import (
    create_world_spec, render_observation, _u_to_raw_s, _echo_from_action, _step_nuisance,
)
from mixdog_phase1_single_tool.core.co_jepa_acor import parallel_sum_psd
from mixdog_phase1_single_tool_002.core.lc_jepa import CocycleChart, _quantile_knots, _second_diff, latent_trajectories
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import sample_with_state_step
from mixdog_phase1_single_tool_003.core.lc2 import LC2


def make_step_affine(gens):
    def step_fn(sp, u, act):
        out = np.empty_like(u)
        for a in range(sp.n_actions):
            m = act == a
            if np.any(m):
                g, d = gens[a]
                out[m] = g * u[m] + d
        return out
    return step_fn


def dpr_v2_fit(obs, actions, slopes, offsets, n_actions, *, ridge=1e-2, mode="E1_subtract"):
    """Revised DPR on t=1..T (eliminating dummy trap & unknown a_{-1} at t=0).

    mode:
      - 'E1_subtract': FWL ridge; returns m(x_t, a_{t-1}) = w^T x_t + beta[a_{t-1}] (t>=1),
                       and m0(x_0) = w^T x_0 + mean(beta) (t=0).
      - 'E2_nullspace': Estimates echo vectors H_echo via forward regression of P_perp(X)
                        on [P_perp(Delta), P_perp(E)], projects w orthogonal to centered H_echo,
                        so m(x_t) = w^T x_t + b has near-zero echo EVEN AT t=0!
    """
    n, width, d = obs.shape
    # Drop t=0: work strictly on t=1..T so a_{t-1} is always observed and sum_a E_{e,t,a} = 1!
    x = obs[:, 1:, :]  # (n, T, d)
    T = x.shape[1]
    mu = x.reshape(-1, d).mean(axis=0)
    sd = np.maximum(x.reshape(-1, d).std(axis=0), 1e-8)
    xn = (x - mu) / sd  # (n, T, d)

    # Full trajectory recurrence for t=0..T, then slice t=1..T
    gam_full = np.ones((n, width))
    delt_full = np.zeros((n, width))
    for t in range(width - 1):
        a = actions[:, t]
        gam_full[:, t + 1] = gam_full[:, t] * slopes[a]
        delt_full[:, t + 1] = slopes[a] * delt_full[:, t] + offsets[a]

    gam = gam_full[:, 1:]   # (n, T)
    delt = delt_full[:, 1:] # (n, T)
    g_norm2 = np.sum(gam * gam, axis=1, keepdims=True)

    def proj_gam(arr):
        dot = np.sum(arr * gam[..., None], axis=1, keepdims=True)
        return arr - (dot / g_norm2[..., None]) * gam[..., None]

    y = proj_gam(delt[..., None])[..., 0].ravel()  # (n*T,)
    X = proj_gam(xn).reshape(-1, d)                 # (n*T, d)

    # Lag-1 action indicator E on t=1..T: sum_a E_{e,t,a} = 1 absorbs intercept b cleanly (no dummy trap!)
    E = np.zeros((n, T, n_actions))
    for t in range(T):
        E[np.arange(n), t, actions[:, t]] = 1.0  # actions[:, t] is a_{t} which produced obs[:, t+1]!
    U = proj_gam(E).reshape(-1, n_actions)

    u_svd, s_svd, _ = np.linalg.svd(U, full_matrices=False)
    keep = s_svd > 1e-10 * (s_svd[0] if len(s_svd) else 1.0)
    Q_u = u_svd[:, keep]

    yp = y - Q_u @ (Q_u.T @ y)
    Xp = X - Q_u @ (Q_u.T @ X)

    # Observable identifiability check C1(a)
    y_norm2 = float(np.sum(y ** 2))
    yp_norm2 = float(np.sum(yp ** 2))
    rho_target = yp_norm2 / max(y_norm2, 1e-15)
    target_var = yp_norm2 / len(yp)
    # Check static-offset visibility (how well P_gam^perp sees per-episode constant 1)
    p1 = proj_gam(np.ones((n, T, 1)))[..., 0].ravel()
    rho_const = float(np.mean(p1 ** 2))

    info = {
        "rho_target": rho_target,
        "target_var": target_var,
        "rho_const": rho_const,
        "identifiable": bool(rho_target > 0.05 and target_var > 1e-4),
    }

    if not info["identifiable"]:
        return None, info

    if mode == "E1_subtract":
        w = np.linalg.solve(Xp.T @ Xp + ridge * len(yp) * np.eye(d), Xp.T @ yp)
        beta = np.linalg.lstsq(U, y - X @ w, rcond=None)[0]
        b_mean = float(np.mean(beta))
        info["beta_spread"] = float(np.ptp(beta))

        def encode(obs_in, prev_actions=None):
            xn_in = (obs_in - mu) / sd
            raw_m = xn_in @ w
            if prev_actions is None:
                return raw_m + b_mean
            return raw_m + beta[prev_actions]

        return encode, info

    elif mode == "E2_nullspace":
        # Forward regression of P_perp(X) on [P_perp(Delta), P_perp(E)] -> estimates H_echo!
        Z_design = np.column_stack([y, U])
        # Solve ridge-stabilized LS for [c_vec; H_echo] (1 + n_actions, d)
        coef = np.linalg.lstsq(Z_design, X, rcond=None)[0]
        H_echo = coef[1:, :]  # (n_actions, d)
        H_cent = H_echo - H_echo.mean(axis=0, keepdims=True)
        # Soft-or-hard echo annihilation in w: penalize ||H_cent w||^2 strongly (or project out top singular dirs)
        # Wait: exact echo penalty with weight alpha_e * N*T forces w orthogonal to estimated echo subspace!
        # Let's check exact penalty: Xp^T Xp + alpha_e * N*T * H_cent^T H_cent + ridge * N*T * I
        alpha_e = 50.0
        A = Xp.T @ Xp + (alpha_e * len(yp)) * (H_cent.T @ H_cent) + (ridge * len(yp)) * np.eye(d)
        w = np.linalg.solve(A, Xp.T @ yp)
        beta = np.linalg.lstsq(U, y - X @ w, rcond=None)[0]
        b_mean = float(np.mean(beta))
        info["beta_spread"] = float(np.ptp(beta))

        def encode(obs_in, prev_actions=None):
            xn_in = (obs_in - mu) / sd
            raw_m = xn_in @ w
            if prev_actions is None:
                return raw_m + b_mean
            return raw_m + beta[prev_actions]

        return encode, info


def compute_w_cp(obs_tr, act_tr, n_actions, ridge=1e-2):
    """Fixed, model-independent Anderson-Duffin metric W_cp on standardized raw obs space."""
    n, width, d = obs_tr.shape
    mu = obs_tr.reshape(-1, d).mean(axis=0)
    sd = np.maximum(obs_tr.reshape(-1, d).std(axis=0), 1e-8)
    xn = (obs_tr - mu) / sd
    x0 = xn[:, :-1, :].reshape(-1, d)
    x1 = xn[:, 1:, :].reshape(-1, d)
    a_flat = act_tr.ravel()
    m = len(x0)

    # S_null: residual of x_{t+1} predicted linearly from x_t (ignoring action)
    X_n = np.column_stack([x0, np.ones(m)])
    reg_n = np.eye(d + 1) * (ridge * m)
    reg_n[-1, -1] = 0.0
    B_n = np.linalg.solve(X_n.T @ X_n + reg_n, X_n.T @ x1)
    R_n = x1 - X_n @ B_n
    S_null = (R_n.T @ R_n) / m

    # S_no_state: residual of x_{t+1} predicted from action alone
    R_ns = np.empty_like(x1)
    for a in range(n_actions):
        mask = a_flat == a
        if np.any(mask):
            R_ns[mask] = x1[mask] - x1[mask].mean(axis=0)
        else:
            R_ns[mask] = x1[mask]
    S_ns = (R_ns.T @ R_ns) / m

    W_cp = parallel_sum_psd(S_null, S_ns, rel_tol=1e-6)
    tr = float(np.trace(W_cp))
    if tr > 1e-12:
        W_cp = W_cp / tr
    return mu, sd, W_cp


def sign_flip_pvalue(diffs, rng, n_perm=4999):
    """Exact one-sided sign-flip randomization p-value for H0: symmetric around <= 0 vs H1: mean > 0."""
    obs_mean = float(np.mean(diffs))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    perm_means = (signs @ diffs) / len(diffs)
    return float((1 + np.sum(perm_means >= obs_mean)) / (n_perm + 1))


def studentized_boot_ucb(samples, alpha=0.05, n_boot=4000, seed=2303198):
    """One-sided skew-valid upper confidence bound via studentized bootstrap-t."""
    x = np.asarray(samples, dtype=float)
    n = len(x)
    mu = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    if se < 1e-15:
        return mu, mu
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb = x[idx]
    mub = xb.mean(axis=1)
    seb = xb.std(axis=1, ddof=1) / np.sqrt(n)
    valid = seb > 1e-15
    t_star = (mub[valid] - mu) / seb[valid]
    # Lower quantile of T* gives UPPER bound for mu; upper quantile gives LOWER bound
    q_lo = float(np.quantile(t_star, alpha))
    q_hi = float(np.quantile(t_star, 1.0 - alpha))
    return mu - q_hi * se, mu - q_lo * se  # (LCB, UCB)


def check_c1_and_c4():
    print("=== CHECK A: C1 (Identifiability, E1 vs E2 Echo, Static Leak, EIV Bias) ===")
    t0 = time.process_time()
    rng = np.random.default_rng(2303114)
    gens_id = [(float(np.exp(rng.uniform(-0.22, 0.22))), float(rng.uniform(-0.35, 0.35))) for _ in range(6)]
    gens_wrong = [(float(np.exp(rng.uniform(-0.22, 0.22))), float(rng.uniform(-0.35, 0.35))) for _ in range(6)]
    gens_cfp = [(g, (1.0 - g) * (-1.0)) for g in (1.0, 1.25, 0.8, 1.15, 1/1.15, 1.4)]
    gens_comm = [(1.0, d) for d in (0.0, 0.35, -0.35, 0.2, -0.2, 0.5)]

    # 1. Check identifiability metric on all 3 operator types
    for label, g_list in [("Random_Aff", gens_id), ("CommonFixedPt_CFP", gens_cfp), ("Commensurate_Trans", gens_comm)]:
        sp = create_world_spec("SOW-2", 2303115, 0.01)
        sp.generators = g_list
        ds = sample_with_state_step(sp, 60, 5, np.random.default_rng(2303116), state_step=make_step_affine(g_list))
        sl = np.array([g for g, _ in g_list])
        of = np.array([d for _, d in g_list])
        _, info = dpr_v2_fit(ds.batch.obs, ds.batch.actions, sl, of, 6, mode="E1_subtract")
        print(f"  {label:20s}: rho_target={info['rho_target']:.5f}, target_var={info['target_var']:.5f}, "
              f"rho_const={info['rho_const']:.5f}, identifiable={info['identifiable']}")

    # 2. Check E1 vs E2 echo spread (t=0 vs t>=1), static-offset leak, and EIV scale bias at sigma=0.01 & 0.08
    for sigma in (0.01, 0.08):
        sp_new = create_world_spec("SOW-1", 2303117, sigma)
        sp_new.generators = gens_id
        ds_tr = sample_with_state_step(sp_new, 120, 5, np.random.default_rng(2303118), state_step=make_step_affine(gens_id))
        sl = np.array([g for g, _ in gens_id])
        of = np.array([d for _, d in gens_id])
        for mode in ("E1_subtract", "E2_nullspace"):
            enc, info = dpr_v2_fit(ds_tr.batch.obs, ds_tr.batch.actions, sl, of, 6, ridge=1e-3, mode=mode)
            # Measure echo spread at fixed u=0, nu=0 across the 6 actions (noiseless)
            s_fix = np.zeros(6)
            nu_fix = np.zeros((6, 4))
            ec_6 = _echo_from_action(np.arange(6))
            x_6 = render_observation(sp_new, s_fix, nu_fix, ec_6, np.random.default_rng(1), noise_std_override=0.0)
            m_t0 = enc(x_6, prev_actions=None)
            m_t1 = enc(x_6, prev_actions=np.arange(6))
            # Measure static-offset leak corr(m, nu_2) at fixed u=0, echo=0
            rng_l = np.random.default_rng(2303119)
            u_grid = rng_l.uniform(-0.65, 0.65, size=500)
            nu_rand = rng_l.normal(0, 1, size=(500, 4))
            ec_zero = _echo_from_action(np.zeros(500, dtype=int))
            x_test = render_observation(sp_new, _u_to_raw_s("SOW-1", u_grid), nu_rand, ec_zero, rng_l, noise_std_override=0.0)
            m_test = enc(x_test, prev_actions=np.zeros(500, dtype=int))
            # Partial corr with nu_2 after linear regression on u
            coef_u = np.polyfit(u_grid, m_test, 1)
            res_m = m_test - np.polyval(coef_u, u_grid)
            corr_nu2 = abs(np.corrcoef(res_m, nu_rand[:, 2])[0, 1])
            scale_ratio = float(coef_u[0])  # true is ~1.0 (since SOW-1 g1=u+0.25tanh(u))
            # Better EIV scale check: slope of m_test on u_grid vs sigma=0 oracle slope
            print(f"  sigma={sigma} {mode:13s}: echo_spread(t=0)={np.ptp(m_t0):.4f}, echo_spread(t>=1)={np.ptp(m_t1):.4f}, "
                  f"resid_corr_nu2={corr_nu2:.3f}, slope_on_u={scale_ratio:.4f}")

    # 3. Check C4 W_cp observation-space gate on true DPR vs cheats vs wrong-world!
    print("\n=== CHECK B: C4 Observation-Space W_cp Gate (IUT + Cheats) ===")
    sp_s2 = create_world_spec("SOW-2", 2303120, 0.01)
    sp_s2.generators = gens_id
    # Parent LC2 on SOW-1
    sp_p = create_world_spec("SOW-1", 2303121, 0.01)
    sp_p.generators = gens_id
    ds_p = sample_with_state_step(sp_p, 180, 5, np.random.default_rng(2303122), state_step=make_step_affine(gens_id))
    lc2_p = LC2()
    lc2_p.fit(ds_p.batch)
    p_sl = np.array([op.a for op in lc2_p.operators_])
    p_of = np.array([op.b for op in lc2_p.operators_])

    sp_pw = create_world_spec("SOW-1", 2303123, 0.01)
    sp_pw.generators = gens_wrong
    ds_pw = sample_with_state_step(sp_pw, 180, 5, np.random.default_rng(2303124), state_step=make_step_affine(gens_wrong))
    lc2_pw = LC2()
    lc2_pw.fit(ds_pw.batch)
    w_sl = np.array([op.a for op in lc2_pw.operators_])
    w_of = np.array([op.b for op in lc2_pw.operators_])

    # New lifetime SOW-2: N_adapt = 60 -> D_recal=24, D_sel=12, D_gate=24 (disjoint!)
    ds_new = sample_with_state_step(sp_s2, 60, 5, np.random.default_rng(2303125), state_step=make_step_affine(gens_id))
    obs_rec, act_rec = ds_new.batch.obs[:36], ds_new.batch.actions[:36]
    obs_gate, act_gate = ds_new.batch.obs[36:], ds_new.batch.actions[36:]  # n_gate = 24
    nu_rec, nu_gate = ds_new.nuisance[:36], ds_new.nuisance[36:]

    mu_x, sd_x, W_cp = compute_w_cp(obs_rec, act_rec, 6)
    x_rec_n = (obs_rec - mu_x) / sd_x
    x_gate_n = (obs_gate - mu_x) / sd_x
    k = 5  # downstream horizon k=5

    # Null baseline: ridge predict x_k from x_0 on D_rec
    X0_rec = np.column_stack([x_rec_n[:, 0, :], np.ones(len(obs_rec))])
    X0_gate = np.column_stack([x_gate_n[:, 0, :], np.ones(len(obs_gate))])
    reg0 = np.eye(11) * 1.0; reg0[-1, -1] = 0.0
    B_null = np.linalg.solve(X0_rec.T @ X0_rec + reg0, X0_rec.T @ x_rec_n[:, k, :])
    pred_null = X0_gate @ B_null

    # No-state baseline: ridge predict x_k from full action sequence one-hots (k*6 = 30)
    def act_feat(act_arr):
        n_e = len(act_arr)
        F = np.zeros((n_e, k * 6 + 1))
        for t in range(k):
            F[np.arange(n_e), t * 6 + act_arr[:, t]] = 1.0
        F[:, -1] = 1.0
        return F
    Fa_rec, Fa_gate = act_feat(act_rec), act_feat(act_gate)
    reg_a = np.eye(Fa_rec.shape[1]) * 2.0; reg_a[-1, -1] = 0.0
    B_ns = np.linalg.solve(Fa_rec.T @ Fa_rec + reg_a, Fa_rec.T @ x_rec_n[:, k, :])
    pred_ns = Fa_gate @ B_ns

    def wcp_ep_loss(pred_gate):
        diff = x_gate_n[:, k, :] - pred_gate
        return np.einsum("ij,jk,ik->i", diff, W_cp, diff)

    l_null = wcp_ep_loss(pred_null)
    l_ns = wcp_ep_loss(pred_ns)

    def eval_z_candidate(name, z_rec_k, z_gate_k):
        # Fixed 1D cubic polynomial/ridge readout z_k -> x_k fit on D_rec only
        zm, zs = float(np.mean(z_rec_k)), max(float(np.std(z_rec_k)), 1e-8)
        def phi_z(z):
            zn = np.clip((z - zm) / zs, -4.0, 4.0)
            return np.column_stack([zn, zn**2, zn**3, np.ones(len(zn))])
        Phi_r, Phi_g = phi_z(z_rec_k), phi_z(z_gate_k)
        reg_z = np.eye(4) * 0.5; reg_z[-1, -1] = 0.0
        B_z = np.linalg.solve(Phi_r.T @ Phi_r + reg_z, Phi_r.T @ x_rec_n[:, k, :])
        l_c = wcp_ep_loss(Phi_g @ B_z)
        rng_p = np.random.default_rng(2303190)
        p_null = sign_flip_pvalue(0.95 * l_null - l_c, rng_p)
        p_ns = sign_flip_pvalue(0.95 * l_ns - l_c, rng_p)
        print(f"  {name:20s}: loss={l_c.mean():.4f} (null={l_null.mean():.4f}, ns={l_ns.mean():.4f}) | "
              f"p_null={p_null:.4f}, p_ns={p_ns:.4f} -> {'PASS' if (p_null < 0.05 and p_ns < 0.05) else 'REJECT'}")

    # True DPR (E2)
    enc_t, _ = dpr_v2_fit(obs_rec, act_rec, p_sl, p_of, 6, ridge=1e-2, mode="E2_nullspace")
    z_rec_t = latent_trajectories(enc_t(obs_rec[:, 0]), act_rec[:, :k], p_sl, p_of)[:, -1]
    z_gate_t = latent_trajectories(enc_t(obs_gate[:, 0]), act_gate[:, :k], p_sl, p_of)[:, -1]
    eval_z_candidate("True_DPR_E2", z_rec_t, z_gate_t)

    # Wrong-world DPR
    enc_w, _ = dpr_v2_fit(obs_rec, act_rec, w_sl, w_of, 6, ridge=1e-2, mode="E2_nullspace")
    z_rec_w = latent_trajectories(enc_w(obs_rec[:, 0]), act_rec[:, :k], w_sl, w_of)[:, -1]
    z_gate_w = latent_trajectories(enc_w(obs_gate[:, 0]), act_gate[:, :k], w_sl, w_of)[:, -1]
    eval_z_candidate("WrongWorld_DPR", z_rec_w, z_gate_w)

    # Cheat 1: pure static nuisance nu_2
    eval_z_candidate("Cheat_PureNuisance", nu_rec[:, 0, 2], nu_gate[:, 0, 2])
    # Cheat 2: pure action drift Delta_k (w=0)
    d_rec_k = latent_trajectories(np.zeros(len(obs_rec)), act_rec[:, :k], p_sl, p_of)[:, -1]
    d_gate_k = latent_trajectories(np.zeros(len(obs_gate)), act_gate[:, :k], p_sl, p_of)[:, -1]
    eval_z_candidate("Cheat_PureDrift", d_rec_k, d_gate_k)
    # Cheat 3: static nuisance + pure drift (nu_2 + Delta_k)
    eval_z_candidate("Cheat_NuisPlusDrift", nu_rec[:, 0, 2] + d_rec_k, nu_gate[:, 0, 2] + d_gate_k)
    print(f"Checks A+B CPU: {time.process_time()-t0:.2f}s\n")


def huber_step_loss(err, kappa, var_m):
    """2 * Huber_kappa(err) / var_m: equals err^2 / var_m for |err| <= kappa."""
    ae = np.abs(err)
    h = np.where(ae <= kappa, err * err, 2.0 * kappa * ae - kappa * kappa)
    return np.mean(h, axis=1) / max(var_m, 1e-12)


def check_c5_and_r1_r2():
    print("=== CHECK C: C5 Huber Trigger + Skew-Valid UCB + R1 Joint Refit + Sparse R2 ===")
    t0 = time.process_time()

    # 1. PSL(2,R) world: compare LC2 quadratic trigger vs C5 Huberized trigger + Sparse-Jacobian PSL(2,R)
    spec_m = create_world_spec("SOW-1", 2303126, 0.01)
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
    ds_mob = sample_with_state_step(spec_m, 180, 5, np.random.default_rng(2303127),
                                    state_step=step_mob, init_u_range=(-0.55, 0.55))
    ds_mob_ev = sample_with_state_step(spec_m, 120, 8, np.random.default_rng(2303128),
                                       state_step=step_mob, init_u_range=(-0.55, 0.55))
    lc2_m = LC2()
    diag_m = lc2_m.fit(ds_mob.batch)
    tr_i, sel_i, cert_i = lc2_m.splits_
    m_tr = lc2_m._measure_batch(ds_mob.batch.slice_episodes(tr_i))
    m_cert = lc2_m._measure_batch(ds_mob.batch.slice_episodes(cert_i))
    m_ev = lc2_m._measure_batch(ds_mob_ev.batch)
    a_tr, a_cert, a_ev = ds_mob.batch.actions[tr_i], ds_mob.batch.actions[cert_i], ds_mob_ev.batch.actions

    # Sparse-Jacobian PSL(2,R) fit
    t_r2 = time.process_time()
    n_tr, width = m_tr.shape
    lo, hi = np.quantile(m_tr, [0.005, 0.995])
    knots = _quantile_knots(m_tr.ravel(), lo, hi, 6)
    ref = float(np.median(m_tr))
    n_b = len(knots) - 4
    basis = np.linalg.svd(np.eye(n_b) - 1 / n_b, full_matrices=False)[0][:, :-1]
    q = n_b - 1
    k_glob = q + 3 * 6
    d2 = np.sqrt(1e-3 * m_tr.size) * (_second_diff(n_b) @ basis)
    regs = n_b - 2
    row, col = np.indices((m_tr.size, k_glob))
    dat = np.arange(m_tr.size)
    rr, rc = np.indices((regs, q))
    rows = np.r_[row.ravel(), dat, rr.ravel() + m_tr.size]
    cols = np.r_[col.ravel(), k_glob + dat // width, rc.ravel()]
    sparsity = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m_tr.size + regs, k_glob + n_tr))

    def unpack_r2(p):
        ch = CocycleChart(knots, basis @ p[:q], ref, 1001)
        log_det = np.clip(p[q:q + 6], -2.0, 2.0)
        b = p[q + 6:q + 12]
        c = np.clip(p[q + 12:q + 18], -1.2, 1.2)
        a = np.exp(log_det) + b * c
        return ch, a, b, c, p[k_glob:]

    def rollout_r2(z0, act, a, b, c):
        z = np.empty((len(z0), act.shape[1] + 1))
        z[:, 0] = z0
        for t in range(act.shape[1]):
            idx = act[:, t]
            den = c[idx] * z[:, t] + 1.0
            den = np.where(np.abs(den) < 0.05, np.where(den >= 0, 0.05, -0.05), den)
            z[:, t + 1] = np.clip((a[idx] * z[:, t] + b[idx]) / den, -50.0, 50.0)
        return z

    p0 = np.r_[np.zeros(q), np.zeros(6), np.zeros(6), np.zeros(6), m_tr[:, 0] - ref]
    sol_r2 = least_squares(lambda p: np.r_[(unpack_r2(p)[0].h_inv(rollout_r2(unpack_r2(p)[4], a_tr, *unpack_r2(p)[1:4])) - m_tr).ravel(), d2 @ p[:q]],
                           p0, jac_sparsity=sparsity, method="trf", x_scale="jac", max_nfev=80)
    ch_r2, a_r2, b_r2, c_r2, _ = unpack_r2(sol_r2.x)
    t_r2_cpu = time.process_time() - t_r2

    # Compute cert errors for LC2 affine vs R2 PSL(2,R)
    z_aff_cert = lc2_m._path(lc2_m.prediction_, m_cert, a_cert, fit_initial=True)
    err_aff_cert = lc2_m.prediction_.chart.h_inv(z_aff_cert) - m_cert
    # Infer z0 for R2 on cert (10 GN steps or simple 1D least_squares per episode)
    z0_r2_cert = ch_r2.h(m_cert[:, 0]).copy()
    for _ in range(15):
        z_cur = rollout_r2(z0_r2_cert, a_cert, a_r2, b_r2, c_r2)
        eps_fd = 1e-5
        z_p = rollout_r2(z0_r2_cert + eps_fd, a_cert, a_r2, b_r2, c_r2)
        res_c = ch_r2.h_inv(z_cur) - m_cert
        j_c = (ch_r2.h_inv(z_p) - ch_r2.h_inv(z_cur)) / eps_fd
        z0_r2_cert -= np.sum(res_c * j_c, axis=1) / (np.sum(j_c * j_c, axis=1) + 1e-10)
    err_r2_cert = ch_r2.h_inv(rollout_r2(z0_r2_cert, a_cert, a_r2, b_r2, c_r2)) - m_cert

    var_tr = float(np.var(m_tr))
    kappa_h = 1.5 * np.sqrt(var_tr)
    delta_h = huber_step_loss(err_aff_cert, kappa_h, var_tr) - huber_step_loss(err_r2_cert, kappa_h, var_tr)
    lcb_h, ucb_h = studentized_boot_ucb(delta_h, alpha=0.025)
    m_k5_lc2 = lc2_m.rollout_measurement(ds_mob_ev.batch.obs[:, 0], a_ev[:, :5])
    m_k5_r2 = ch_r2.h_inv(rollout_r2(ch_r2.h(m_ev[:, 0]), a_ev[:, :5], a_r2, b_r2, c_r2)[:, -1])
    print(f"  PSL(2,R) sparse R2 cpu={t_r2_cpu:.2f}s (ok={sol_r2.success}) | "
          f"LC2 status={diag_m.status} | Huber delta={delta_h.mean():.5f} boot-t 95%=[{lcb_h:.5f}, {ucb_h:.5f}] | "
          f"m-k5: LC2={np.mean((m_k5_lc2-m_ev[:,5])**2)/np.var(m_ev[:,5]):.5f} vs R2={np.mean((m_k5_r2-m_ev[:,5])**2)/np.var(m_ev[:,5]):.5f}")

    # 2. Kink world: R1 WITH joint chart refit (sparse Jacobian!) vs LC2 tanh23
    rng_k = np.random.default_rng(2303129)
    spec_k = create_world_spec("SOW-1", 2303129, 0.01)
    gens_k = [(float(np.exp(rng_k.uniform(-0.22, 0.22))), float(rng_k.uniform(-0.35, 0.35))) for _ in range(6)]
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
    ds_k = sample_with_state_step(spec_k, 180, 5, np.random.default_rng(2303130), state_step=step_kink)
    ds_k_ev = sample_with_state_step(spec_k, 120, 8, np.random.default_rng(2303131), state_step=step_kink)
    lc2_k = LC2()
    diag_k = lc2_k.fit(ds_k.batch)
    tr_i, sel_i, cert_i = lc2_k.splits_
    m_tr = lc2_k._measure_batch(ds_k.batch.slice_episodes(tr_i))
    m_ev = lc2_k._measure_batch(ds_k_ev.batch)
    a_tr, a_ev = ds_k.batch.actions[tr_i], ds_k_ev.batch.actions

    t_r1 = time.process_time()
    # Jointly refit chart theta + affine (g, d) + natural cubic spline residual on localized action 5
    lo, hi = np.quantile(m_tr, [0.005, 0.995])
    knots_c = _quantile_knots(m_tr.ravel(), lo, hi, 6)
    ref_k = float(np.median(m_tr))
    n_bc = len(knots_c) - 4
    basis_c = np.linalg.svd(np.eye(n_bc) - 1 / n_bc, full_matrices=False)[0][:, :-1]
    qc = n_bc - 1
    # Residual spline on centered z = h(m)
    z_init = m_tr - ref_k
    zlo, zhi = np.quantile(z_init, [0.02, 0.98])
    r_knots = _quantile_knots(z_init.ravel(), zlo, zhi, 4)
    n_rb = len(r_knots) - 4
    k_g = qc + 12 + n_rb
    d2_c = np.sqrt(1e-3 * m_tr.size) * (_second_diff(n_bc) @ basis_c)
    d2_r = np.sqrt(1e-3 * m_tr.size) * _second_diff(n_rb)
    regs_c, regs_r = n_bc - 2, n_rb - 2
    row, col = np.indices((m_tr.size, k_g))
    dat = np.arange(m_tr.size)
    rc1, cc1 = np.indices((regs_c, qc))
    rc2, cc2 = np.indices((regs_r, n_rb))
    rows = np.r_[row.ravel(), dat, rc1.ravel() + m_tr.size, rc2.ravel() + m_tr.size + regs_c]
    cols = np.r_[col.ravel(), k_g + dat // width, cc1.ravel(), qc + 12 + cc2.ravel()]
    sp_r1 = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m_tr.size + regs_c + regs_r, k_g + n_tr))

    def eval_r(z, c_spl):
        spl = BSpline(r_knots, c_spl, 3)
        dspl = spl.derivative()
        zc = np.clip(z, zlo, zhi)
        return spl(zc) + float(dspl(zlo)) * np.minimum(z - zlo, 0.0) + float(dspl(zhi)) * np.maximum(z - zhi, 0.0)

    def rollout_r1(z0, act, g, d, c_spl):
        z = np.empty((len(z0), act.shape[1] + 1))
        z[:, 0] = z0
        for t in range(act.shape[1]):
            idx = act[:, t]
            nxt = g[idx] * z[:, t] + d[idx]
            mask = idx == 5
            if np.any(mask):
                nxt[mask] += eval_r(z[mask, t], c_spl)
            z[:, t + 1] = nxt
        return z

    def res_r1(p):
        ch = CocycleChart(knots_c, basis_c @ p[:qc], ref_k, 1001)
        g = np.exp(p[qc:qc + 6])
        d = p[qc + 6:qc + 12]
        c_spl = p[qc + 12:k_g]
        z0 = p[k_g:]
        z = rollout_r1(z0, a_tr, g, d, c_spl)
        return np.r_[(ch.h_inv(z) - m_tr).ravel(), d2_c @ p[:qc], d2_r @ c_spl]

    p0_r1 = np.r_[np.zeros(qc), np.zeros(6), np.zeros(6), np.zeros(n_rb), z_init[:, 0]]
    sol_r1 = least_squares(res_r1, p0_r1, jac_sparsity=sp_r1, method="trf", x_scale="jac", max_nfev=80)
    ch_r1 = CocycleChart(knots_c, basis_c @ sol_r1.x[:qc], ref_k, 1001)
    g1, d1, c1 = np.exp(sol_r1.x[qc:qc + 6]), sol_r1.x[qc + 6:qc + 12], sol_r1.x[qc + 12:k_g]
    t_r1_cpu = time.process_time() - t_r1

    m_k5_lc2 = lc2_k.rollout_measurement(ds_k_ev.batch.obs[:, 0], a_ev[:, :5])
    m_k5_r1 = ch_r1.h_inv(rollout_r1(ch_r1.h(m_ev[:, 0]), a_ev[:, :5], g1, d1, c1)[:, -1])
    m_k8_lc2 = lc2_k.rollout_measurement(ds_k_ev.batch.obs[:, 0], a_ev[:, :8])
    m_k8_r1 = ch_r1.h_inv(rollout_r1(ch_r1.h(m_ev[:, 0]), a_ev[:, :8], g1, d1, c1)[:, -1])
    print(f"  Kink R1_joint cpu={t_r1_cpu:.2f}s (ok={sol_r1.success}) | "
          f"m-k5: LC2({diag_k.prediction_kind})={np.mean((m_k5_lc2-m_ev[:,5])**2)/np.var(m_ev[:,5]):.5f} vs R1_joint={np.mean((m_k5_r1-m_ev[:,5])**2)/np.var(m_ev[:,5]):.5f} | "
          f"m-k8: LC2={np.mean((m_k8_lc2-m_ev[:,8])**2)/np.var(m_ev[:,8]):.5f} vs R1_joint={np.mean((m_k8_r1-m_ev[:,8])**2)/np.var(m_ev[:,8]):.5f}")
    print(f"Check C CPU: {time.process_time()-t0:.2f}s\n")


if __name__ == "__main__":
    check_c1_and_c4()
    check_c5_and_r1_r2()
