"""Fast verification of Q8 R1 (Subgroup-Purified Spline), R2 (PSL(2,R)), and Q7 few-shot new action."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import BSpline

REPO = r"C:\Users\Home1\NOUS_MIXDOG_UNIFIED_001\repo"
sys.path.insert(0, REPO)

from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec
from mixdog_phase1_single_tool_002.core.lc_jepa import CocycleChart, _quantile_knots, _second_diff, latent_trajectories
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import sample_with_state_step
from mixdog_phase1_single_tool_003.core.lc2 import LC2, _initial_chart


def fit_psl2_on_measurements(m, actions, n_actions, n_rho_int=6, penalty=1e-3, max_nfev=80):
    """Fit chart h + PSL(2,R) Mobius operators z' = (a*z + b)/(c*z + 1) with det = a - b*c > 0."""
    n, width = m.shape
    lo, hi = np.quantile(m, [0.005, 0.995])
    knots = _quantile_knots(m.ravel(), lo, hi, n_rho_int)
    ref = float(np.median(m))
    n_b = len(knots) - 4
    basis = np.linalg.svd(np.eye(n_b) - 1 / n_b, full_matrices=False)[0][:, :-1]
    q = n_b - 1
    d2 = np.sqrt(penalty * m.size) * (_second_diff(n_b) @ basis)

    # Parameterize det_a = exp(u_a) > 0, b_a, c_a -> alpha_a = det_a + b_a * c_a
    # Safe evaluation: clamp denominator away from 0 softly during optimization
    z0_init = (m[:, 0] - ref)
    p0 = np.r_[np.zeros(q), np.zeros(n_actions), np.zeros(n_actions), np.zeros(n_actions), z0_init]

    def unpack(p):
        ch = CocycleChart(knots, basis @ p[:q], ref, 1001)
        log_det = np.clip(p[q:q + n_actions], -2.0, 2.0)
        b = p[q + n_actions:q + 2 * n_actions]
        c = np.clip(p[q + 2 * n_actions:q + 3 * n_actions], -1.2, 1.2)
        a = np.exp(log_det) + b * c
        z0 = p[q + 3 * n_actions:]
        return ch, a, b, c, z0

    def rollout(z0, act, a, b, c):
        z = np.empty((len(z0), act.shape[1] + 1))
        z[:, 0] = z0
        for t in range(act.shape[1]):
            idx = act[:, t]
            den = c[idx] * z[:, t] + 1.0
            den = np.where(np.abs(den) < 0.05, np.where(den >= 0, 0.05, -0.05), den)
            z[:, t + 1] = np.clip((a[idx] * z[:, t] + b[idx]) / den, -50.0, 50.0)
        return z

    def res(p):
        ch, a, b, c, z0 = unpack(p)
        z = rollout(z0, actions, a, b, c)
        return np.r_[(ch.h_inv(z) - m).ravel(), d2 @ p[:q]]

    sol = least_squares(res, p0, method="trf", x_scale="jac", max_nfev=max_nfev)
    ch, a, b, c, _ = unpack(sol.x)
    return ch, a, b, c, rollout, bool(sol.success)


def test_psl2_fit():
    t0 = time.process_time()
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
    lc2_mob.fit(ds_mob.batch)
    tr_i, sel_i, cert_i = lc2_mob.splits_
    m_tr = lc2_mob._measure_batch(ds_mob.batch.slice_episodes(tr_i))
    a_tr = ds_mob.batch.actions[tr_i]
    m_ev = lc2_mob._measure_batch(ds_mob_ev.batch)
    a_ev = ds_mob_ev.batch.actions

    ch, a, b, c, rollout, ok = fit_psl2_on_measurements(m_tr, a_tr, 6, penalty=1e-3, max_nfev=80)
    # Score k5 NMSE in canonical u using affine gauge on train (or monotone rank? Use affine gauge!)
    z_tr = ch.h(m_tr).ravel()
    u_tr = ds_mob.canonical_u[tr_i].ravel()
    # Note: PSL(2,R) gauge is projective (3-param Mobius), so evaluate in m-space OR projective gauge!
    # Wait: evaluator can decode via monotone/isotonic or Mobius gauge, OR measure directly in m-space & u-space!
    z0_ev = ch.h(m_ev[:, 0])
    z_k5 = rollout(z0_ev, a_ev[:, :5], a, b, c)[:, -1]
    m_k5_psl = ch.h_inv(z_k5)
    m_k5_lc2 = lc2_mob.rollout_measurement(ds_mob_ev.batch.obs[:, 0], a_ev[:, :5])
    # Fit monotone cubic spline decoder m -> u on train (gauge-invariant, same for both!)
    from scipy.optimize import isotonic_regression
    from mixdog_phase1_single_tool_003.eval.lc2_eval import rank_decoder
    dec = rank_decoder(m_tr.ravel(), u_tr)
    u_k5 = ds_mob_ev.canonical_u[:, 5]
    nmse_lc2 = float(np.mean((dec(m_k5_lc2) - u_k5) ** 2) / np.var(u_k5))
    nmse_psl = float(np.mean((dec(m_k5_psl) - u_k5) ** 2) / np.var(u_k5))
    m_nmse_lc2 = float(np.mean((m_k5_lc2 - m_ev[:, 5]) ** 2) / np.var(m_ev[:, 5]))
    m_nmse_psl = float(np.mean((m_k5_psl - m_ev[:, 5]) ** 2) / np.var(m_ev[:, 5]))
    print(f"PSL(2,R) fit ok={ok}, cpu={time.process_time()-t0:.2f}s | "
          f"m-space k5 NMSE: LC2={m_nmse_lc2:.5f} vs PSL2={m_nmse_psl:.5f} | "
          f"rank-decoded u k5 NMSE: LC2={nmse_lc2:.5f} vs PSL2={nmse_psl:.5f}")


def test_r1_kink():
    t0 = time.process_time()
    rng = np.random.default_rng(2303109)
    spec_k = create_world_spec("SOW-1", 2303109, 0.01)
    gens_k = [(float(np.exp(rng.uniform(-0.22, 0.22))), float(rng.uniform(-0.35, 0.35))) for _ in range(6)]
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
    ds_tr = sample_with_state_step(spec_k, 180, 5, np.random.default_rng(2303112), state_step=step_kink)
    ds_ev = sample_with_state_step(spec_k, 120, 8, np.random.default_rng(2303113), state_step=step_kink)
    lc2 = LC2()
    diag = lc2.fit(ds_tr.batch)
    tr_i, sel_i, cert_i = lc2.splits_
    m_tr = lc2._measure_batch(ds_tr.batch.slice_episodes(tr_i))
    m_sel = lc2._measure_batch(ds_tr.batch.slice_episodes(sel_i))
    m_ev = lc2._measure_batch(ds_ev.batch)
    a_tr, a_sel, a_ev = ds_tr.batch.actions[tr_i], ds_tr.batch.actions[sel_i], ds_ev.batch.actions

    # Step 1: Per-action localization on m_sel using LC2's affine fit residuals
    # Fit base affine chart on m_tr (already in lc2.prediction_ or free)
    # Here check per-action 1-step residual in latent z of LC2's affine model
    f_aff = lc2.prediction_ if diag.prediction_kind == "affine" else lc2._fit(_initial_chart(m_tr, lc2.cfg, clipped=True), m_tr, a_tr, kind="selection", penalty=1e-3)
    z_sel = f_aff.chart.h(m_sel)
    per_act_mse = []
    for a in range(6):
        mask = a_sel == a
        pred = f_aff.slopes[a] * z_sel[:, :-1][mask] + f_aff.offsets[a]
        per_act_mse.append(float(np.mean((z_sel[:, 1:][mask] - pred) ** 2)))
    broken_a = int(np.argmax(per_act_mse))
    print(f"Kink per-action D_select 1-step MSE: {[round(x, 5) for x in per_act_mse]} -> localized broken action={broken_a} (true=5)")

    # Step 2: Fit R1 hybrid: affine on a != broken_a, natural linear-extrapolated cubic B-spline residual on broken_a
    # Using trajectory LS in measurement space!
    ch = f_aff.chart
    z_tr_meas = ch.h(m_tr)
    z_lo, z_hi = np.quantile(z_tr_meas, [0.02, 0.98])
    r_knots = _quantile_knots(z_tr_meas.ravel(), z_lo, z_hi, 4)
    n_rb = len(r_knots) - 4
    d2_r = np.sqrt(1e-3 * m_tr.size) * _second_diff(n_rb)

    def eval_r(z, c_spl):
        spl = BSpline(r_knots, c_spl, 3)
        dspl = spl.derivative()
        zc = np.clip(z, z_lo, z_hi)
        return (spl(zc)
                + float(dspl(z_lo)) * np.minimum(z - z_lo, 0.0)
                + float(dspl(z_hi)) * np.maximum(z - z_hi, 0.0))

    def rollout_r1(z0, act, g, d, c_spl):
        z = np.empty((len(z0), act.shape[1] + 1))
        z[:, 0] = z0
        for t in range(act.shape[1]):
            idx = act[:, t]
            nxt = g[idx] * z[:, t] + d[idx]
            mask = idx == broken_a
            if np.any(mask):
                nxt[mask] += eval_r(z[mask, t], c_spl)
            z[:, t + 1] = nxt
        return z

    p0 = np.r_[np.log(f_aff.slopes), f_aff.offsets, np.zeros(n_rb), f_aff.initial_states]
    def res_r1(p):
        g = np.exp(p[:6])
        d = p[6:12]
        c_spl = p[12:12 + n_rb]
        z0 = p[12 + n_rb:]
        z = rollout_r1(z0, a_tr, g, d, c_spl)
        return np.r_[(ch.h_inv(z) - m_tr).ravel(), d2_r @ c_spl]

    sol = least_squares(res_r1, p0, method="trf", x_scale="jac", max_nfev=60)
    g1, d1, c_spl1 = np.exp(sol.x[:6]), sol.x[6:12], sol.x[12:12 + n_rb]
    m_k5_lc2 = lc2.rollout_measurement(ds_ev.batch.obs[:, 0], a_ev[:, :5])
    m_k5_r1 = ch.h_inv(rollout_r1(ch.h(m_ev[:, 0]), a_ev[:, :5], g1, d1, c_spl1)[:, -1])
    m_k8_lc2 = lc2.rollout_measurement(ds_ev.batch.obs[:, 0], a_ev[:, :8])
    m_k8_r1 = ch.h_inv(rollout_r1(ch.h(m_ev[:, 0]), a_ev[:, :8], g1, d1, c_spl1)[:, -1])
    nmse5_lc2 = float(np.mean((m_k5_lc2 - m_ev[:, 5]) ** 2) / np.var(m_ev[:, 5]))
    nmse5_r1 = float(np.mean((m_k5_r1 - m_ev[:, 5]) ** 2) / np.var(m_ev[:, 5]))
    nmse8_lc2 = float(np.mean((m_k8_lc2 - m_ev[:, 8]) ** 2) / np.var(m_ev[:, 8]))
    nmse8_r1 = float(np.mean((m_k8_r1 - m_ev[:, 8]) ** 2) / np.var(m_ev[:, 8]))
    print(f"Kink R1 cpu={time.process_time()-t0:.2f}s | "
          f"m-space k5: LC2({diag.prediction_kind})={nmse5_lc2:.5f} vs R1={nmse5_r1:.5f} | "
          f"k8: LC2={nmse8_lc2:.5f} vs R1={nmse8_r1:.5f}")


if __name__ == "__main__":
    test_psl2_fit()
    test_r1_kink()
