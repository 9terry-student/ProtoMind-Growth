"""Reproducible forward-only (0 gradient steps) mathematical verification probes for docs/06 (DEH-CO-JEPA).

Uses strictly unused non-reporting seeds in 1100181-1100198 (with deterministic derived episode RNG offsets):
- 1100181 (world), 1100182 (episodes): adversary probe table on SOW-1
- 1100183 (world, ep RNG 1100183+100000): high-precision N1e C7 ratio (nu_st + eps * u)
- 1100184 (world), 1100185 (init echo RNG, ep RNG 1100184+100/800): high-noise echo-alignment probe (N-C3)
- 1100186-1100197 (12 dedicated worlds, ep RNG s+500000 / s+600000): 12-root SOW-1 kurtosis audit
- 1100198: vectorized 50,000-replicate Monte Carlo kurtosis exceedance audit (N_ep=108 and N_ep=60)

ZERO gradient steps. ZERO modifications to frozen Phase 1A files.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import torch

from mixdog_phase1_single_tool.eval.metrics import fit_oracle_obs_to_u_decoder
from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def _kurtosis_exact(z: np.ndarray, eps_var: float = 1e-6) -> float:
    zc = z - float(np.mean(z))
    var = float(np.mean(zc ** 2))
    m4 = float(np.mean(zc ** 4))
    return float(m4 / ((var + eps_var) ** 2))


def _fit_aff_plus_ops(
    z0: np.ndarray, a0: np.ndarray, z1: np.ndarray, n_actions: int = 6, a_min: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    slopes = np.ones(n_actions, dtype=np.float64)
    intercepts = np.zeros(n_actions, dtype=np.float64)
    for a in range(n_actions):
        m = a0 == a
        x, y = z0[m], z1[m]
        xm, ym = float(np.mean(x)), float(np.mean(y))
        vx = float(np.mean((x - xm) ** 2))
        sl = max(a_min, float(np.mean((x - xm) * (y - ym)) / vx)) if vx > 1e-30 else 1.0
        slopes[a] = sl
        intercepts[a] = ym - sl * xm
    return slopes, intercepts


def _eval_deh_min_over_scale(
    z_ep: np.ndarray,
    act_ep: np.ndarray,
    mu: float = 4.0,
    w2: float = 0.5,
    w3: float = 0.25,
    lam_k: float = 0.05,
    k_max: float = 6.5,
    eps_hinge: float = 1e-6,
    eps_var: float = 1e-6,
    a_min: float = 0.05,
    fixed_ops: Tuple[np.ndarray, np.ndarray] | None = None,
) -> Dict[str, Any]:
    """Exact Definition N0 DEH-CO-JEPA loss minimized over scale kappa >= 0 (with eps_var inside kurtosis!).

    Uses full 1-step, 2-step (w2=0.5), and 3-step (w3=0.25) episode segments, centered z (mean penalty = 0).
    """
    z_c = z_ep - float(np.mean(z_ep))
    z0_1 = z_c[:, :-1].reshape(-1)
    z1_1 = z_c[:, 1:].reshape(-1)
    a0_1 = act_ep.reshape(-1)

    if fixed_ops is None:
        slopes, intercepts = _fit_aff_plus_ops(z0_1, a0_1, z1_1, n_actions=6, a_min=a_min)
    else:
        slopes, intercepts = fixed_ops

    # 1-step
    p1 = slopes[a0_1] * z0_1 + intercepts[a0_1]
    e_act = float(np.mean((z1_1 - p1) ** 2))

    # 2-step
    z0_2 = z_c[:, :-2].reshape(-1)
    z2_2 = z_c[:, 2:].reshape(-1)
    a0_2 = act_ep[:, :-1].reshape(-1)
    a1_2 = act_ep[:, 1:].reshape(-1)
    p2 = slopes[a1_2] * (slopes[a0_2] * z0_2 + intercepts[a0_2]) + intercepts[a1_2]
    e_comp2 = float(np.mean((z2_2 - p2) ** 2))

    # 3-step
    z0_3 = z_c[:, :-3].reshape(-1)
    z3_3 = z_c[:, 3:].reshape(-1)
    a0_3 = act_ep[:, :-2].reshape(-1)
    a1_3 = act_ep[:, 1:-1].reshape(-1)
    a2_3 = act_ep[:, 2:].reshape(-1)
    p3 = (
        slopes[a2_3]
        * (slopes[a1_3] * (slopes[a0_3] * z0_3 + intercepts[a0_3]) + intercepts[a1_3])
        + intercepts[a2_3]
    )
    e_comp3 = float(np.mean((z3_3 - p3) ** 2))

    e_comp_tot = w2 * e_comp2 + w3 * e_comp3
    e_num = e_act + e_comp_tot

    # Action-blind 1D OLS residual E_null
    z0_m = z0_1 - float(np.mean(z0_1))
    z1_m = z1_1 - float(np.mean(z1_1))
    v0 = float(np.mean(z0_m ** 2))
    sn = float(np.mean(z0_m * z1_m) / v0) if v0 > 1e-30 else 0.0
    e_null = float(np.mean((z1_m - sn * z0_m) ** 2))

    # State-blind action-conditional residual E_no_state
    e_nost = sum(
        float(np.sum((z1_1[a0_1 == a] - float(np.mean(z1_1[a0_1 == a]))) ** 2))
        for a in range(6)
        if np.any(a0_1 == a)
    ) / float(z1_1.size)

    z_all = z_c.reshape(-1)
    z_all_var = float(np.mean(z_all ** 2))
    z_all_m4 = float(np.mean(z_all ** 4))
    kurt_at_scale1 = float(z_all_m4 / ((z_all_var + eps_var) ** 2))

    # Exact evaluation of full Definition N0 objective over kappa >= 0 (including eps_var inside kurtosis!)
    kappas = np.concatenate([[0.0], np.geomspace(1e-9, 1e5, 6000)])
    # Also include analytic critical points for both hinges and kurtosis activation threshold
    extra = []
    for ed in (e_null, e_nost):
        if ed > 1e-28:
            c = e_num / ed
            y_star = mu / (mu + c)
            if y_star ** 2 > eps_hinge:
                extra.append(math.sqrt((y_star ** 2 - eps_hinge) / ed))
            extra.append(math.sqrt(max(0.0, 1.0 - eps_hinge) / ed))
    if z_all_var > 1e-28:
        k4_inf = z_all_m4 / (z_all_var ** 2)
        if k4_inf > k_max:
            denom = math.sqrt(k4_inf / k_max) - 1.0
            if denom > 1e-18:
                k_crit = math.sqrt(eps_var / (z_all_var * denom))
                extra.extend([k_crit * 0.99, k_crit, k_crit * 1.01])
    if extra:
        kappas = np.concatenate([kappas, np.asarray(extra, dtype=np.float64)])

    k2 = kappas ** 2
    h1 = np.maximum(0.0, 1.0 - np.sqrt(k2 * e_null + eps_hinge)) ** 2
    h2 = np.maximum(0.0, 1.0 - np.sqrt(k2 * e_nost + eps_hinge)) ** 2
    k4_kap = (k2 ** 2 * z_all_m4) / ((k2 * z_all_var + eps_var) ** 2)
    k_pen = lam_k * np.maximum(0.0, k4_kap - k_max) ** 2
    vals = k2 * e_num + mu * (h1 + h2) + k_pen
    best_idx = int(np.argmin(vals))

    # Also evaluate exact Definition N0 objective at fixed scale kappa = 1.0
    h1_1 = max(0.0, 1.0 - math.sqrt(e_null + eps_hinge)) ** 2
    h2_1 = max(0.0, 1.0 - math.sqrt(e_nost + eps_hinge)) ** 2
    k_pen_1 = lam_k * (max(0.0, kurt_at_scale1 - k_max) ** 2)
    deh_at_scale1 = float(e_num + mu * (h1_1 + h2_1) + k_pen_1)

    return {
        "deh_min_over_scale": float(vals[best_idx]),
        "deh_at_scale1": deh_at_scale1,
        "opt_kappa": float(kappas[best_idx]),
        "kurt_at_opt_kappa": float(k4_kap[best_idx]),
        "kurt_at_scale1": kurt_at_scale1,
        "e_act": e_act,
        "e_comp2": e_comp2,
        "e_comp3": e_comp3,
        "e_null": e_null,
        "e_no_state": e_nost,
        "r_1step_null": float(e_act / e_null) if e_null > 1e-28 else None,
        "r_tot_min_denom": float(e_num / min(e_null, e_nost)) if min(e_null, e_nost) > 1e-28 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible DEH-CO-JEPA mathematical probes (0 grad steps)")
    parser.add_argument(
        "--out",
        type=str,
        default="mixdog_phase1_single_tool/results/p1st001_deh_math_probes_nonreporting.json",
    )
    args = parser.parse_args()
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    # 1. Adversary probe table on SOW-1 (world seed 1100181, episode RNG seed 1100182 — distinct!)
    spec1 = create_world_spec("SOW-1", seed=1100181, obs_noise_std=0.01)
    ds1 = sample_episodes(spec1, n_episodes=180, horizon=5, rng=np.random.default_rng(1100182))
    # Fit oracle x->u decoder on ds1 (evaluator probe for realistic latent noise floor at sigma=0.01)
    fmap01, w01, um01, _ = fit_oracle_obs_to_u_decoder(ds1)
    u_hat_01 = (fmap01.transform(ds1.batch.obs.reshape(-1, 10)) @ w01 + um01).reshape(ds1.canonical_u.shape)
    oracle_noise_sd_01 = float(np.std(u_hat_01 - ds1.canonical_u))

    u = ds1.canonical_u
    nu0 = ds1.nuisance[..., 0]
    nu1 = ds1.nuisance[..., 1]
    rad = np.sqrt(nu0 ** 2 + nu1 ** 2)
    nu2 = ds1.nuisance[..., 2]
    nu3 = ds1.nuisance[..., 3]
    ec0 = ds1.echo[..., 0]
    acts = ds1.batch.actions

    t_gold = math.sqrt((math.sqrt(5.0) - 1.0) / 2.0)
    nu2_n = nu2 / float(np.std(nu2))
    ec0_n = ec0 / float(np.std(ec0))

    spike_t1 = np.zeros_like(u)
    spike_t1[0, 1] = 100.0

    adv_cases = {
        "TRUE_u_clean": u,
        "TRUE_u_oracle_obs_sig001": u_hat_01,
        "M1_constant_collapse": np.full_like(u, 3.14),
        "M1b_subclamp_1e-8": 1.0 + 1e-8 * u,
        "M2a_static_nu2": nu2,
        "M2b_osc_radius": rad,
        "M2c_osc_nu0": nu0,
        "M2d_ar1_nu3": nu3,
        "M2e_nu2_plus_1e-2_u": nu2 + 1e-2 * u,
        "M2f_nu2_plus_1e-3_u": nu2 + 1e-3 * u,
        "M3_single_spike_t1": spike_t1,
        "M4_pure_echo": ec0,
        "M5_golden_mix_nu2_echo": nu2_n + t_gold * ec0_n,
        "M6_exp_warp_exp2u": np.exp(2.0 * u),
        "M6b_cubic_warp_u3": u + 2.0 * (u ** 3),
        "M7_tanh_flattened": np.tanh(u),
    }
    adversary_table = {k: _eval_deh_min_over_scale(z, acts) for k, z in adv_cases.items()}

    # 2. High-precision N1e (C7 nu_st + eps*u) leading-order ratio verification on seed 1100183 (10,000 episodes)
    spec_big = create_world_spec("SOW-1", seed=1100183, obs_noise_std=0.0)
    ds_big = sample_episodes(spec_big, n_episodes=10000, horizon=5, rng=np.random.default_rng(1100183 + 100000))
    u_b = ds_big.canonical_u
    nu2_b = ds_big.nuisance[..., 2]
    acts_b = ds_big.batch.actions
    u0_b = u_b[:, :-1].reshape(-1)
    u1_b = u_b[:, 1:].reshape(-1)
    a0_b = acts_b.reshape(-1)
    du_b = u1_b - u0_b
    assert spec_big.generators is not None
    gammas = np.array([g for g, _ in spec_big.generators], dtype=np.float64)
    # Sample-exact leading-order ratio: sum_a P_hat(a) (gamma_a - 1)^2 Var(u0 | a) / Var(u1 - u0)
    num_sample_exact = sum(
        float(np.mean(a0_b == a)) * ((float(gammas[a]) - 1.0) ** 2) * float(np.var(u0_b[a0_b == a]))
        for a in range(6)
    )
    e_gm1_sq = float(np.mean((gammas - 1.0) ** 2))
    var_u0 = float(np.var(u0_b))
    var_du = float(np.var(du_b))
    sample_exact_leading_1step_ratio = float(num_sample_exact / var_du)

    c7_eps_sweep = {}
    for eps_val in (1e-3, 1e-2, 1e-1):
        res_e = _eval_deh_min_over_scale(nu2_b + eps_val * u_b, acts_b)
        c7_eps_sweep[f"eps_{eps_val:g}"] = {
            "r_1step_null": res_e["r_1step_null"],
            "r_tot_min_denom": res_e["r_tot_min_denom"],
            "deh_min_over_scale": res_e["deh_min_over_scale"],
        }

    # 3. High-noise echo-alignment bias check (Counterexample N-C3) at sigma=0.01 and sigma=0.08 on seed 1100184
    nc3_results = {}
    for sig in (0.01, 0.08):
        sp_n = create_world_spec("SOW-1", seed=1100184, obs_noise_std=sig)
        ds_n = sample_episodes(sp_n, n_episodes=500, horizon=5, rng=np.random.default_rng(1100184 + int(sig * 10000)))
        fm, wm, um, _ = fit_oracle_obs_to_u_decoder(ds_n)
        u_hat = (fm.transform(ds_n.batch.obs.reshape(-1, 10)) @ wm + um).reshape(ds_n.canonical_u.shape)
        assert sp_n.generators is not None
        deltas = np.array([d for _, d in sp_n.generators], dtype=np.float64)
        e_delta = np.zeros_like(u_hat)
        e_delta[:, 1:] = deltas[ds_n.batch.actions]
        e_delta[:, 0] = deltas[np.random.default_rng(1100185).integers(0, 6, size=ds_n.batch.n_episodes)]
        res_clean_hat = _eval_deh_min_over_scale(u_hat, ds_n.batch.actions)
        res_contam_01 = _eval_deh_min_over_scale(u_hat + 0.1 * e_delta, ds_n.batch.actions)
        nc3_results[f"sigma_{sig:.2f}"] = {
            "oracle_latent_noise_sd": float(np.std(u_hat - ds_n.canonical_u)),
            "clean_oracle_u_hat": {
                "deh_min": res_clean_hat["deh_min_over_scale"],
                "r_tot": res_clean_hat["r_tot_min_denom"],
            },
            "echo_contaminated_alpha_0.1": {
                "deh_min": res_contam_01["deh_min_over_scale"],
                "r_tot": res_contam_01["r_tot_min_denom"],
            },
            "contamination_lowers_loss": bool(
                res_contam_01["deh_min_over_scale"] < res_clean_hat["deh_min_over_scale"]
            ),
        }

    # 4. True canonical u kurtosis distribution on 12 dedicated unused seeds (1100186-1100197) + 50k MC (seed 1100198)
    kurt_seeds = list(range(1100186, 1100198))
    kurt_108 = []
    kurt_60 = []
    for s in kurt_seeds:
        sp_k = create_world_spec("SOW-1", seed=s, obs_noise_std=0.01)
        d108 = sample_episodes(sp_k, n_episodes=108, horizon=5, rng=np.random.default_rng(s + 500000))
        d60 = sample_episodes(sp_k, n_episodes=60, horizon=5, rng=np.random.default_rng(s + 600000))
        kurt_108.append(_kurtosis_exact(d108.canonical_u.reshape(-1), eps_var=1e-6))
        kurt_60.append(_kurtosis_exact(d60.canonical_u.reshape(-1), eps_var=1e-6))

    # Vectorized Monte Carlo (50,000 replicates per N_ep) of exact SOW-1 canonical u trajectory kurtosis
    mc_rng = np.random.default_rng(1100198)
    mc_gens_g = np.array([1.0, 1.0, 1.0, 1.25, 0.8, 1.25], dtype=np.float64)
    mc_gens_d = np.array([0.0, 0.35, -0.35, 0.0, 0.0, 0.35], dtype=np.float64)

    def _mc_kurt_exceed_rate(n_ep: int, n_reps: int = 50000, k_max: float = 6.5) -> Dict[str, float]:
        exceed = 0
        chunk = 2500
        for start in range(0, n_reps, chunk):
            b = min(chunk, n_reps - start)
            u_mc = np.empty((b, n_ep, 6), dtype=np.float64)
            u_mc[:, :, 0] = mc_rng.uniform(-0.65, 0.65, size=(b, n_ep))
            acts_mc = mc_rng.integers(0, 6, size=(b, n_ep, 5))
            for t in range(5):
                at = acts_mc[:, :, t]
                u_mc[:, :, t + 1] = mc_gens_g[at] * u_mc[:, :, t] + mc_gens_d[at]
            flat = u_mc.reshape(b, -1)
            zc = flat - np.mean(flat, axis=1, keepdims=True)
            v = np.mean(zc ** 2, axis=1)
            m4 = np.mean(zc ** 4, axis=1)
            k4 = m4 / ((v + 1e-6) ** 2)
            exceed += int(np.sum(k4 > k_max))
        p_root = exceed / float(n_reps)
        p_any24 = 1.0 - ((1.0 - p_root) ** 24)
        se_root = math.sqrt(p_root * (1.0 - p_root) / float(n_reps))
        return {
            "n_reps": n_reps,
            "per_root_exceed_rate": p_root,
            "per_root_se": se_root,
            "any_of_24_roots_exceed_prob": p_any24,
        }

    kurt_mc = {
        "seed": 1100198,
        "n_ep_108": _mc_kurt_exceed_rate(108, n_reps=50000),
        "n_ep_60": _mc_kurt_exceed_rate(60, n_reps=50000),
    }

    wall_s = time.perf_counter() - t_wall0
    cpu_s = time.process_time() - t_cpu0
    payload = {
        "study": "NOUS-JEPA-PHASE1-SINGLE-TOOL-001",
        "study_code": "P1ST-001",
        "artifact_type": "NON_REPORTING_DEH_MATH_PROBES",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "executed_gradient_steps": 0,
        "wall_seconds": round(wall_s, 3),
        "cpu_seconds": round(cpu_s, 3),
        "cpu_hours": round(cpu_s / 3600.0, 6),
        "seeds_used": list(range(1100181, 1100199)),
        "oracle_noise_sd_sigma001": oracle_noise_sd_01,
        "adversary_table": adversary_table,
        "n1e_c7_verification": {
            "seed": 1100183,
            "n_episodes": 10000,
            "E_gamma_minus_1_sq": e_gm1_sq,
            "var_u0": var_u0,
            "var_du": var_du,
            "sample_exact_leading_1step_ratio": sample_exact_leading_1step_ratio,
            "eps_sweep": c7_eps_sweep,
        },
        "nc3_high_noise_echo_bias": nc3_results,
        "kurtosis_audit": {
            "seeds": kurt_seeds,
            "n_ep_108": {
                "min": float(min(kurt_108)),
                "median": float(np.median(kurt_108)),
                "max": float(max(kurt_108)),
                "exceed_6.5_count": int(sum(1 for k in kurt_108 if k > 6.5)),
            },
            "n_ep_60": {
                "min": float(min(kurt_60)),
                "median": float(np.median(kurt_60)),
                "max": float(max(kurt_60)),
                "exceed_6.5_count": int(sum(1 for k in kurt_60 if k > 6.5)),
            },
            "monte_carlo": kurt_mc,
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "out": str(out_path),
                "cpu_hours": payload["cpu_hours"],
                "oracle_noise_sd_sigma001": round(oracle_noise_sd_01, 5),
                "adversary_summary": {
                    k: (round(v["deh_min_over_scale"], 5), round(v["kurt_at_opt_kappa"], 2), round(v["opt_kappa"], 3))
                    for k, v in adversary_table.items()
                },
                "n1e_c7": payload["n1e_c7_verification"],
                "nc3_echo_bias": nc3_results,
                "kurtosis_audit": payload["kurtosis_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
