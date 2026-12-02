"""Non-gradient mechanism diagnostics for Phase 1A H8 (SOW-3) and H10 (sigma=0.08).

Uses strictly UNUSED non-reporting seeds in 1100100-1100199:
- H8 (SOW-3 atanh) mechanism diagnostics: 1100121-1100136 (N=16)
- H10 (SOW-1 sigma=0.08) mechanism diagnostics: 1100151-1100166 (N=16)
- Neural G-MIXDOG-05 legacy loss counterexample probes (forward-only, 0 grad steps): 1100181-1100185

ZERO gradient steps. ZERO modifications to frozen Phase 1A code or DEV results.
Distinguishes post-hoc mechanism diagnosis from confirmatory hypothesis testing.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from scipy.stats import spearmanr

from mixdog_phase1_single_tool.core.co_jepa_acor import (
    COJEPALearner,
    _extract_transitions,
    _split_psd_subspaces,
    parallel_sum_psd,
)
from mixdog_phase1_single_tool.eval.baselines_nongrad import DirectKernelPredictor
from mixdog_phase1_single_tool.eval.metrics import (
    coordinate_alignment,
    eval_direct_rollout_nmse,
    eval_fixed_state_nuisance_invariance,
    eval_latent_rollout_nmse,
    fit_affine_gauge_z_to_u,
    fit_oracle_obs_to_u_decoder,
    slope_recovery_mae,
)
from mixdog_phase1_single_tool.eval.scalar_worlds import (
    BASE_GENERATORS,
    WorldDataset,
    WorldSpec,
    _u_to_raw_s,
    create_world_spec,
    render_observation,
    sample_episodes,
)


LEARNER_FIXED_SEED = 1100501
H8_DIAG_SEEDS = list(range(1100121, 1100137))   # 16 unused non-reporting seeds
H10_DIAG_SEEDS = list(range(1100151, 1100167))  # 16 unused non-reporting seeds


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


def _boot_summary(values: Sequence[float], seed: int = 20261202) -> Dict[str, Any]:
    arr = np.asarray([float(v) if v is not None else float("nan") for v in values], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": None, "median": None, "std": None, "ci_lo": None, "ci_hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(2000, arr.size))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "n": int(arr.size),
    }


def _zero_nuisance_dataset(spec: WorldSpec, ds: WorldDataset, rng: np.random.Generator) -> WorldDataset:
    """Renders identical raw_s trajectories with nu=0 and echo=0 (isolates ambient RBF distance effect)."""
    zero_nu = np.zeros_like(ds.nuisance)
    zero_echo = np.zeros_like(ds.echo)
    obs = render_observation(spec, ds.raw_s, zero_nu, zero_echo, rng, noise_std_override=spec.obs_noise_std)
    from mixdog_phase1_single_tool.core.types import EpisodeBatch

    return WorldDataset(
        batch=EpisodeBatch(obs=obs, actions=ds.batch.actions.copy(), n_actions=spec.n_actions),
        raw_s=ds.raw_s.copy(),
        canonical_u=ds.canonical_u.copy(),
        nuisance=zero_nu,
        echo=zero_echo,
    )


def _bin_stats(u_true: np.ndarray, u_hat: np.ndarray, abs_s: np.ndarray) -> Dict[str, Dict[str, Any]]:
    """Boundary-stratified representation error and local slope d(u_hat)/du."""
    bins = {
        "interior_abs_s_le_0.60": abs_s <= 0.60,
        "mid_abs_s_0.60_0.85": (abs_s > 0.60) & (abs_s <= 0.85),
        "boundary_abs_s_gt_0.85": abs_s > 0.85,
    }
    out: Dict[str, Dict[str, Any]] = {}
    for name, mask in bins.items():
        n = int(np.sum(mask))
        if n < 8:
            out[name] = {"n": n, "rmse": float("nan"), "local_slope": float("nan"), "mean_abs_err": float("nan")}
            continue
        ut = u_true[mask]
        uh = u_hat[mask]
        err = uh - ut
        # Signed local slope of u_hat vs u_true within positive/negative tails pooled by |u|
        ut_c = ut - np.mean(ut)
        uh_c = uh - np.mean(uh)
        vt = float(np.mean(ut_c ** 2))
        local_slope = float(np.mean(ut_c * uh_c) / vt) if vt > 1e-10 else float("nan")
        # Also ratio of magnitudes E[|uh|] / E[|ut|] for boundary flattening vs inflation
        mag_ratio = float(np.mean(np.abs(uh)) / max(float(np.mean(np.abs(ut))), 1e-10))
        out[name] = {
            "n": n,
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mean_abs_err": float(np.mean(np.abs(err))),
            "local_slope": local_slope,
            "mag_ratio": mag_ratio,
        }
    return out


def _per_action_slope_errors(model: COJEPALearner, spec: WorldSpec) -> Dict[str, float]:
    """Maps learned slopes back to canonical BASE_GENERATORS order for signed bias analysis."""
    assert spec.action_perm is not None and spec.generators is not None
    # BASE_GENERATORS: 0=(1,0), 1=(1,0.35), 2=(1,-0.35), 3=(1.25,0), 4=(0.8,0), 5=(1.25,0.35)
    names = ["id_1.0", "shift_p_1.0", "shift_m_1.0", "scale_up_1.25", "scale_dn_0.80", "comb_1.25"]
    signed: Dict[str, float] = {}
    for obs_a in range(spec.n_actions):
        canon_idx = int(spec.action_perm[obs_a])
        gamma_true = BASE_GENERATORS[canon_idx][0]
        signed[names[canon_idx]] = float(model.operators_[obs_a].a - gamma_true)
    return signed


def _stage2_monotonicity(model: COJEPALearner, x_eval: np.ndarray) -> Dict[str, float]:
    """Checks whether Stage-2 1D chart z^(2)(z^(1)) is monotonic over observed support."""
    assert model.feature_map_ is not None and model.w_ is not None
    z1 = model.feature_map_.transform(x_eval) @ model.w_
    if not model.use_stage2_ or model.chart_basis_ is None or model.w_stage2_ is None:
        return {"used_stage2": 0.0, "spearman_abs": 1.0, "sign_inversion_frac": 0.0}
    z2 = model.chart_basis_.transform(z1) @ model.w_stage2_
    sp = abs(float(spearmanr(z1, z2).statistic))
    order = np.argsort(z1)
    dz2 = np.diff(z2[order])
    overall_sign = 1.0 if np.corrcoef(z1, z2)[0, 1] >= 0 else -1.0
    inv_frac = float(np.mean((overall_sign * dz2) < -1e-9))
    return {"used_stage2": 1.0, "spearman_abs": sp, "sign_inversion_frac": inv_frac}


def _inspect_schur_and_noise(
    model: COJEPALearner,
    spec: WorldSpec,
    train_ds: WorldDataset,
    test_ds: WorldDataset,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Read-only inspection of S_cp spectrum, Schur nullspace decomposition, and noise sensitivity."""
    assert model.feature_map_ is not None and model.w_ is not None and model.train_ep_indices_ is not None
    ep_tr = train_ds.batch.slice_episodes(model.train_ep_indices_)
    x0_tr, a_tr, x1_tr = _extract_transitions(ep_tr)
    psi0 = model.feature_map_.transform(x0_tr)
    psi1 = model.feature_map_.transform(x1_tr)
    n_tr, p = psi0.shape

    s_no_state = np.zeros((p, p), dtype=np.float64)
    for a in range(spec.n_actions):
        mask = a_tr == a
        p1a = psi1[mask]
        p1a_c = p1a - np.mean(p1a, axis=0, keepdims=True)
        s_no_state += p1a_c.T @ p1a_c
    s_no_state = 0.5 * (s_no_state + s_no_state.T) / float(n_tr)

    p0_c = psi0 - np.mean(psi0, axis=0, keepdims=True)
    p1_c = psi1 - np.mean(psi1, axis=0, keepdims=True)
    w_null, _, _, _ = np.linalg.lstsq(p0_c, p1_c, rcond=1e-7)
    r_null = p1_c - p0_c @ w_null
    s_null = 0.5 * ((r_null.T @ r_null) + (r_null.T @ r_null).T) / float(n_tr)

    s_cp = parallel_sum_psd(s_null, s_no_state, rel_tol=1e-6)
    vals_cp, u_plus, u_zero = _split_psd_subspaces(s_cp, rel_tol=model.cp_rel_tol)
    all_eigs = np.linalg.eigvalsh(0.5 * (s_cp + s_cp.T))

    w = model.w_
    w_plus_proj = u_plus @ (u_plus.T @ w) if u_plus.shape[1] > 0 else np.zeros_like(w)
    w_zero_proj = u_zero @ (u_zero.T @ w) if u_zero.shape[1] > 0 else np.zeros_like(w)
    norm_w = float(np.linalg.norm(w))
    norm_w_zero = float(np.linalg.norm(w_zero_proj))

    # Direct observation-noise variance in standardized latent z on clean vs noisy copies of test states
    x_clean = render_observation(
        spec, test_ds.raw_s, test_ds.nuisance, test_ds.echo, rng, noise_std_override=0.0
    ).reshape(-1, spec.obs_dim)
    x_noisy = render_observation(
        spec, test_ds.raw_s, test_ds.nuisance, test_ds.echo, rng, noise_std_override=spec.obs_noise_std
    ).reshape(-1, spec.obs_dim)
    z_clean = model.encode(x_clean)
    z_noisy = model.encode(x_noisy)
    z_noise_std = float(np.std(z_noisy - z_clean))
    z_signal_std = float(np.std(z_clean))

    # Stage-1 only alignment vs final (post Stage-2) alignment
    z1_te = model.feature_map_.transform(test_ds.batch.obs.reshape(-1, spec.obs_dim)) @ model.w_
    u_te = test_ds.canonical_u.reshape(-1)
    z_final_te = model.encode(test_ds.batch.obs.reshape(-1, spec.obs_dim))
    s1_corr = coordinate_alignment(z1_te, u_te)["abs_corr"]
    final_corr = coordinate_alignment(z_final_te, u_te)["abs_corr"]
    final_spearman = abs(float(spearmanr(z_final_te, u_te).statistic))

    # Measure curvature / convexity distortion of z_final vs u on clean points (poly degree-3 R^2 minus linear R^2)
    u_c = (u_te - np.mean(u_te)) / max(float(np.std(u_te)), 1e-10)
    zf_c = (z_final_te - np.mean(z_final_te)) / max(float(np.std(z_final_te)), 1e-10)
    poly_design = np.column_stack([u_c, u_c ** 2, u_c ** 3])
    coef, _, _, _ = np.linalg.lstsq(poly_design, zf_c, rcond=None)
    r2_lin = float(np.corrcoef(u_c, zf_c)[0, 1] ** 2)
    r2_poly3 = float(1.0 - np.mean((zf_c - poly_design @ coef) ** 2))
    nonlin_gap = max(0.0, r2_poly3 - r2_lin)

    return {
        "feature_dim_p": int(p),
        "r_plus": int(vals_cp.size),
        "nullspace_dim": int(u_zero.shape[1]),
        "scp_max_eig": float(np.max(all_eigs)) if all_eigs.size else 0.0,
        "scp_min_pos_eig": float(np.min(vals_cp)) if vals_cp.size else 0.0,
        "scp_cond_active": float(vals_cp[0] / vals_cp[-1]) if vals_cp.size else float("nan"),
        "w_norm": norm_w,
        "w_zero_frac": float(norm_w_zero / max(norm_w, 1e-12)),
        "z_noise_std": z_noise_std,
        "z_noise_to_signal": float(z_noise_std / max(z_signal_std, 1e-10)),
        "s1_abs_corr": float(s1_corr),
        "final_abs_corr": float(final_corr),
        "final_spearman_abs": float(final_spearman),
        "nonlin_r2_gap_poly3": float(nonlin_gap),
        "used_stage2": bool(model.use_stage2_),
        "selected_reg": float(model.diagnostics_.selected_reg) if model.diagnostics_ else float("nan"),
        "selected_start": str(model.diagnostics_.selected_start) if model.diagnostics_ else "",
    }


def run_h8_diagnostics() -> Dict[str, Any]:
    """Tests 4 competing mechanism hypotheses for H8 (SOW-3 atanh slope_mae > 0.08)."""
    conditions = [
        ("A1_baseline_sig001", 0.01, True, False, 48, 40),
        ("A1b_stage1_only_sig001", 0.01, False, False, 48, 40),
        ("A2_noiseless_sig000", 0.00, True, False, 48, 40),
        ("A3_no_nuisance_sig001", 0.01, True, True, 48, 40),
        ("A3b_no_nuisance_sig000", 0.00, True, True, 48, 40),
        ("A4_rich_rkhs_sig001", 0.01, True, False, 96, 64),
    ]
    per_cond_rows: Dict[str, List[Dict[str, Any]]] = {c[0]: [] for c in conditions}

    for seed in H8_DIAG_SEEDS:
        for cname, sig, use_s2, zero_nu, n_land, max_pca in conditions:
            spec = create_world_spec("SOW-3", seed=seed, obs_noise_std=sig)
            rng = np.random.default_rng(seed + 100000)
            tr = sample_episodes(spec, n_episodes=180, horizon=5, rng=rng)
            te = sample_episodes(spec, n_episodes=80, horizon=8, rng=rng)
            if zero_nu:
                tr = _zero_nuisance_dataset(spec, tr, np.random.default_rng(seed + 710000))
                te = _zero_nuisance_dataset(spec, te, np.random.default_rng(seed + 720000))

            co = COJEPALearner(
                mode="co_jepa",
                n_landmarks=n_land,
                max_pca_dim=max_pca,
                enable_stage2=use_s2,
                seed=LEARNER_FIXED_SEED,
            )
            diag = co.fit(tr.batch)
            x_tr = tr.batch.obs.reshape(-1, 10)
            u_tr = tr.canonical_u.reshape(-1)
            x_te = te.batch.obs.reshape(-1, 10)
            u_te = te.canonical_u.reshape(-1)
            abs_s_te = np.abs(te.raw_s.reshape(-1))

            if diag.status == "UNAVAILABLE":
                per_cond_rows[cname].append({"seed": seed, "status": "UNAVAILABLE"})
                continue

            z_tr = co.encode(x_tr)
            z_te = co.encode(x_te)
            c1, c0 = fit_affine_gauge_z_to_u(z_tr, u_tr)
            u_hat_te = c1 * z_te + c0
            align = coordinate_alignment(z_te, u_te)
            smae = slope_recovery_mae(co, spec)
            per_act = _per_action_slope_errors(co, spec)
            bins = _bin_stats(u_te, u_hat_te, abs_s_te)
            s2_mono = _stage2_monotonicity(co, x_te)
            roll5 = eval_latent_rollout_nmse(co.rollout_latent, c1, c0, te, 5)

            assert spec.generators is not None
            scale_ratios = [
                co.operators_[a].a / spec.generators[a][0]
                for a in range(spec.n_actions)
                if abs(spec.generators[a][0] - 1.0) > 1e-3
            ]
            per_cond_rows[cname].append(
                {
                    "seed": seed,
                    "status": diag.status,
                    "used_stage2": bool(co.use_stage2_),
                    "selected_reg": float(diag.selected_reg),
                    "abs_corr": align["abs_corr"],
                    "spearman_abs": abs(float(spearmanr(z_te, u_te).statistic)),
                    "slope_mae": smae,
                    "mean_scale_ratio": float(np.mean(scale_ratios)),
                    "rollout_k5": roll5,
                    "per_action_signed_slope_err": per_act,
                    "bins": bins,
                    "stage2_mono": s2_mono,
                }
            )

    summary: Dict[str, Any] = {}
    for cname, rows in per_cond_rows.items():
        valid = [r for r in rows if r.get("status") != "UNAVAILABLE"]
        summary[cname] = {
            "n_valid": len(valid),
            "approved_rate": float(np.mean([1.0 if r["status"] == "APPROVED" else 0.0 for r in valid])) if valid else 0.0,
            "used_stage2_rate": float(np.mean([1.0 if r["used_stage2"] else 0.0 for r in valid])) if valid else 0.0,
            "abs_corr": _boot_summary([r["abs_corr"] for r in valid]),
            "spearman_abs": _boot_summary([r["spearman_abs"] for r in valid]),
            "slope_mae": _boot_summary([r["slope_mae"] for r in valid]),
            "mean_scale_ratio": _boot_summary([r["mean_scale_ratio"] for r in valid]),
            "rollout_k5": _boot_summary([r["rollout_k5"] for r in valid]),
            "per_action_signed_slope_err": {
                k: _boot_summary([r["per_action_signed_slope_err"][k] for r in valid])
                for k in ["id_1.0", "shift_p_1.0", "shift_m_1.0", "scale_up_1.25", "scale_dn_0.80", "comb_1.25"]
            },
            "bins": {
                bname: {
                    "rmse": _boot_summary([r["bins"][bname]["rmse"] for r in valid]),
                    "local_slope": _boot_summary([r["bins"][bname]["local_slope"] for r in valid]),
                    "mag_ratio": _boot_summary([r["bins"][bname]["mag_ratio"] for r in valid]),
                }
                for bname in ["interior_abs_s_le_0.60", "mid_abs_s_0.60_0.85", "boundary_abs_s_gt_0.85"]
            },
            "stage2_sign_inv_frac": _boot_summary([r["stage2_mono"]["sign_inversion_frac"] for r in valid]),
        }
    return {"seeds": H8_DIAG_SEEDS, "summary": summary, "raw": per_cond_rows}


def run_h10_diagnostics() -> Dict[str, Any]:
    """Tests 4 competing mechanism hypotheses for H10 (SOW-1 sigma=0.08 outlier instability)."""
    conditions = [
        ("B1_baseline_sig008", 0.08, True, 1e-3, (1e-4, 1e-3, 1e-2)),
        ("B2_no_stage2_sig008", 0.08, False, 1e-3, (1e-4, 1e-3, 1e-2)),
        ("B3_higher_cptol_0.02_sig008", 0.08, True, 2e-2, (1e-4, 1e-3, 1e-2)),
        ("B4_higher_cptol_no_s2_sig008", 0.08, False, 2e-2, (1e-4, 1e-3, 1e-2)),
        ("B5_stronger_reg_sig008", 0.08, True, 1e-3, (1e-2, 5e-2, 1e-1)),
        ("B6_ref_low_noise_sig001", 0.01, True, 1e-3, (1e-4, 1e-3, 1e-2)),
    ]
    per_cond_rows: Dict[str, List[Dict[str, Any]]] = {c[0]: [] for c in conditions}

    for seed in H10_DIAG_SEEDS:
        # Compute Direct baseline once at sigma=0.08 on matched dataset for exact relative k5 comparison
        spec08 = create_world_spec("SOW-1", seed=seed, obs_noise_std=0.08)
        rng08 = np.random.default_rng(seed + int(0.08 * 10000) + 200000)
        tr08 = sample_episodes(spec08, n_episodes=180, horizon=5, rng=rng08)
        te08 = sample_episodes(spec08, n_episodes=80, horizon=5, rng=rng08)
        direct08 = DirectKernelPredictor(seed=LEARNER_FIXED_SEED)
        direct08.fit(tr08.batch)
        odec08 = fit_oracle_obs_to_u_decoder(tr08)
        k5_dir08 = eval_direct_rollout_nmse(direct08, odec08, te08, 5)

        for cname, sig, use_s2, cp_tol, reg_grid in conditions:
            if sig == 0.08:
                spec, tr, te = spec08, tr08, te08
                k5_dir = k5_dir08
            else:
                spec = create_world_spec("SOW-1", seed=seed, obs_noise_std=sig)
                rng_r = np.random.default_rng(seed + int(sig * 10000) + 200000)
                tr = sample_episodes(spec, n_episodes=180, horizon=5, rng=rng_r)
                te = sample_episodes(spec, n_episodes=80, horizon=5, rng=rng_r)
                k5_dir = float("nan")

            co = COJEPALearner(
                mode="co_jepa",
                cp_rel_tol=cp_tol,
                reg_grid=reg_grid,
                enable_stage2=use_s2,
                seed=LEARNER_FIXED_SEED,
            )
            diag = co.fit(tr.batch)
            if diag.status == "UNAVAILABLE":
                per_cond_rows[cname].append({"seed": seed, "status": "UNAVAILABLE"})
                continue

            x_tr = tr.batch.obs.reshape(-1, 10)
            u_tr = tr.canonical_u.reshape(-1)
            x_te = te.batch.obs.reshape(-1, 10)
            u_te = te.canonical_u.reshape(-1)
            c1, c0 = fit_affine_gauge_z_to_u(co.encode(x_tr), u_tr)
            align = coordinate_alignment(co.encode(x_te), u_te)
            smae = slope_recovery_mae(co, spec)
            assert spec.generators is not None
            scale_ratios = [
                co.operators_[a].a / spec.generators[a][0]
                for a in range(spec.n_actions)
                if abs(spec.generators[a][0] - 1.0) > 1e-3
            ]
            roll5 = eval_latent_rollout_nmse(co.rollout_latent, c1, c0, te, 5)
            rel_vs_dir = (roll5 - k5_dir) / abs(k5_dir) if np.isfinite(k5_dir) and abs(k5_dir) > 1e-10 else float("nan")
            nuis_inv = eval_fixed_state_nuisance_invariance(
                co.encode, float(np.std(co.encode(x_tr))), spec, np.random.default_rng(seed + 810000), ood_shift=True
            )
            insp = _inspect_schur_and_noise(co, spec, tr, te, np.random.default_rng(seed + 820000))
            s2_mono = _stage2_monotonicity(co, x_te)

            per_cond_rows[cname].append(
                {
                    "seed": seed,
                    "status": diag.status,
                    "abs_corr": align["abs_corr"],
                    "slope_mae": smae,
                    "mean_scale_ratio": float(np.mean(scale_ratios)),
                    "rollout_k5_co": roll5,
                    "rollout_k5_direct": k5_dir,
                    "rel_k5_vs_direct": rel_vs_dir,
                    "nuis_inv_rmse": nuis_inv,
                    "stage2_sign_inv_frac": s2_mono["sign_inversion_frac"],
                    "inspection": insp,
                }
            )

    summary: Dict[str, Any] = {}
    for cname, rows in per_cond_rows.items():
        valid = [r for r in rows if r.get("status") != "UNAVAILABLE"]
        summary[cname] = {
            "n_valid": len(valid),
            "approved_rate": float(np.mean([1.0 if r["status"] == "APPROVED" else 0.0 for r in valid])) if valid else 0.0,
            "used_stage2_rate": float(np.mean([1.0 if r["inspection"]["used_stage2"] else 0.0 for r in valid])) if valid else 0.0,
            "abs_corr": _boot_summary([r["abs_corr"] for r in valid]),
            "s1_abs_corr": _boot_summary([r["inspection"]["s1_abs_corr"] for r in valid]),
            "slope_mae": _boot_summary([r["slope_mae"] for r in valid]),
            "mean_scale_ratio": _boot_summary([r["mean_scale_ratio"] for r in valid]),
            "rollout_k5_co": _boot_summary([r["rollout_k5_co"] for r in valid]),
            "rel_k5_vs_direct": _boot_summary([r["rel_k5_vs_direct"] for r in valid]),
            "nuis_inv_rmse": _boot_summary([r["nuis_inv_rmse"] for r in valid]),
            "r_plus": _boot_summary([r["inspection"]["r_plus"] for r in valid]),
            "nullspace_dim": _boot_summary([r["inspection"]["nullspace_dim"] for r in valid]),
            "scp_cond_active": _boot_summary([r["inspection"]["scp_cond_active"] for r in valid]),
            "w_zero_frac": _boot_summary([r["inspection"]["w_zero_frac"] for r in valid]),
            "z_noise_to_signal": _boot_summary([r["inspection"]["z_noise_to_signal"] for r in valid]),
            "nonlin_r2_gap_poly3": _boot_summary([r["inspection"]["nonlin_r2_gap_poly3"] for r in valid]),
            "outlier_count_sr_gt_1.15": int(sum(1 for r in valid if r["mean_scale_ratio"] > 1.15)),
            "outlier_count_k5_gt_0.25": int(sum(1 for r in valid if r["rollout_k5_co"] > 0.25)),
        }
    return {"seeds": H10_DIAG_SEEDS, "summary": summary, "raw": per_cond_rows}


def run_legacy_neural_counterexample_probes() -> Dict[str, Any]:
    """Forward-only (0 backward, 0 optimizer step) numerical verification of legacy neural_co_jepa_g5.py degeneracies."""
    import torch

    spec = create_world_spec("SOW-1", seed=1100181, obs_noise_std=0.01)
    rng = np.random.default_rng(1100181)
    ds = sample_episodes(spec, n_episodes=120, horizon=5, rng=rng)
    u0 = torch.tensor(ds.canonical_u[:, :-2].reshape(-1), dtype=torch.float64)
    u1 = torch.tensor(ds.canonical_u[:, 1:-1].reshape(-1), dtype=torch.float64)
    u2 = torch.tensor(ds.canonical_u[:, 2:].reshape(-1), dtype=torch.float64)
    nu2_0 = torch.tensor(ds.nuisance[:, :-2, 2].reshape(-1), dtype=torch.float64)
    nu2_1 = torch.tensor(ds.nuisance[:, 1:-1, 2].reshape(-1), dtype=torch.float64)
    nu2_2 = torch.tensor(ds.nuisance[:, 2:, 2].reshape(-1), dtype=torch.float64)
    echo0 = torch.tensor(ds.echo[:, :-2, 0].reshape(-1), dtype=torch.float64)
    echo1 = torch.tensor(ds.echo[:, 1:-1, 0].reshape(-1), dtype=torch.float64)
    echo2 = torch.tensor(ds.echo[:, 2:, 0].reshape(-1), dtype=torch.float64)
    a0 = torch.tensor(ds.batch.actions[:, :-1].reshape(-1), dtype=torch.long)
    a1 = torch.tensor(ds.batch.actions[:, 1:].reshape(-1), dtype=torch.long)
    assert spec.generators is not None
    true_a = torch.tensor([g for g, _ in spec.generators], dtype=torch.float64)
    true_b = torch.tensor([d for _, d in spec.generators], dtype=torch.float64)

    def legacy_loss(z0, z1, z2, slopes, intercepts, eta=1e-3, comp_w=0.5):
        zm = z0.mean()
        zs = z0.std().clamp_min(1e-6)
        z0n = (z0 - zm) / zs
        z1n = (z1 - zm) / zs
        z2n = (z2 - zm) / zs
        p1 = slopes[a0] * z0n + intercepts[a0]
        p2 = slopes[a1] * p1 + intercepts[a1]
        e_act = torch.mean((z1n - p1) ** 2)
        e_comp = torch.mean((z2n - p2) ** 2)
        z0c = z0n - z0n.mean()
        z1c = z1n - z1n.mean()
        sn = torch.mean(z0c * z1c) / (torch.mean(z0c ** 2) + 1e-8)
        e_null = torch.mean((z1c - sn * z0c) ** 2)
        en_sum = torch.tensor(0.0, dtype=torch.float64)
        for a in range(6):
            m = a0 == a
            za = z1n[m]
            en_sum = en_sum + torch.sum((za - za.mean()) ** 2)
        e_nost = en_sum / float(z1n.numel())
        loss = (e_act + comp_w * e_comp) * (1.0 / (e_null + eta) + 1.0 / (e_nost + eta))
        return {
            "loss": float(loss.item()),
            "e_act": float(e_act.item()),
            "e_comp": float(e_comp.item()),
            "e_null": float(e_null.item()),
            "e_no_state": float(e_nost.item()),
        }

    # Noisy canonical u (simulating sigma=0.01 obs noise floor in latent space)
    n_rng = np.random.default_rng(1100182)
    eps0 = torch.tensor(n_rng.normal(0.0, 0.015, size=u0.shape), dtype=torch.float64)
    eps1 = torch.tensor(n_rng.normal(0.0, 0.015, size=u1.shape), dtype=torch.float64)
    eps2 = torch.tensor(n_rng.normal(0.0, 0.015, size=u2.shape), dtype=torch.float64)
    u_std = float(u0.std().item())
    u_mean = float(u0.mean().item())
    b_norm = (true_b + (true_a - 1.0) * u_mean) / u_std

    # Echo action means for b_a
    echo_m = torch.tensor(
        [float(echo1[a0 == a].mean().item()) for a in range(6)], dtype=torch.float64
    )
    echo_n_m = (echo_m - echo0.mean()) / echo0.std()

    probes = {
        "M1_exact_constant_collapse": legacy_loss(
            torch.full_like(u0, 3.14),
            torch.full_like(u1, 3.14),
            torch.full_like(u2, 3.14),
            torch.ones(6, dtype=torch.float64),
            torch.zeros(6, dtype=torch.float64),
        ),
        "M1b_subclamp_near_constant_1e-8": legacy_loss(
            1.0 + 1e-8 * u0,
            1.0 + 1e-8 * u1,
            1.0 + 1e-8 * u2,
            torch.ones(6, dtype=torch.float64),
            torch.zeros(6, dtype=torch.float64),
        ),
        "M2a_static_nuisance_unit_var": legacy_loss(
            nu2_0,
            nu2_1,
            nu2_2,
            torch.ones(6, dtype=torch.float64),
            torch.zeros(6, dtype=torch.float64),
        ),
        "M2b_nuisance_plus_tiny_u_eps_1e-2": legacy_loss(
            nu2_0 + 1e-2 * u0,
            nu2_1 + 1e-2 * u1,
            nu2_2 + 1e-2 * u2,
            torch.ones(6, dtype=torch.float64),
            1e-2 * true_b / float(nu2_0.std().item()),
        ),
        "M2c_nuisance_plus_tiny_u_eps_1e-3": legacy_loss(
            nu2_0 + 1e-3 * u0,
            nu2_1 + 1e-3 * u1,
            nu2_2 + 1e-3 * u2,
            torch.ones(6, dtype=torch.float64),
            1e-3 * true_b / float(nu2_0.std().item()),
        ),
        "M3_single_outlier_spike": legacy_loss(
            torch.cat([torch.tensor([100.0], dtype=torch.float64), torch.zeros(u0.numel() - 1, dtype=torch.float64)]),
            torch.zeros_like(u1),
            torch.zeros_like(u2),
            torch.full((6,), 0.05, dtype=torch.float64),
            torch.zeros(6, dtype=torch.float64),
        ),
        "M4_pure_action_echo_a_min_0.05": legacy_loss(
            echo0,
            echo1,
            echo2,
            torch.full((6,), 0.05, dtype=torch.float64),
            echo_n_m,
        ),
        "REFERENCE_true_canonical_u_noisy_sigma001": legacy_loss(
            u0 + eps0,
            u1 + eps1,
            u2 + eps2,
            true_a,
            b_norm,
        ),
    }
    return {"seed": 1100181, "executed_gradient_steps": 0, "probes": probes}


def main() -> None:
    parser = argparse.ArgumentParser(description="P1ST-001 H8/H10 non-gradient mechanism diagnostics")
    parser.add_argument(
        "--out",
        type=str,
        default="mixdog_phase1_single_tool/results/p1st001_h8_h10_diagnostics_nonreporting.json",
    )
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    h8 = run_h8_diagnostics()
    h10 = run_h10_diagnostics()
    neural_probes = run_legacy_neural_counterexample_probes()

    wall_s = time.perf_counter() - t_wall0
    cpu_s = time.process_time() - t_cpu0

    payload = {
        "study": "NOUS-JEPA-PHASE1-SINGLE-TOOL-001",
        "study_code": "P1ST-001",
        "artifact_type": "NON_REPORTING_MECHANISM_DIAGNOSTICS",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "executed_gradient_steps": 0,
        "wall_seconds": round(wall_s, 3),
        "cpu_seconds": round(cpu_s, 3),
        "cpu_hours": round(cpu_s / 3600.0, 6),
        "h8_sow3_diagnostics": h8,
        "h10_sigma008_diagnostics": h10,
        "legacy_neural_loss_counterexample_probes": neural_probes,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Compact console summary
    print(json.dumps({
        "out": str(out_path),
        "wall_seconds": payload["wall_seconds"],
        "cpu_hours": payload["cpu_hours"],
        "h8_summary": {k: {
            "approved": v["approved_rate"],
            "s2_rate": v["used_stage2_rate"],
            "corr": v["abs_corr"]["mean"],
            "slope_mae": v["slope_mae"]["mean"],
            "scale_ratio": v["mean_scale_ratio"]["mean"],
            "bin_int_slope": v["bins"]["interior_abs_s_le_0.60"]["local_slope"]["mean"],
            "bin_bnd_slope": v["bins"]["boundary_abs_s_gt_0.85"]["local_slope"]["mean"],
            "bin_bnd_rmse": v["bins"]["boundary_abs_s_gt_0.85"]["rmse"]["mean"],
        } for k, v in h8["summary"].items()},
        "h10_summary": {k: {
            "approved": v["approved_rate"],
            "s2_rate": v["used_stage2_rate"],
            "s1_corr": v["s1_abs_corr"]["mean"],
            "final_corr": v["abs_corr"]["mean"],
            "slope_mae": v["slope_mae"]["mean"],
            "scale_ratio": v["mean_scale_ratio"]["mean"],
            "k5_co": v["rollout_k5_co"]["mean"],
            "rel_vs_dir_mean": v["rel_k5_vs_direct"]["mean"],
            "rel_vs_dir_ci_hi": v["rel_k5_vs_direct"]["ci_hi"],
            "r_plus": v["r_plus"]["mean"],
            "null_dim": v["nullspace_dim"]["mean"],
            "out_sr_gt_1.15": v["outlier_count_sr_gt_1.15"],
        } for k, v in h10["summary"].items()},
        "legacy_neural_probes": {k: v["loss"] for k, v in neural_probes["probes"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
