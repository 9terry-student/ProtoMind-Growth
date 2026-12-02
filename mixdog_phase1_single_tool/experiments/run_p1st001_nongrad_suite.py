"""Preregistered Phase 1A Non-Gradient Experiment Suite for P1ST-001 (CO-JEPA).

Studies (24 independent roots each, ZERO gradient steps):
- P1ST-1: SOW-1 Scalar Affine Aff+(1) primary benchmark + baselines + ablations + laws + transfer + planning
  DEV seeds: 1101001-1101024
- P1ST-2: SOW-2 Conjugate Power/Log (u = log s) — identical frozen learner
  DEV seeds: 1101101-1101124
- P1ST-3: SOW-3 Conjugate Hyperbolic/Atanh (u = atanh s) — identical frozen learner
  DEV seeds: 1101201-1101224
- P1ST-4: SOW-4 Non-Linearizable Folding Negative Control (self-falsification / ABSTAIN)
  DEV seeds: 1101301-1101324
- P1ST-5: Noise (sigma in {0.0, 0.02, 0.08, 0.15}) & Sample Efficiency (N_ep in {60, 120, 240})
  DEV seeds: 1101401-1101424

Refuses to overwrite existing DEV result files. Smoke mode uses strictly non-reporting seeds 1100101-1100115.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Sequence
import numpy as np

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.eval.baselines_nongrad import (
    AblationUnconstrainedCausalJEPA,
    DirectKernelPredictor,
)
from mixdog_phase1_single_tool.eval.metrics import (
    coordinate_alignment,
    eval_algebraic_laws,
    eval_direct_rollout_nmse,
    eval_fixed_state_nuisance_invariance,
    eval_goal_planning,
    eval_latent_rollout_nmse,
    eval_two_pair_relational_transfer,
    fit_affine_gauge_z_to_u,
    fit_oracle_obs_to_u_decoder,
    slope_recovery_mae,
)
from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes


# Constant learner RNG seed across ALL roots and ALL studies (0 bits mutual information with world seed/ordinal)
LEARNER_FIXED_SEED = 1100501


def _to_float_or_nan(v: Any) -> float:
    if v is None:
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _sanitize_json(obj: Any) -> Any:
    """Recursively converts numpy scalars and non-finite floats to strict RFC 8259 JSON (null)."""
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


def _bootstrap_mean_ci(values: Sequence[Any], n_boot: int = 2000, seed: int = 20261202) -> Dict[str, object]:
    raw_arr = np.asarray([_to_float_or_nan(v) for v in values], dtype=np.float64)
    n_total = int(raw_arr.size)
    arr = raw_arr[np.isfinite(raw_arr)]
    n_valid = int(arr.size)
    has_missing = n_valid < n_total
    if n_valid == 0:
        return {
            "mean": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "std": float("nan"),
            "n": 0,
            "n_total": n_total,
            "has_missing": True,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": float(np.mean(arr)),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "std": float(np.std(arr)),
        "n": n_valid,
        "n_total": n_total,
        "has_missing": bool(has_missing),
    }


def _metric_complete(m: Dict[str, object]) -> bool:
    return (
        not bool(m.get("has_missing", True))
        and int(m.get("n", 0)) > 0
        and np.isfinite(float(m.get("mean", float("nan"))))
        and np.isfinite(float(m.get("ci_lo", float("nan"))))
        and np.isfinite(float(m.get("ci_hi", float("nan"))))
    )


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Dict[str, float]:
    """Exact binomial Clopper-Pearson CI via Beta quantiles (pure math/scipy-free fallback or exact)."""
    if n <= 0:
        return {"rate": float("nan"), "k": 0, "n": 0, "ci_lo": float("nan"), "ci_hi": float("nan")}
    try:
        from scipy.stats import beta as sp_beta  # type: ignore

        lo = 0.0 if k == 0 else float(sp_beta.ppf(alpha / 2.0, k, n - k + 1))
        hi = 1.0 if k == n else float(sp_beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    except Exception:
        import math

        def binom_tail_upper(p: float, k_val: int) -> float:
            return sum(math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j)) for j in range(k_val, n + 1))

        def binom_tail_lower(p: float, k_val: int) -> float:
            return sum(math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j)) for j in range(0, k_val + 1))

        if k == 0:
            lo = 0.0
        else:
            a_l, b_l = 0.0, 1.0
            for _ in range(60):
                mid = 0.5 * (a_l + b_l)
                if binom_tail_upper(mid, k) < alpha / 2.0:
                    a_l = mid
                else:
                    b_l = mid
            lo = 0.5 * (a_l + b_l)
        if k == n:
            hi = 1.0
        else:
            a_h, b_h = 0.0, 1.0
            for _ in range(60):
                mid = 0.5 * (a_h + b_h)
                if binom_tail_lower(mid, k) < alpha / 2.0:
                    b_h = mid
                else:
                    a_h = mid
            hi = 0.5 * (a_h + b_h)

    return {"rate": float(k / n), "k": int(k), "n": int(n), "ci_lo": float(lo), "ci_hi": float(hi)}


def _paired_diff(cand: Sequence[Any], base: Sequence[Any]) -> List[float]:
    out: List[float] = []
    for c_raw, b_raw in zip(cand, base):
        c, b = _to_float_or_nan(c_raw), _to_float_or_nan(b_raw)
        out.append(float(c - b) if (np.isfinite(c) and np.isfinite(b)) else float("nan"))
    return out


def _paired_rel_change(cand: Sequence[Any], base: Sequence[Any]) -> List[float]:
    """Never silently drops nonfinite pairs or zero-baseline failures."""
    out: List[float] = []
    for c_raw, b_raw in zip(cand, base):
        c, b = _to_float_or_nan(c_raw), _to_float_or_nan(b_raw)
        if not (np.isfinite(c) and np.isfinite(b)):
            out.append(float("nan"))
        elif abs(b) <= 1e-10:
            out.append(0.0 if abs(c) <= 1e-10 else float("inf"))
        else:
            out.append(float((c - b) / abs(b)))
    return out


def run_single_root_sow1(
    seed: int, n_episodes: int = 180, noise_std: float = 0.01
) -> Dict[str, object]:
    spec = create_world_spec("SOW-1", seed=seed, obs_noise_std=noise_std)
    rng = np.random.default_rng(seed + 100000)
    learner_seed = LEARNER_FIXED_SEED

    train_ds = sample_episodes(spec, n_episodes=n_episodes, horizon=5, rng=rng)
    test_id_ds = sample_episodes(spec, n_episodes=80, horizon=8, rng=rng, ood_nuisance_shift=False)
    test_ood_ds = sample_episodes(spec, n_episodes=80, horizon=8, rng=rng, ood_nuisance_shift=True)

    # 1. CO-JEPA (Primary) — strictly constant learner_seed (0 bits mutual information with world seed/ordinal)
    co = COJEPALearner(mode="co_jepa", seed=learner_seed)
    diag_co = co.fit(train_ds.batch)

    # 2. Standard Spectral JEPA (Whitened variance denominator)
    std_jepa = COJEPALearner(mode="standard_jepa", seed=learner_seed)
    diag_std = std_jepa.fit(train_ds.batch)

    # 3. Ablation: Null-Only CO-JEPA (drops S_no_state -> tests T1c/C3 action echo)
    null_only = COJEPALearner(mode="null_only", seed=learner_seed)
    diag_null = null_only.fit(train_ds.batch)

    if diag_co.status == "UNAVAILABLE":
        nan_roll = {"k2": float("nan"), "k5": float("nan"), "k8": float("nan")}
        return {
            "seed": seed,
            "learner_seed": learner_seed,
            "co_status": "UNAVAILABLE",
            "co_reason": diag_co.reason,
            "co_monotonic": bool(diag_co.monotonic_descent_verified),
            "co_cert_r2_act": float("nan"),
            "co_cert_r2_state": float("nan"),
            "co_cert_r2_comp2": float("nan"),
            "co_abs_corr": float("nan"),
            "co_ood_abs_corr": float("nan"),
            "co_slope_mae": float("nan"),
            "std_status": diag_std.status,
            "std_abs_corr": float("nan"),
            "null_status": diag_null.status,
            "null_abs_corr": float("nan"),
            "nuis_inv_rmse_co": float("nan"),
            "nuis_inv_rmse_std": float("nan"),
            "nuis_inv_rmse_null": float("nan"),
            "rollout_co": nan_roll,
            "rollout_co_ood": nan_roll,
            "rollout_direct": nan_roll,
            "rollout_unconstrained": nan_roll,
            "laws": {
                "f1_identity": float("nan"),
                "f1_inverse": float("nan"),
                "f1_commuting": float("nan"),
                "f1_non_commuting": float("nan"),
                "f1_word2_equiv": float("nan"),
                "macro_f1": float("nan"),
                "empirical_comm_u_rmse": float("nan"),
            },
            "transfer_nmse_co": float("nan"),
            "transfer_nmse_unc": float("nan"),
            "planning": {
                "plan_success_rate": float("nan"),
                "plan_u_mae": float("nan"),
                "random_u_mae": float("nan"),
            },
        }

    # 4. Direct Supervised Kernel Predictor (matched 60% train / 20% val split)
    direct = DirectKernelPredictor(seed=learner_seed)
    direct.fit(train_ds.batch)
    oracle_dec = fit_oracle_obs_to_u_decoder(train_ds)

    # 5. Ablation: Unconstrained-Predictor Causal JEPA (matched 60% D_train + nonlinear 1D decoder)
    unconst = AblationUnconstrainedCausalJEPA(seed=learner_seed)
    unconst.fit(train_ds.batch, co)

    # Reference gauge alignment fitted ONLY on train_ds observations (never test!)
    x_tr_flat = train_ds.batch.obs.reshape(-1, 10)
    u_tr_flat = train_ds.canonical_u.reshape(-1)
    x_te_flat = test_id_ds.batch.obs.reshape(-1, 10)
    u_te_flat = test_id_ds.canonical_u.reshape(-1)
    x_ood_flat = test_ood_ds.batch.obs.reshape(-1, 10)
    u_ood_flat = test_ood_ds.canonical_u.reshape(-1)

    c1_co, c0_co = fit_affine_gauge_z_to_u(co.encode(x_tr_flat), u_tr_flat)
    # Exact analytic inverse readout for the T1a warped coordinate (error < 1e-12 everywhere on R)
    decode_unc = lambda zt: c1_co * unconst.unwarp(zt) + c0_co

    # Coordinate alignment
    align_co = coordinate_alignment(co.encode(x_te_flat), u_te_flat)
    align_co_ood = coordinate_alignment(co.encode(x_ood_flat), u_ood_flat)
    align_std = (
        coordinate_alignment(std_jepa.encode(x_te_flat), u_te_flat)
        if diag_std.status != "UNAVAILABLE"
        else {"abs_corr": float("nan"), "affine_r2": float("nan")}
    )
    align_null = (
        coordinate_alignment(null_only.encode(x_te_flat), u_te_flat)
        if diag_null.status != "UNAVAILABLE"
        else {"abs_corr": float("nan"), "affine_r2": float("nan")}
    )

    # Direct fixed-state nuisance intervention invariance using IDENTICAL paired RNG draws across arms
    inv_seed = seed + 400000
    inv_co = eval_fixed_state_nuisance_invariance(
        co.encode, float(np.std(co.encode(x_tr_flat))), spec, np.random.default_rng(inv_seed), ood_shift=True
    )
    inv_std = (
        eval_fixed_state_nuisance_invariance(
            std_jepa.encode,
            float(np.std(std_jepa.encode(x_tr_flat))),
            spec,
            np.random.default_rng(inv_seed),
            ood_shift=True,
        )
        if diag_std.status != "UNAVAILABLE"
        else float("nan")
    )
    inv_null = (
        eval_fixed_state_nuisance_invariance(
            null_only.encode,
            float(np.std(null_only.encode(x_tr_flat))),
            spec,
            np.random.default_rng(inv_seed),
            ood_shift=True,
        )
        if diag_null.status != "UNAVAILABLE"
        else float("nan")
    )

    # Multi-step rollouts k = 2, 5, 8 (unconst uses matched nonlinear 1D decoder -> zero readout bias)
    roll_co = {
        f"k{k}": eval_latent_rollout_nmse(co.rollout_latent, c1_co, c0_co, test_id_ds, k)
        for k in (2, 5, 8)
    }
    roll_co_ood = {
        f"k{k}": eval_latent_rollout_nmse(co.rollout_latent, c1_co, c0_co, test_ood_ds, k)
        for k in (2, 5, 8)
    }
    roll_dir = {
        f"k{k}": eval_direct_rollout_nmse(direct, oracle_dec, test_id_ds, k)
        for k in (2, 5, 8)
    }
    roll_unc = {
        f"k{k}": eval_latent_rollout_nmse(
            unconst.rollout_latent, 0.0, 0.0, test_id_ds, k, decode_fn=decode_unc
        )
        for k in (2, 5, 8)
    }

    # Algebraic laws, paired 2-pair relational transfer (identical unseen action draws), and goal planning
    laws = eval_algebraic_laws(co, spec, tol=0.12, rng=np.random.default_rng(seed + 500000))
    xfer_seed = seed + 600000
    xfer_co = eval_two_pair_relational_transfer(
        co, c1_co, c0_co, spec, np.random.default_rng(xfer_seed)
    )
    xfer_unc = eval_two_pair_relational_transfer(
        unconst, 0.0, 0.0, spec, np.random.default_rng(xfer_seed), decode_fn=decode_unc
    )
    plan = eval_goal_planning(
        co, spec, np.random.default_rng(seed + 700000), n_trials=40, plan_len=3, goal_tol_u=0.15
    )

    return {
        "seed": seed,
        "learner_seed": learner_seed,
        "co_status": diag_co.status,
        "co_monotonic": bool(diag_co.monotonic_descent_verified),
        "co_cert_r2_act": diag_co.cert_r2_act,
        "co_cert_r2_state": diag_co.cert_r2_state,
        "co_cert_r2_comp2": diag_co.cert_r2_comp2,
        "co_abs_corr": align_co["abs_corr"],
        "co_ood_abs_corr": align_co_ood["abs_corr"],
        "co_slope_mae": slope_recovery_mae(co, spec),
        "std_status": diag_std.status,
        "std_abs_corr": align_std["abs_corr"],
        "null_status": diag_null.status,
        "null_abs_corr": align_null["abs_corr"],
        "nuis_inv_rmse_co": inv_co,
        "nuis_inv_rmse_std": inv_std,
        "nuis_inv_rmse_null": inv_null,
        "rollout_co": roll_co,
        "rollout_co_ood": roll_co_ood,
        "rollout_direct": roll_dir,
        "rollout_unconstrained": roll_unc,
        "laws": laws,
        "transfer_nmse_co": xfer_co,
        "transfer_nmse_unc": xfer_unc,
        "planning": plan,
    }


def run_single_root_conjugate(
    world_type: str, seed: int, n_episodes: int = 180
) -> Dict[str, object]:
    spec = create_world_spec(world_type, seed=seed, obs_noise_std=0.01)
    rng = np.random.default_rng(seed + 100000)
    learner_seed = LEARNER_FIXED_SEED
    train_ds = sample_episodes(spec, n_episodes=n_episodes, horizon=5, rng=rng)
    test_ds = sample_episodes(spec, n_episodes=80, horizon=8, rng=rng)

    co = COJEPALearner(mode="co_jepa", seed=learner_seed)
    diag = co.fit(train_ds.batch)
    if diag.status == "UNAVAILABLE":
        return {
            "seed": seed,
            "learner_seed": learner_seed,
            "world_type": world_type,
            "co_status": "UNAVAILABLE",
            "co_reason": diag.reason,
            "co_monotonic": bool(diag.monotonic_descent_verified),
            "co_cert_r2_act": float("nan"),
            "co_cert_r2_state": float("nan"),
            "co_cert_r2_comp2": float("nan"),
            "co_abs_corr": float("nan"),
            "co_slope_mae": float("nan"),
            "nuis_inv_rmse_co": float("nan"),
            "rollout_k5": float("nan"),
            "laws_macro_f1": float("nan"),
        }

    x_tr = train_ds.batch.obs.reshape(-1, 10)
    u_tr = train_ds.canonical_u.reshape(-1)
    x_te = test_ds.batch.obs.reshape(-1, 10)
    u_te = test_ds.canonical_u.reshape(-1)
    c1, c0 = fit_affine_gauge_z_to_u(co.encode(x_tr), u_tr)

    align = coordinate_alignment(co.encode(x_te), u_te)
    inv_rmse = eval_fixed_state_nuisance_invariance(
        co.encode, float(np.std(co.encode(x_tr))), spec, np.random.default_rng(seed + 400000), ood_shift=True
    )
    roll5 = eval_latent_rollout_nmse(co.rollout_latent, c1, c0, test_ds, 5)
    laws = eval_algebraic_laws(co, spec, tol=0.12, rng=np.random.default_rng(seed + 500000))

    return {
        "seed": seed,
        "learner_seed": learner_seed,
        "world_type": world_type,
        "co_status": diag.status,
        "co_monotonic": bool(diag.monotonic_descent_verified),
        "co_cert_r2_act": diag.cert_r2_act,
        "co_cert_r2_state": diag.cert_r2_state,
        "co_cert_r2_comp2": diag.cert_r2_comp2,
        "co_abs_corr": align["abs_corr"],
        "co_slope_mae": slope_recovery_mae(co, spec),
        "nuis_inv_rmse_co": inv_rmse,
        "rollout_k5": roll5,
        "laws_macro_f1": laws["macro_f1"],
    }


def run_single_root_sow4(
    seed: int, n_episodes: int = 180
) -> Dict[str, object]:
    spec = create_world_spec("SOW-4", seed=seed, obs_noise_std=0.01)
    rng = np.random.default_rng(seed + 100000)
    learner_seed = LEARNER_FIXED_SEED
    train_ds = sample_episodes(spec, n_episodes=n_episodes, horizon=5, rng=rng)

    co = COJEPALearner(mode="co_jepa", seed=learner_seed)
    diag = co.fit(train_ds.batch)
    return {
        "seed": seed,
        "learner_seed": learner_seed,
        "co_status": diag.status,
        "co_reason": diag.reason,
        "co_monotonic": bool(diag.monotonic_descent_verified),
        "co_cert_r2_act": diag.cert_r2_act,
        "co_cert_r2_state": diag.cert_r2_state,
        "co_cert_r2_comp2": diag.cert_r2_comp2,
    }


def run_single_root_p1st5(seed: int) -> Dict[str, object]:
    """Noise sweep (sigma in {0.0, 0.02, 0.08, 0.15}) + sample-efficiency sweep (N_ep in {60, 120, 240})."""
    learner_seed = LEARNER_FIXED_SEED
    noise_results: Dict[str, Dict[str, object]] = {}
    for sig in (0.0, 0.02, 0.08, 0.15):
        spec = create_world_spec("SOW-1", seed=seed, obs_noise_std=sig)
        rng = np.random.default_rng(seed + int(sig * 10000) + 200000)
        tr = sample_episodes(spec, n_episodes=180, horizon=5, rng=rng)
        te = sample_episodes(spec, n_episodes=80, horizon=5, rng=rng)

        co = COJEPALearner(mode="co_jepa", seed=learner_seed)
        diag = co.fit(tr.batch)
        if diag.status == "UNAVAILABLE":
            rec: Dict[str, object] = {
                "status": "UNAVAILABLE",
                "monotonic": bool(diag.monotonic_descent_verified),
                "approved": 0.0,
                "abs_corr": float("nan"),
                "slope_mae": float("nan"),
                "mean_scale_ratio": float("nan"),
                "rollout_k5_co": float("nan"),
            }
            if sig == 0.08:
                rec["rollout_k5_direct"] = float("nan")
            noise_results[f"sigma_{sig:.2f}"] = rec
            continue

        c1, c0 = fit_affine_gauge_z_to_u(co.encode(tr.batch.obs.reshape(-1, 10)), tr.canonical_u.reshape(-1))
        align = coordinate_alignment(co.encode(te.batch.obs.reshape(-1, 10)), te.canonical_u.reshape(-1))
        s_mae = slope_recovery_mae(co, spec)
        assert spec.generators is not None
        scale_ratios = [
            co.operators_[a].a / spec.generators[a][0]
            for a in range(spec.n_actions)
            if abs(spec.generators[a][0] - 1.0) > 1e-3
        ]
        roll5_co = eval_latent_rollout_nmse(co.rollout_latent, c1, c0, te, 5)

        rec = {
            "status": diag.status,
            "monotonic": bool(diag.monotonic_descent_verified),
            "approved": 1.0 if diag.status == "APPROVED" else 0.0,
            "abs_corr": align["abs_corr"],
            "slope_mae": s_mae,
            "mean_scale_ratio": float(np.mean(scale_ratios)),
            "rollout_k5_co": roll5_co,
        }
        if sig == 0.08:
            direct = DirectKernelPredictor(seed=learner_seed)
            direct.fit(tr.batch)
            odec = fit_oracle_obs_to_u_decoder(tr)
            rec["rollout_k5_direct"] = eval_direct_rollout_nmse(direct, odec, te, 5)
        noise_results[f"sigma_{sig:.2f}"] = rec

    sample_results: Dict[str, Dict[str, object]] = {}
    for n_ep in (60, 120, 240):
        spec = create_world_spec("SOW-1", seed=seed, obs_noise_std=0.01)
        rng = np.random.default_rng(seed + n_ep * 100 + 300000)
        tr = sample_episodes(spec, n_episodes=n_ep, horizon=5, rng=rng)
        te = sample_episodes(spec, n_episodes=80, horizon=5, rng=rng)
        co = COJEPALearner(mode="co_jepa", seed=learner_seed)
        diag = co.fit(tr.batch)
        if diag.status == "UNAVAILABLE":
            sample_results[f"nep_{n_ep}"] = {
                "status": "UNAVAILABLE",
                "monotonic": bool(diag.monotonic_descent_verified),
                "approved": 0.0,
                "abs_corr": float("nan"),
                "slope_mae": float("nan"),
                "rollout_k5_co": float("nan"),
            }
            continue
        c1, c0 = fit_affine_gauge_z_to_u(co.encode(tr.batch.obs.reshape(-1, 10)), tr.canonical_u.reshape(-1))
        align = coordinate_alignment(co.encode(te.batch.obs.reshape(-1, 10)), te.canonical_u.reshape(-1))
        sample_results[f"nep_{n_ep}"] = {
            "status": diag.status,
            "monotonic": bool(diag.monotonic_descent_verified),
            "approved": 1.0 if diag.status == "APPROVED" else 0.0,
            "abs_corr": align["abs_corr"],
            "slope_mae": slope_recovery_mae(co, spec),
            "rollout_k5_co": eval_latent_rollout_nmse(co.rollout_latent, c1, c0, te, 5),
        }

    all_mono = all(bool(v["monotonic"]) for v in noise_results.values()) and all(
        bool(v["monotonic"]) for v in sample_results.values()
    )
    return {
        "seed": seed,
        "learner_seed": learner_seed,
        "co_monotonic": bool(all_mono),
        "noise_sweep": noise_results,
        "sample_sweep": sample_results,
    }


def evaluate_p1st001_verdicts(raw: Dict[str, List[Dict[str, object]]]) -> Dict[str, object]:
    """Preregistered deterministic verdict evaluator for P1ST-H1..H10 (1:1 match with HYPOTHESES_AND_VERDICTS.md)."""
    s1 = raw["P1ST_1_sow1"]
    s2 = raw["P1ST_2_sow2"]
    s3 = raw["P1ST_3_sow3"]
    s4 = raw["P1ST_4_sow4"]
    s5 = raw["P1ST_5_sweep"]

    verdicts: Dict[str, object] = {}

    # H1: SOW-1 canonical coordinate & operator recovery
    n1 = len(s1)
    k1_app = sum(1 for r in s1 if r["co_status"] == "APPROVED")
    h1_app = _clopper_pearson_ci(k1_app, n1)
    h1_corr = _bootstrap_mean_ci([r["co_abs_corr"] for r in s1], seed=101)
    h1_smae = _bootstrap_mean_ci([r["co_slope_mae"] for r in s1], seed=102)
    h1_pass = (
        h1_app["rate"] >= 0.85
        and h1_app["ci_lo"] >= 0.65
        and _metric_complete(h1_corr)
        and _metric_complete(h1_smae)
        and float(h1_corr["mean"]) >= 0.95
        and float(h1_corr["ci_lo"]) >= 0.92
        and float(h1_smae["mean"]) <= 0.06
    )
    verdicts["P1ST-H1"] = {
        "verdict": "SUPPORTED" if h1_pass else "NOT_SUPPORTED",
        "approved": h1_app,
        "abs_corr": h1_corr,
        "slope_mae": h1_smae,
        "ood_abs_corr": _bootstrap_mean_ci([r["co_ood_abs_corr"] for r in s1], seed=103),
    }

    # H2: CO-JEPA beats Standard Spectral JEPA (T1b/C2 predictable nuisance)
    d_corr_std = _paired_diff([r["co_abs_corr"] for r in s1], [r["std_abs_corr"] for r in s1])
    rel_inv_std = _paired_rel_change(
        [r["nuis_inv_rmse_co"] for r in s1],
        [r["nuis_inv_rmse_std"] for r in s1],
    )
    h2_dcorr = _bootstrap_mean_ci(d_corr_std, seed=201)
    h2_rinv = _bootstrap_mean_ci(rel_inv_std, seed=202)
    h2_pass = (
        _metric_complete(h2_dcorr)
        and _metric_complete(h2_rinv)
        and float(h2_dcorr["mean"]) >= 0.30
        and float(h2_dcorr["ci_lo"]) > 0.20
        and float(h2_rinv["mean"]) <= -0.50
        and float(h2_rinv["ci_hi"]) < -0.30
    )
    verdicts["P1ST-H2"] = {
        "verdict": "SUPPORTED" if h2_pass else "NOT_SUPPORTED",
        "delta_abs_corr_vs_std": h2_dcorr,
        "rel_nuis_inv_rmse_vs_std": h2_rinv,
        "std_abs_corr": _bootstrap_mean_ci([r["std_abs_corr"] for r in s1], seed=203),
        "nuis_inv_rmse_co": _bootstrap_mean_ci([r["nuis_inv_rmse_co"] for r in s1], seed=204),
        "nuis_inv_rmse_std": _bootstrap_mean_ci([r["nuis_inv_rmse_std"] for r in s1], seed=205),
    }

    # H3: CO-JEPA beats Null-Only Ablation (T1c/C3 & T4 action echo) — BOTH comparisons must be complete before OR
    d_corr_null = _paired_diff([r["co_abs_corr"] for r in s1], [r["null_abs_corr"] for r in s1])
    rel_inv_null = _paired_rel_change(
        [r["nuis_inv_rmse_co"] for r in s1],
        [r["nuis_inv_rmse_null"] for r in s1],
    )
    h3_dcorr = _bootstrap_mean_ci(d_corr_null, seed=301)
    h3_rinv = _bootstrap_mean_ci(rel_inv_null, seed=302)
    h3_pass = (
        _metric_complete(h3_dcorr)
        and _metric_complete(h3_rinv)
        and (
            (float(h3_dcorr["mean"]) >= 0.20 and float(h3_dcorr["ci_lo"]) > 0.10)
            or (float(h3_rinv["mean"]) <= -0.40 and float(h3_rinv["ci_hi"]) < -0.20)
        )
    )
    verdicts["P1ST-H3"] = {
        "verdict": "SUPPORTED" if h3_pass else "NOT_SUPPORTED",
        "delta_abs_corr_vs_null_only": h3_dcorr,
        "rel_nuis_inv_rmse_vs_null_only": h3_rinv,
        "null_only_abs_corr": _bootstrap_mean_ci([r["null_abs_corr"] for r in s1], seed=303),
        "nuis_inv_rmse_null_only": _bootstrap_mean_ci([r["nuis_inv_rmse_null"] for r in s1], seed=304),
    }

    # H4: Multi-step rollout k=5, k=8 vs Direct Kernel & Unconstrained Causal JEPA
    h4_k5 = _bootstrap_mean_ci([r["rollout_co"]["k5"] for r in s1], seed=401)
    h4_k8 = _bootstrap_mean_ci([r["rollout_co"]["k8"] for r in s1], seed=402)
    h4_vs_dir = _bootstrap_mean_ci(
        _paired_rel_change([r["rollout_co"]["k8"] for r in s1], [r["rollout_direct"]["k8"] for r in s1]),
        seed=403,
    )
    h4_vs_unc = _bootstrap_mean_ci(
        _paired_rel_change([r["rollout_co"]["k8"] for r in s1], [r["rollout_unconstrained"]["k8"] for r in s1]),
        seed=404,
    )
    h4_pass = (
        _metric_complete(h4_k5)
        and _metric_complete(h4_vs_dir)
        and _metric_complete(h4_vs_unc)
        and float(h4_k5["mean"]) <= 0.15
        and float(h4_vs_dir["mean"]) <= -0.40
        and float(h4_vs_dir["ci_hi"]) < -0.20
        and float(h4_vs_unc["ci_hi"]) < 0.0
    )
    verdicts["P1ST-H4"] = {
        "verdict": "SUPPORTED" if h4_pass else "NOT_SUPPORTED",
        "co_k5_nmse": h4_k5,
        "co_k8_nmse": h4_k8,
        "co_ood_k5_nmse": _bootstrap_mean_ci([r["rollout_co_ood"]["k5"] for r in s1], seed=405),
        "direct_k8_nmse": _bootstrap_mean_ci([r["rollout_direct"]["k8"] for r in s1], seed=406),
        "unconstrained_k8_nmse": _bootstrap_mean_ci([r["rollout_unconstrained"]["k8"] for r in s1], seed=407),
        "rel_k8_vs_direct": h4_vs_dir,
        "rel_k8_vs_unconstrained": h4_vs_unc,
    }

    # H5: Autonomous algebraic law discovery
    h5_f1 = _bootstrap_mean_ci([r["laws"]["macro_f1"] for r in s1], seed=501)
    h5_emp = _bootstrap_mean_ci([r["laws"]["empirical_comm_u_rmse"] for r in s1], seed=502)
    h5_pass = (
        _metric_complete(h5_f1)
        and _metric_complete(h5_emp)
        and float(h5_f1["mean"]) >= 0.85
        and float(h5_f1["ci_lo"]) >= 0.80
        and float(h5_emp["mean"]) <= 0.05
    )
    verdicts["P1ST-H5"] = {
        "verdict": "SUPPORTED" if h5_pass else "NOT_SUPPORTED",
        "macro_f1": h5_f1,
        "empirical_comm_u_rmse": h5_emp,
        "f1_identity": _bootstrap_mean_ci([r["laws"]["f1_identity"] for r in s1], seed=503),
        "f1_inverse": _bootstrap_mean_ci([r["laws"]["f1_inverse"] for r in s1], seed=504),
        "f1_commuting": _bootstrap_mean_ci([r["laws"]["f1_commuting"] for r in s1], seed=505),
        "f1_word2_equiv": _bootstrap_mean_ci([r["laws"]["f1_word2_equiv"] for r in s1], seed=506),
    }

    # H6: 2-pair relational transfer & finite-horizon goal planning
    h6_xf = _bootstrap_mean_ci([r["transfer_nmse_co"] for r in s1], seed=601)
    h6_xf_vs_unc = _bootstrap_mean_ci(
        _paired_rel_change([r["transfer_nmse_co"] for r in s1], [r["transfer_nmse_unc"] for r in s1]),
        seed=602,
    )
    h6_plan = _bootstrap_mean_ci([r["planning"]["plan_success_rate"] for r in s1], seed=603)
    h6_pass = (
        _metric_complete(h6_xf)
        and _metric_complete(h6_xf_vs_unc)
        and _metric_complete(h6_plan)
        and float(h6_xf["mean"]) <= 0.15
        and float(h6_xf["ci_hi"]) <= 0.20
        and float(h6_xf_vs_unc["mean"]) <= -0.30
        and float(h6_xf_vs_unc["ci_hi"]) < -0.15
        and float(h6_plan["mean"]) >= 0.75
        and float(h6_plan["ci_lo"]) >= 0.65
    )
    verdicts["P1ST-H6"] = {
        "verdict": "SUPPORTED" if h6_pass else "NOT_SUPPORTED",
        "transfer_nmse_co": h6_xf,
        "transfer_nmse_unc": _bootstrap_mean_ci([r["transfer_nmse_unc"] for r in s1], seed=604),
        "rel_transfer_vs_unc": h6_xf_vs_unc,
        "plan_success_rate": h6_plan,
        "plan_u_mae": _bootstrap_mean_ci([r["planning"]["plan_u_mae"] for r in s1], seed=605),
        "random_u_mae": _bootstrap_mean_ci([r["planning"]["random_u_mae"] for r in s1], seed=606),
    }

    # H7: SOW-2 Conjugate Power/Log (u = log s)
    k2_app = sum(1 for r in s2 if r["co_status"] == "APPROVED")
    h7_app = _clopper_pearson_ci(k2_app, len(s2))
    h7_corr = _bootstrap_mean_ci([r["co_abs_corr"] for r in s2], seed=701)
    h7_smae = _bootstrap_mean_ci([r["co_slope_mae"] for r in s2], seed=702)
    h7_pass = (
        h7_app["rate"] >= 0.85
        and h7_app["ci_lo"] >= 0.65
        and _metric_complete(h7_corr)
        and _metric_complete(h7_smae)
        and float(h7_corr["mean"]) >= 0.92
        and float(h7_corr["ci_lo"]) >= 0.88
        and float(h7_smae["mean"]) <= 0.08
    )
    verdicts["P1ST-H7"] = {
        "verdict": "SUPPORTED" if h7_pass else "NOT_SUPPORTED",
        "approved": h7_app,
        "abs_corr_log_s": h7_corr,
        "slope_mae": h7_smae,
        "laws_macro_f1": _bootstrap_mean_ci([r["laws_macro_f1"] for r in s2], seed=703),
    }

    # H8: SOW-3 Conjugate Hyperbolic/Atanh (u = atanh s)
    k3_app = sum(1 for r in s3 if r["co_status"] == "APPROVED")
    h8_app = _clopper_pearson_ci(k3_app, len(s3))
    h8_corr = _bootstrap_mean_ci([r["co_abs_corr"] for r in s3], seed=801)
    h8_smae = _bootstrap_mean_ci([r["co_slope_mae"] for r in s3], seed=802)
    h8_pass = (
        h8_app["rate"] >= 0.85
        and h8_app["ci_lo"] >= 0.65
        and _metric_complete(h8_corr)
        and _metric_complete(h8_smae)
        and float(h8_corr["mean"]) >= 0.92
        and float(h8_corr["ci_lo"]) >= 0.88
        and float(h8_smae["mean"]) <= 0.08
    )
    verdicts["P1ST-H8"] = {
        "verdict": "SUPPORTED" if h8_pass else "NOT_SUPPORTED",
        "approved": h8_app,
        "abs_corr_atanh_s": h8_corr,
        "slope_mae": h8_smae,
        "laws_macro_f1": _bootstrap_mean_ci([r["laws_macro_f1"] for r in s3], seed=803),
    }

    # H9: SOW-4 Self-Falsification (ABSTAIN >= 0.90, ci_lo >= 0.70) + positive coverage >= 0.85
    k4_abs = sum(1 for r in s4 if r["co_status"] == "ABSTAIN")
    k4_app = sum(1 for r in s4 if r["co_status"] == "APPROVED")
    k4_una = sum(1 for r in s4 if r["co_status"] == "UNAVAILABLE")
    h9_abs = _clopper_pearson_ci(k4_abs, len(s4))
    pos_cov = (k1_app + k2_app + k3_app) / float(max(len(s1) + len(s2) + len(s3), 1))
    h9_pass = h9_abs["rate"] >= 0.90 and h9_abs["ci_lo"] >= 0.70 and pos_cov >= 0.85
    verdicts["P1ST-H9"] = {
        "verdict": "SUPPORTED" if h9_pass else "NOT_SUPPORTED",
        "sow4_abstain": h9_abs,
        "sow4_false_approved": int(k4_app),
        "sow4_unavailable": int(k4_una),
        "positive_world_coverage": float(pos_cov),
    }

    # H10: Noiseless reference vs noisy regime (O1 attenuation diagnostic) & sample efficiency
    sig0_corr = _bootstrap_mean_ci([r["noise_sweep"]["sigma_0.00"]["abs_corr"] for r in s5], seed=901)
    sig0_smae = _bootstrap_mean_ci([r["noise_sweep"]["sigma_0.00"]["slope_mae"] for r in s5], seed=902)
    sig08_rel = _bootstrap_mean_ci(
        _paired_rel_change(
            [r["noise_sweep"]["sigma_0.08"]["rollout_k5_co"] for r in s5],
            [r["noise_sweep"]["sigma_0.08"]["rollout_k5_direct"] for r in s5],
        ),
        seed=903,
    )
    sig15_ratio = _bootstrap_mean_ci([r["noise_sweep"]["sigma_0.15"]["mean_scale_ratio"] for r in s5], seed=904)
    h10_pass = (
        _metric_complete(sig0_corr)
        and _metric_complete(sig0_smae)
        and _metric_complete(sig08_rel)
        and float(sig0_corr["mean"]) >= 0.98
        and float(sig0_smae["mean"]) <= 0.03
        and float(sig08_rel["ci_hi"]) < 0.0
    )
    verdicts["P1ST-H10"] = {
        "verdict": "SUPPORTED" if h10_pass else "NOT_SUPPORTED",
        "sigma0_abs_corr": sig0_corr,
        "sigma0_slope_mae": sig0_smae,
        "sigma08_rel_k5_vs_direct": sig08_rel,
        "sigma15_scale_ratio_attenuation": sig15_ratio,
        "sample_sweep_nep60_corr": _bootstrap_mean_ci(
            [r["sample_sweep"]["nep_60"]["abs_corr"] for r in s5], seed=905
        ),
        "sample_sweep_nep120_corr": _bootstrap_mean_ci(
            [r["sample_sweep"]["nep_120"]["abs_corr"] for r in s5], seed=906
        ),
        "sample_sweep_nep240_corr": _bootstrap_mean_ci(
            [r["sample_sweep"]["nep_240"]["abs_corr"] for r in s5], seed=907
        ),
    }

    # Both equal-weight root-level and fit-level monotonic descent verification rates across P1ST-1..P1ST-5
    study_root_lists = {
        "P1ST_1_sow1": s1,
        "P1ST_2_sow2": s2,
        "P1ST_3_sow3": s3,
        "P1ST_4_sow4": s4,
        "P1ST_5_sweep": s5,
    }
    root_mono_flags: List[bool] = []
    per_study_monotonic_roots: Dict[str, Dict[str, object]] = {}
    for st_name, rows in study_root_lists.items():
        st_flags = [bool(r.get("co_monotonic", False)) for r in rows]
        root_mono_flags.extend(st_flags)
        st_ok = sum(1 for f in st_flags if f)
        st_tot = len(st_flags)
        per_study_monotonic_roots[st_name] = {
            "verified": int(st_ok),
            "total": int(st_tot),
            "rate": float(st_ok / max(st_tot, 1)),
        }
    root_mono_ok = sum(1 for f in root_mono_flags if f)
    root_mono_total = len(root_mono_flags)

    fit_mono_flags: List[bool] = []
    for r in s1 + s2 + s3 + s4:
        fit_mono_flags.append(bool(r.get("co_monotonic", False)))
    for r in s5:
        for v in r["noise_sweep"].values():
            fit_mono_flags.append(bool(v.get("monotonic", False)))
        for v in r["sample_sweep"].values():
            fit_mono_flags.append(bool(v.get("monotonic", False)))
    fit_mono_ok = sum(1 for f in fit_mono_flags if f)
    fit_mono_total = len(fit_mono_flags)

    n_supported = sum(1 for v in verdicts.values() if v["verdict"] == "SUPPORTED")
    return {
        "summary": {
            "supported": n_supported,
            "total": len(verdicts),
            "executed_gradient_steps": 0,
            "all_roots_monotonic_verified": int(root_mono_ok),
            "all_roots_total": int(root_mono_total),
            "all_roots_monotonic_rate": float(root_mono_ok / max(root_mono_total, 1)),
            "all_fits_monotonic_verified": int(fit_mono_ok),
            "all_fits_total": int(fit_mono_total),
            "all_fits_monotonic_rate": float(fit_mono_ok / max(fit_mono_total, 1)),
            "per_study_monotonic_roots": per_study_monotonic_roots,
        },
        "verdicts": verdicts,
    }


def _validate_out_path(out_path: Path, mode: str) -> None:
    """Strictly disjoint output namespaces: DEV and smoke can never target the same filename."""
    name_lower = out_path.name.lower()
    if mode == "dev":
        if "smoke" in name_lower:
            raise ValueError(
                f"DEV mode refuses smoke-named output path (disjoint namespace required): {out_path}"
            )
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing DEV results: {out_path}")
    elif mode == "smoke":
        if not (out_path.name.startswith("p1st001_smoke_nonreporting") and out_path.name.endswith(".json")):
            raise ValueError(
                f"Smoke mode requires filename p1st001_smoke_nonreporting*.json: {out_path}"
            )
        if out_path.exists():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise FileExistsError(
                    f"Smoke mode refuses to overwrite unreadable/non-smoke file: {out_path}"
                ) from exc
            if not isinstance(existing, dict) or existing.get("mode") != "smoke":
                raise FileExistsError(
                    f"Smoke mode refuses to overwrite file whose mode != 'smoke': {out_path}"
                )
    else:
        raise ValueError(f"Unknown mode: {mode}")


def _write_json_protected(out_path: Path, payload: Dict[str, object], mode: str) -> None:
    """Strict RFC 8259 JSON (allow_nan=False) with complete-temp publish: DEV os.link (no overwrite), smoke os.replace."""
    _validate_out_path(out_path, mode)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n"
    prefix = ".dev_tmp_" if mode == "dev" else ".smoke_tmp_"
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".json", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if mode == "dev":
            # Atomic hard-link publish: fails with FileExistsError if destination exists;
            # destination is never created if writing/flushing tmp_name fails.
            os.link(tmp_name, out_path)
            os.unlink(tmp_name)
            tmp_name = ""
        else:
            os.replace(tmp_name, out_path)
            tmp_name = ""
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="P1ST-001 Phase 1A Non-Gradient Suite")
    parser.add_argument("--mode", choices=["smoke", "dev"], required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    out_path = Path(args.out)
    _validate_out_path(out_path, args.mode)

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    if args.mode == "smoke":
        seeds_1 = list(range(1100101, 1100104))
        seeds_2 = list(range(1100104, 1100107))
        seeds_3 = list(range(1100107, 1100110))
        seeds_4 = list(range(1100110, 1100113))
        seeds_5 = list(range(1100113, 1100116))
    else:
        seeds_1 = list(range(1101001, 1101025))
        seeds_2 = list(range(1101101, 1101125))
        seeds_3 = list(range(1101201, 1101225))
        seeds_4 = list(range(1101301, 1101325))
        seeds_5 = list(range(1101401, 1101425))

    raw = {
        "P1ST_1_sow1": [run_single_root_sow1(s) for s in seeds_1],
        "P1ST_2_sow2": [run_single_root_conjugate("SOW-2", s) for s in seeds_2],
        "P1ST_3_sow3": [run_single_root_conjugate("SOW-3", s) for s in seeds_3],
        "P1ST_4_sow4": [run_single_root_sow4(s) for s in seeds_4],
        "P1ST_5_sweep": [run_single_root_p1st5(s) for s in seeds_5],
    }
    evaluated = evaluate_p1st001_verdicts(raw)

    wall_s = time.perf_counter() - t_wall0
    cpu_s = time.process_time() - t_cpu0

    payload = {
        "study": "NOUS-JEPA-PHASE1-SINGLE-TOOL-001",
        "study_code": "P1ST-001",
        "mode": args.mode,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "executed_gradient_steps": 0,
        "wall_seconds": round(wall_s, 3),
        "cpu_seconds": round(cpu_s, 3),
        "cpu_hours": round(cpu_s / 3600.0, 6),
        "summary": evaluated["summary"],
        "verdicts": evaluated["verdicts"],
        "raw": raw,
    }
    _write_json_protected(out_path, payload, args.mode)
    print(
        json.dumps(
            {
                "mode": args.mode,
                "out": str(out_path),
                "wall_seconds": payload["wall_seconds"],
                "cpu_hours": payload["cpu_hours"],
                "summary": evaluated["summary"],
                "verdict_labels": {k: v["verdict"] for k, v in evaluated["verdicts"].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
