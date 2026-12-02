"""EVALUATOR_ONLY: G-MIXDOG-05 canonical evaluation, checkpoint re-evaluation, non-grad baselines & adjudicator.

Provides:
1. Bit-exact deterministic world/dataset reconstruction (train, ID eval, OOD nuisance eval, C5 extrap eval).
2. Unified zero-leakage evaluation for all 5 neural arms + matched Phase 1A non-gradient references
   (ACOR-V3 and Stage-2-removed ACOR-V3-NO-STAGE2 / B2; 0 gradient steps).
3. Decoupled NO_KURT evaluation (both native cert_max_kurt=inf and matched cert_max_kurt=8.0) and
   matched post-hoc observable certification on SIGReg and IDM.
4. Self-contained .pt checkpoint serialization and independent zero-step reload & re-evaluation.
5. Preregistered smoke pass checker (seed 1102025) and DEV P1ST-G5-H1..H5 adjudicator (24 roots)
   with strict dual unconditional (all-roots) vs conditional (approved-only) reporting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.core.neural_co_jepa_g5 import (
    LEARNER_FIXED_SEED_G5,
    NeuralCOJEPAConfig,
    NeuralCOJEPAG5,
    compute_deh_loss_from_latent,
)
from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool.eval.baselines_neural_g5 import (
    NeuralBaselineConfig,
    NeuralDirectMLP,
    NeuralIDMJEPA,
    NeuralSIGRegJEPA,
)
from mixdog_phase1_single_tool.eval.metrics import (
    coordinate_alignment,
    eval_fixed_state_nuisance_invariance,
    eval_latent_rollout_nmse,
    eval_two_pair_relational_transfer,
    fit_affine_gauge_z_to_u,
    fit_oracle_obs_to_u_decoder,
)
from mixdog_phase1_single_tool.eval.scalar_worlds import (
    WorldDataset,
    WorldSpec,
    create_world_spec,
    sample_episodes,
)


WORLD_SPECS_ORDER: Tuple[Tuple[str, str, float], ...] = (
    ("SOW1_sig001", "SOW-1", 0.01),
    ("SOW1_sig008_H10", "SOW-1", 0.08),
    ("SOW3_atanh_H8", "SOW-3", 0.01),
    ("SOW4_negative_H9", "SOW-4", 0.01),
)
WORLD_KEY_TO_IDX: Dict[str, int] = {k: i for i, (k, _, _) in enumerate(WORLD_SPECS_ORDER)}
WORLD_KEY_TO_META: Dict[str, Tuple[str, float]] = {k: (w, s) for k, w, s in WORLD_SPECS_ORDER}


@dataclass
class G05WorldBundle:
    root_seed: int
    world_key: str
    world_type: str
    obs_noise_std: float
    spec: WorldSpec
    train_ds: WorldDataset
    eval_id_ds: WorldDataset
    eval_ood_ds: WorldDataset
    eval_c5_extrap_ds: Optional[WorldDataset]
    transfer_rng_seed: int
    inv_rng_seed: int
    recon_meta: Dict[str, Any]


def _derive_seed(root_seed: int, world_idx: int, stream_id: int) -> int:
    ss = np.random.SeedSequence([int(root_seed), int(world_idx), int(stream_id)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _concat_world_datasets(ds_a: WorldDataset, ds_b: WorldDataset) -> WorldDataset:
    batch = EpisodeBatch(
        obs=np.concatenate([ds_a.batch.obs, ds_b.batch.obs], axis=0),
        actions=np.concatenate([ds_a.batch.actions, ds_b.batch.actions], axis=0),
        n_actions=ds_a.batch.n_actions,
    )
    return WorldDataset(
        batch=batch,
        raw_s=np.concatenate([ds_a.raw_s, ds_b.raw_s], axis=0),
        canonical_u=np.concatenate([ds_a.canonical_u, ds_b.canonical_u], axis=0),
        nuisance=np.concatenate([ds_a.nuisance, ds_b.nuisance], axis=0),
        echo=np.concatenate([ds_a.echo, ds_b.echo], axis=0),
    )


def build_g05_world_bundle(
    root_seed: int,
    world_key: str,
    n_episodes_train: int = 180,
    horizon_train: int = 5,
    n_episodes_eval: int = 160,
    horizon_eval_id: int = 8,
) -> G05WorldBundle:
    """Deterministically constructs all train/eval/OOD/C5-extrap datasets for (root_seed, world_key)."""
    world_idx = WORLD_KEY_TO_IDX[world_key]
    world_type, obs_noise_std = WORLD_KEY_TO_META[world_key]

    spec_seed = _derive_seed(root_seed, world_idx, 1)
    train_rng_seed = _derive_seed(root_seed, world_idx, 2)
    eval_id_rng_seed = _derive_seed(root_seed, world_idx, 3)
    eval_ood_rng_seed = _derive_seed(root_seed, world_idx, 4)
    c5_pos_seed = _derive_seed(root_seed, world_idx, 5)
    c5_neg_seed = _derive_seed(root_seed, world_idx, 6)
    transfer_rng_seed = _derive_seed(root_seed, world_idx, 7)
    inv_rng_seed = _derive_seed(root_seed, world_idx, 8)

    spec = create_world_spec(world_type, seed=spec_seed, obs_noise_std=obs_noise_std)
    train_ds = sample_episodes(
        spec, n_episodes=n_episodes_train, horizon=horizon_train, rng=np.random.default_rng(train_rng_seed)
    )
    eval_id_ds = sample_episodes(
        spec, n_episodes=n_episodes_eval, horizon=horizon_eval_id, rng=np.random.default_rng(eval_id_rng_seed)
    )
    eval_ood_ds = sample_episodes(
        spec,
        n_episodes=n_episodes_eval,
        horizon=horizon_train,
        rng=np.random.default_rng(eval_ood_rng_seed),
        ood_nuisance_shift=True,
    )

    eval_c5_extrap_ds: Optional[WorldDataset] = None
    c5_ranges: Optional[List[List[float]]] = None
    if world_type == "SOW-1":
        pos_range, neg_range = (2.2, 3.2), (-3.2, -2.2)
        c5_ranges = [list(pos_range), list(neg_range)]
    elif world_type == "SOW-3":
        pos_range, neg_range = (1.8, 2.5), (-2.5, -1.8)
        c5_ranges = [list(pos_range), list(neg_range)]
    else:
        pos_range, neg_range = None, None

    if pos_range is not None and neg_range is not None:
        ds_pos = sample_episodes(
            spec,
            n_episodes=n_episodes_eval // 2,
            horizon=2,
            rng=np.random.default_rng(c5_pos_seed),
            init_u_range=pos_range,
        )
        ds_neg = sample_episodes(
            spec,
            n_episodes=n_episodes_eval // 2,
            horizon=2,
            rng=np.random.default_rng(c5_neg_seed),
            init_u_range=neg_range,
        )
        eval_c5_extrap_ds = _concat_world_datasets(ds_pos, ds_neg)

    recon_meta: Dict[str, Any] = {
        "root_seed": int(root_seed),
        "world_key": world_key,
        "world_type": world_type,
        "obs_noise_std": float(obs_noise_std),
        "n_episodes_train": int(n_episodes_train),
        "horizon_train": int(horizon_train),
        "n_episodes_eval": int(n_episodes_eval),
        "horizon_eval_id": int(horizon_eval_id),
        "spec_seed": spec_seed,
        "train_rng_seed": train_rng_seed,
        "eval_id_rng_seed": eval_id_rng_seed,
        "eval_ood_rng_seed": eval_ood_rng_seed,
        "c5_pos_seed": c5_pos_seed,
        "c5_neg_seed": c5_neg_seed,
        "transfer_rng_seed": transfer_rng_seed,
        "inv_rng_seed": inv_rng_seed,
        "train_u_min": float(np.min(train_ds.canonical_u[:108])),
        "train_u_max": float(np.max(train_ds.canonical_u[:108])),
        "c5_extrap_u0_ranges": c5_ranges,
    }
    return G05WorldBundle(
        root_seed=int(root_seed),
        world_key=world_key,
        world_type=world_type,
        obs_noise_std=float(obs_noise_std),
        spec=spec,
        train_ds=train_ds,
        eval_id_ds=eval_id_ds,
        eval_ood_ds=eval_ood_ds,
        eval_c5_extrap_ds=eval_c5_extrap_ds,
        transfer_rng_seed=transfer_rng_seed,
        inv_rng_seed=inv_rng_seed,
        recon_meta=recon_meta,
    )


def evaluate_observable_cert_on_latent_model(
    model: torch.nn.Module,
    obs_cert: torch.Tensor,
    actions_cert: torch.Tensor,
    cert_cfg: NeuralCOJEPAConfig,
) -> Dict[str, Any]:
    """Evaluates the exact observable DEH certification gate on any latent Aff+(1) neural model."""
    with torch.no_grad():
        if actions_cert.shape[1] < 3:
            return {"valid": False, "reason": "horizon_below_3_for_comp3_cert"}
        a_flat = actions_cert.reshape(-1)
        missing = [a for a in range(cert_cfg.n_actions) if not torch.any(a_flat == a)]
        if missing:
            return {"valid": False, "reason": f"missing_actions:{missing}"}
        z_ep = model.encode(obs_cert)
        terms = compute_deh_loss_from_latent(z_ep, actions_cert, model.slopes(), model.intercepts, cert_cfg)
        z1_var = float(torch.var(z_ep[:, 1:], unbiased=False).item())
        z3_var = float(torch.var(z_ep[:, 3:], unbiased=False).item())
        z0_3 = z_ep[:, :-3].reshape(-1)
        z3_3 = z_ep[:, 3:].reshape(-1)
        z0_3c = z0_3 - torch.mean(z0_3)
        z3_3c = z3_3 - torch.mean(z3_3)
        alpha3 = torch.mean(z0_3c * z3_3c) / (torch.mean(z0_3c ** 2) + cert_cfg.ridge_null)
        e_null_3 = float(
            (torch.mean((z3_3c - alpha3 * z0_3c) ** 2) + cert_cfg.ridge_null * (alpha3 ** 2)).item()
        )
        e_act = float(terms["e_act"].item())
        e_comp3 = float(terms["e_comp3"].item())
        e_null = float(terms["e_null"].item())
        e_no_state = float(terms["e_no_state"].item())
        kurt_z = float(terms["kurt_z"].item())
        deh_loss = float(terms["loss"].item())
        if min(e_null, e_no_state, e_null_3, z1_var, z3_var) < 1e-10 or not math.isfinite(deh_loss):
            return {"valid": False, "reason": "degenerate_observable_denominator"}
        r_null = e_act / e_null
        r_no_state = e_act / e_no_state
        r_comp3_null = e_comp3 / e_null_3
        frac_action_var = e_null / z1_var
        frac_state_var = e_no_state / z1_var
        r2_1step = 1.0 - (e_act / z1_var)
        r2_comp3 = 1.0 - (e_comp3 / z3_var)
        approved = (
            r_null <= cert_cfg.cert_max_r_null
            and r_no_state <= cert_cfg.cert_max_r_no_state
            and r_comp3_null <= cert_cfg.cert_max_r_comp3_null
            and frac_action_var >= cert_cfg.cert_min_frac_action_var
            and frac_state_var >= cert_cfg.cert_min_frac_state_var
            and r2_1step >= cert_cfg.cert_min_r2_1step
            and r2_comp3 >= cert_cfg.cert_min_r2_comp3
            and kurt_z <= cert_cfg.cert_max_kurt
        )
        return {
            "valid": True,
            "approved": bool(approved),
            "deh_loss": deh_loss,
            "r_null": r_null,
            "r_no_state": r_no_state,
            "r_comp3_null": r_comp3_null,
            "frac_action_var": frac_action_var,
            "frac_state_var": frac_state_var,
            "r2_1step": r2_1step,
            "r2_comp3": r2_comp3,
            "kurt_z": kurt_z,
        }


def _abs_corr_safe(a: np.ndarray, b: np.ndarray) -> float:
    return float(coordinate_alignment(a.reshape(-1), b.reshape(-1))["abs_corr"])


class _TransferAdapter:
    """Thin adapter exposing .encode() and .infer_operator_two_pairs() for eval_two_pair_relational_transfer."""

    def __init__(self, model: Any) -> None:
        self._m = model

    def encode(self, x: np.ndarray) -> np.ndarray:
        return self._m.encode_numpy(x)

    def infer_operator_two_pairs(self, x0_a, x1_a, x0_b, x1_b, min_sep: float = 0.15):
        return self._m.infer_operator_two_pairs(x0_a, x1_a, x0_b, x1_b, min_sep=min_sep)


def _prior_fallback_nmse(u_true: np.ndarray, c0: float) -> float:
    v = float(np.var(u_true))
    if v < 1e-10:
        return float("nan")
    return float(np.mean((u_true - c0) ** 2) / v)


def evaluate_neural_latent_arm(
    arm_name: str,
    model: torch.nn.Module,
    bundle: G05WorldBundle,
) -> Dict[str, Any]:
    """Evaluates any fitted latent neural arm (DEH, DEH_NO_KURT, SIGReg, IDM) with ZERO test leakage."""
    n_tr = int(round(0.6 * bundle.train_ds.batch.n_episodes))
    n_sel = int(round(0.2 * bundle.train_ds.batch.n_episodes))
    x_tr_np = bundle.train_ds.batch.obs[:n_tr].reshape(-1, bundle.spec.obs_dim)
    u_tr_np = bundle.train_ds.canonical_u[:n_tr].reshape(-1)
    u_prior_mean = float(np.mean(u_tr_np))

    if not bool(getattr(model, "fitted_", False)):
        return {
            "arm": arm_name,
            "status": "UNAVAILABLE",
            "approved_native": False,
            "approved_matched_kurt8": False,
            "cert_native": {"valid": False, "approved": False, "reason": "unfitted_unavailable"},
            "cert_matched_kurt8": {"valid": False, "approved": False, "reason": "unfitted_unavailable"},
            "abs_corr": 0.0,
            "abs_corr_certified": 0.0,
            "affine_r2": 0.0,
            "slope_mae": float("nan"),
            "echo_abs_corr_max": float("nan"),
            "nuis_static_abs_corr": float("nan"),
            "nuis_osc_abs_corr_max": float("nan"),
            "k1_nmse_raw": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 1], u_prior_mean),
            "k2_nmse_raw": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 2], u_prior_mean),
            "k5_nmse_raw": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 5], u_prior_mean),
            "k8_nmse_raw": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 8], u_prior_mean),
            "k5_nmse_gated": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 5], u_prior_mean),
            "k8_nmse_gated": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 8], u_prior_mean),
            "ood_abs_corr": 0.0,
            "nuis_inv_rmse_std": float("nan"),
            "transfer_nmse_raw": float("nan"),
            "transfer_nmse_gated": float("nan"),
            "c5_extrap_abs_corr": float("nan"),
            "c5_extrap_u_rmse": float("nan"),
            "c5_extrap_k1_nmse": float("nan"),
        }

    # Observable D_cert gate evaluation (both native and matched kurt<=8.0)
    x_cert_t = torch.as_tensor(bundle.train_ds.batch.obs[n_tr + n_sel :], dtype=torch.float32)
    a_cert_t = torch.as_tensor(bundle.train_ds.batch.actions[n_tr + n_sel :], dtype=torch.long)
    matched_cfg = NeuralCOJEPAConfig(obs_dim=bundle.spec.obs_dim, n_actions=bundle.spec.n_actions)
    cert_matched = evaluate_observable_cert_on_latent_model(model, x_cert_t, a_cert_t, matched_cfg)

    if isinstance(model, NeuralCOJEPAG5):
        cert_native = model.evaluate_observable_metrics(x_cert_t, a_cert_t)
        approved_native = bool(cert_native.get("valid", False) and cert_native.get("approved", False))
        status = "APPROVED" if approved_native else ("ABSTAIN" if cert_native.get("valid", False) else "UNAVAILABLE")
    else:
        cert_native = cert_matched
        approved_native = True  # Competitors have no native abstention gate (always act on fitted state)
        status = "FITTED"

    approved_matched_kurt8 = bool(cert_matched.get("valid", False) and cert_matched.get("approved", False))

    # Frozen D_train affine gauge alignment (EVALUATOR_ONLY; NEVER fit on eval sets!)
    z_tr = model.encode_numpy(x_tr_np)
    c1, c0 = fit_affine_gauge_z_to_u(z_tr, u_tr_np)
    z_tr_std = float(np.std(z_tr))

    # ID evaluation
    x_id_flat = bundle.eval_id_ds.batch.obs.reshape(-1, bundle.spec.obs_dim)
    u_id_flat = bundle.eval_id_ds.canonical_u.reshape(-1)
    z_id_flat = model.encode_numpy(x_id_flat)
    align = coordinate_alignment(z_id_flat, u_id_flat)

    echo_corr = max(
        _abs_corr_safe(z_id_flat, bundle.eval_id_ds.echo[:, :, 0]),
        _abs_corr_safe(z_id_flat, bundle.eval_id_ds.echo[:, :, 1]),
    )
    nuis_static_corr = _abs_corr_safe(z_id_flat, bundle.eval_id_ds.nuisance[:, :, 2])
    nuis_osc_corr = max(
        _abs_corr_safe(z_id_flat, bundle.eval_id_ds.nuisance[:, :, 0]),
        _abs_corr_safe(z_id_flat, bundle.eval_id_ds.nuisance[:, :, 1]),
    )

    slope_mae = float("nan")
    if bundle.spec.generators is not None:
        ops = model.get_affine_operators()
        slope_mae = float(np.mean([abs(ops[a].a - bundle.spec.generators[a][0]) for a in range(bundle.spec.n_actions)]))

    k1_raw = eval_latent_rollout_nmse(model.rollout_latent_numpy, c1, c0, bundle.eval_id_ds, k=1)
    k2_raw = eval_latent_rollout_nmse(model.rollout_latent_numpy, c1, c0, bundle.eval_id_ds, k=2)
    k5_raw = eval_latent_rollout_nmse(model.rollout_latent_numpy, c1, c0, bundle.eval_id_ds, k=5)
    k8_raw = eval_latent_rollout_nmse(model.rollout_latent_numpy, c1, c0, bundle.eval_id_ds, k=8)

    use_for_gated = approved_native if isinstance(model, NeuralCOJEPAG5) else True
    k5_gated = k5_raw if use_for_gated else _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 5], c0)
    k8_gated = k8_raw if use_for_gated else _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 8], c0)

    # OOD nuisance shift & fixed-state intervention
    z_ood = model.encode_numpy(bundle.eval_ood_ds.batch.obs.reshape(-1, bundle.spec.obs_dim))
    ood_corr = float(coordinate_alignment(z_ood, bundle.eval_ood_ds.canonical_u.reshape(-1))["abs_corr"])
    nuis_inv = eval_fixed_state_nuisance_invariance(
        model.encode_numpy, z_tr_std, bundle.spec, rng=np.random.default_rng(bundle.inv_rng_seed), ood_shift=True
    )

    # 2-pair relational transfer (SOW-1, SOW-3)
    transfer_raw = float("nan")
    transfer_gated = float("nan")
    if bundle.spec.generators is not None:
        transfer_raw = eval_two_pair_relational_transfer(
            _TransferAdapter(model),
            c1,
            c0,
            bundle.spec,
            rng=np.random.default_rng(bundle.transfer_rng_seed),
            n_trials=40,
        )
        transfer_gated = transfer_raw if use_for_gated else 1.0

    # C5 sensory-support extrapolation (strictly frozen D_train gauge c1, c0 — NEVER refit!)
    c5_corr = float("nan")
    c5_rmse = float("nan")
    c5_k1 = float("nan")
    if bundle.eval_c5_extrap_ds is not None:
        x_c5 = bundle.eval_c5_extrap_ds.batch.obs.reshape(-1, bundle.spec.obs_dim)
        u_c5 = bundle.eval_c5_extrap_ds.canonical_u.reshape(-1)
        z_c5 = model.encode_numpy(x_c5)
        u_pred_c5 = c1 * z_c5 + c0
        c5_corr = float(coordinate_alignment(z_c5, u_c5)["abs_corr"])
        c5_rmse = float(np.sqrt(np.mean((u_c5 - u_pred_c5) ** 2)))
        c5_k1 = eval_latent_rollout_nmse(model.rollout_latent_numpy, c1, c0, bundle.eval_c5_extrap_ds, k=1)

    return {
        "arm": arm_name,
        "status": status,
        "approved_native": bool(approved_native),
        "approved_matched_kurt8": bool(approved_matched_kurt8),
        "cert_native": cert_native,
        "cert_matched_kurt8": cert_matched,
        "gauge_c1": float(c1),
        "gauge_c0": float(c0),
        "abs_corr": float(align["abs_corr"]),
        "abs_corr_certified": float(align["abs_corr"]) if use_for_gated else 0.0,
        "affine_r2": float(align["affine_r2"]),
        "slope_mae": float(slope_mae),
        "echo_abs_corr_max": float(echo_corr),
        "nuis_static_abs_corr": float(nuis_static_corr),
        "nuis_osc_abs_corr_max": float(nuis_osc_corr),
        "k1_nmse_raw": float(k1_raw),
        "k2_nmse_raw": float(k2_raw),
        "k5_nmse_raw": float(k5_raw),
        "k8_nmse_raw": float(k8_raw),
        "k5_nmse_gated": float(k5_gated),
        "k8_nmse_gated": float(k8_gated),
        "ood_abs_corr": float(ood_corr),
        "nuis_inv_rmse_std": float(nuis_inv),
        "transfer_nmse_raw": float(transfer_raw),
        "transfer_nmse_gated": float(transfer_gated),
        "c5_extrap_abs_corr": float(c5_corr),
        "c5_extrap_u_rmse": float(c5_rmse),
        "c5_extrap_k1_nmse": float(c5_k1),
    }


def _train_slice_dataset(train_ds: WorldDataset) -> WorldDataset:
    n_tr = int(round(0.6 * train_ds.batch.n_episodes))
    return WorldDataset(
        batch=EpisodeBatch(
            obs=train_ds.batch.obs[:n_tr],
            actions=train_ds.batch.actions[:n_tr],
            n_actions=train_ds.batch.n_actions,
        ),
        raw_s=train_ds.raw_s[:n_tr],
        canonical_u=train_ds.canonical_u[:n_tr],
        nuisance=train_ds.nuisance[:n_tr],
        echo=train_ds.echo[:n_tr],
    )


def evaluate_direct_mlp_arm(
    model: NeuralDirectMLP,
    bundle: G05WorldBundle,
) -> Dict[str, Any]:
    """Evaluates NeuralDirectMLP observation rollouts in canonical u-space via D_train oracle decoder."""
    train_slice = _train_slice_dataset(bundle.train_ds)
    u_prior_mean = float(np.mean(train_slice.canonical_u))
    if not bool(getattr(model, "fitted_", False)):
        return {
            "arm": "NEURAL_DIRECT_MLP",
            "status": "UNAVAILABLE",
            "k1_nmse_raw": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 1], u_prior_mean),
            "k2_nmse_raw": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 2], u_prior_mean),
            "k5_nmse_raw": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 5], u_prior_mean),
            "k8_nmse_raw": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 8], u_prior_mean),
            "k5_nmse_gated": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 5], u_prior_mean),
            "k8_nmse_gated": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 8], u_prior_mean),
            "c5_extrap_k1_nmse": float("nan"),
        }

    fmap, w, u_m, _ = fit_oracle_obs_to_u_decoder(train_slice)

    def _rollout_nmse(ds: WorldDataset, k: int) -> float:
        x0 = ds.batch.obs[:, 0, :]
        act_seq = ds.batch.actions[:, :k]
        x_pred_k = model.predict_obs_rollout(x0, act_seq)[:, -1, :]
        u_pred_k = fmap.transform(x_pred_k) @ w + u_m
        u_true_k = ds.canonical_u[:, k]
        return float(np.mean((u_true_k - u_pred_k) ** 2) / max(float(np.var(u_true_k)), 1e-10))

    k1 = _rollout_nmse(bundle.eval_id_ds, 1)
    k2 = _rollout_nmse(bundle.eval_id_ds, 2)
    k5 = _rollout_nmse(bundle.eval_id_ds, 5)
    k8 = _rollout_nmse(bundle.eval_id_ds, 8)
    c5_k1 = _rollout_nmse(bundle.eval_c5_extrap_ds, 1) if bundle.eval_c5_extrap_ds is not None else float("nan")
    return {
        "arm": "NEURAL_DIRECT_MLP",
        "status": "FITTED",
        "k1_nmse_raw": float(k1),
        "k2_nmse_raw": float(k2),
        "k5_nmse_raw": float(k5),
        "k8_nmse_raw": float(k8),
        "k5_nmse_gated": float(k5),
        "k8_nmse_gated": float(k8),
        "c5_extrap_k1_nmse": float(c5_k1),
    }


def evaluate_nongrad_reference(
    enable_stage2: bool,
    bundle: G05WorldBundle,
) -> Dict[str, Any]:
    """Runs frozen Phase 1A COJEPALearner (ACOR-V3 or Stage-2-removed B2) with ZERO gradient steps."""
    ref_name = "NONGRAD_ACOR_V3" if enable_stage2 else "NONGRAD_ACOR_V3_NO_STAGE2"
    learner = COJEPALearner(enable_stage2=enable_stage2, seed=LEARNER_FIXED_SEED_G5)
    diag = learner.fit(bundle.train_ds.batch)

    n_tr = int(round(0.6 * bundle.train_ds.batch.n_episodes))
    tr_idx = learner.train_ep_indices_ if learner.train_ep_indices_ is not None else np.arange(n_tr)
    x_tr_np = bundle.train_ds.batch.obs[tr_idx].reshape(-1, bundle.spec.obs_dim)
    u_tr_np = bundle.train_ds.canonical_u[tr_idx].reshape(-1)
    u_prior_mean = float(np.mean(u_tr_np))

    if diag.status == "UNAVAILABLE":
        return {
            "arm": ref_name,
            "status": "UNAVAILABLE",
            "approved_native": False,
            "use_stage2_selected": False,
            "abs_corr": 0.0,
            "abs_corr_certified": 0.0,
            "slope_mae": float("nan"),
            "echo_abs_corr_max": float("nan"),
            "nuis_static_abs_corr": float("nan"),
            "k5_nmse_raw": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 5], u_prior_mean),
            "k5_nmse_gated": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 5], u_prior_mean),
            "k8_nmse_raw": _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 8], u_prior_mean),
            "nuis_inv_rmse_std": float("nan"),
            "transfer_nmse_raw": float("nan"),
            "c5_extrap_abs_corr": float("nan"),
            "c5_extrap_u_rmse": float("nan"),
            "c5_extrap_k1_nmse": float("nan"),
        }

    approved = diag.status == "APPROVED"
    z_tr = learner.encode(x_tr_np)
    c1, c0 = fit_affine_gauge_z_to_u(z_tr, u_tr_np)
    z_tr_std = float(np.std(z_tr))

    x_id_flat = bundle.eval_id_ds.batch.obs.reshape(-1, bundle.spec.obs_dim)
    u_id_flat = bundle.eval_id_ds.canonical_u.reshape(-1)
    z_id = learner.encode(x_id_flat)
    align = coordinate_alignment(z_id, u_id_flat)

    slope_mae = float("nan")
    if bundle.spec.generators is not None:
        slope_mae = float(
            np.mean([abs(learner.operators_[a].a - bundle.spec.generators[a][0]) for a in range(bundle.spec.n_actions)])
        )
    k5_raw = eval_latent_rollout_nmse(learner.rollout_latent, c1, c0, bundle.eval_id_ds, k=5)
    k8_raw = eval_latent_rollout_nmse(learner.rollout_latent, c1, c0, bundle.eval_id_ds, k=8)
    k5_gated = k5_raw if approved else _prior_fallback_nmse(bundle.eval_id_ds.canonical_u[:, 5], c0)
    nuis_inv = eval_fixed_state_nuisance_invariance(
        learner.encode, z_tr_std, bundle.spec, rng=np.random.default_rng(bundle.inv_rng_seed), ood_shift=True
    )
    transfer_raw = float("nan")
    if bundle.spec.generators is not None:
        transfer_raw = eval_two_pair_relational_transfer(
            learner, c1, c0, bundle.spec, rng=np.random.default_rng(bundle.transfer_rng_seed), n_trials=40
        )

    c5_corr, c5_rmse, c5_k1 = float("nan"), float("nan"), float("nan")
    if bundle.eval_c5_extrap_ds is not None:
        z_c5 = learner.encode(bundle.eval_c5_extrap_ds.batch.obs.reshape(-1, bundle.spec.obs_dim))
        u_c5 = bundle.eval_c5_extrap_ds.canonical_u.reshape(-1)
        c5_corr = float(coordinate_alignment(z_c5, u_c5)["abs_corr"])
        c5_rmse = float(np.sqrt(np.mean((u_c5 - (c1 * z_c5 + c0)) ** 2)))
        c5_k1 = eval_latent_rollout_nmse(learner.rollout_latent, c1, c0, bundle.eval_c5_extrap_ds, k=1)

    return {
        "arm": ref_name,
        "status": diag.status,
        "approved_native": bool(approved),
        "use_stage2_selected": bool(learner.use_stage2_),
        "abs_corr": float(align["abs_corr"]),
        "abs_corr_certified": float(align["abs_corr"]) if approved else 0.0,
        "slope_mae": float(slope_mae),
        "echo_abs_corr_max": max(
            _abs_corr_safe(z_id, bundle.eval_id_ds.echo[:, :, 0]),
            _abs_corr_safe(z_id, bundle.eval_id_ds.echo[:, :, 1]),
        ),
        "nuis_static_abs_corr": _abs_corr_safe(z_id, bundle.eval_id_ds.nuisance[:, :, 2]),
        "k5_nmse_raw": float(k5_raw),
        "k5_nmse_gated": float(k5_gated),
        "k8_nmse_raw": float(k8_raw),
        "nuis_inv_rmse_std": float(nuis_inv),
        "transfer_nmse_raw": float(transfer_raw),
        "c5_extrap_abs_corr": float(c5_corr),
        "c5_extrap_u_rmse": float(c5_rmse),
        "c5_extrap_k1_nmse": float(c5_k1),
    }


def save_checkpoint_bundle(
    ckpt_path: Path,
    *,
    arm_name: str,
    model: torch.nn.Module,
    fit_diagnostics: Dict[str, Any],
    start_histories: List[Dict[str, Any]],
    recon_meta: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    executed_steps: int,
) -> str:
    """Saves a self-contained .pt checkpoint bundle and returns its SHA-256 hex digest."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ops_dict = None
    if bool(getattr(model, "fitted_", False)) and hasattr(model, "get_affine_operators"):
        ops = model.get_affine_operators()
        ops_dict = {int(a): {"a": float(op.a), "b": float(op.b)} for a, op in ops.items()}
    payload = {
        "schema_version": "g05_checkpoint_v1",
        "arm_name": arm_name,
        "model_class": model.__class__.__name__,
        "fitted": bool(getattr(model, "fitted_", False)),
        "executed_steps": int(executed_steps),
        "config": asdict(model.cfg),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "affine_operators": ops_dict,
        "fit_diagnostics": fit_diagnostics,
        "start_histories": start_histories,
        "recon_meta": recon_meta,
        "eval_metrics": eval_metrics,
    }
    torch.save(payload, ckpt_path)
    return hashlib.sha256(ckpt_path.read_bytes()).hexdigest()


def _instantiate_model_from_checkpoint(payload: Dict[str, Any]) -> torch.nn.Module:
    arm = str(payload["arm_name"])
    cfg_dict = dict(payload["config"])
    if arm in ("NEURAL_DEH_CO_JEPA", "NEURAL_DEH_NO_KURT"):
        mod: torch.nn.Module = NeuralCOJEPAG5(NeuralCOJEPAConfig(**cfg_dict))
    elif arm == "NEURAL_SIGREG_JEPA":
        mod = NeuralSIGRegJEPA(NeuralBaselineConfig(**cfg_dict))
    elif arm == "NEURAL_IDM_JEPA":
        mod = NeuralIDMJEPA(NeuralBaselineConfig(**cfg_dict))
    elif arm == "NEURAL_DIRECT_MLP":
        mod = NeuralDirectMLP(NeuralBaselineConfig(**cfg_dict))
    else:
        raise ValueError(f"Unknown checkpoint arm_name: {arm}")
    mod.load_state_dict(payload["state_dict"])
    mod.fitted_ = bool(payload["fitted"])
    return mod


def reload_and_reevaluate_checkpoint(ckpt_path: Path) -> Dict[str, Any]:
    """Independent ZERO-gradient-step reload & re-evaluation of a saved G-MIXDOG-05 .pt checkpoint."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mod = _instantiate_model_from_checkpoint(payload)
    rm = payload["recon_meta"]
    bundle = build_g05_world_bundle(
        root_seed=int(rm["root_seed"]),
        world_key=str(rm["world_key"]),
        n_episodes_train=int(rm["n_episodes_train"]),
        horizon_train=int(rm["horizon_train"]),
        n_episodes_eval=int(rm["n_episodes_eval"]),
        horizon_eval_id=int(rm["horizon_eval_id"]),
    )
    arm = str(payload["arm_name"])
    if arm == "NEURAL_DIRECT_MLP":
        re_eval = evaluate_direct_mlp_arm(mod, bundle)  # type: ignore[arg-type]
    else:
        re_eval = evaluate_neural_latent_arm(arm, mod, bundle)

    stored = payload["eval_metrics"]
    max_abs_diff = 0.0
    mismatched_keys: List[str] = []
    for k, v_ref in stored.items():
        v_new = re_eval.get(k)
        if isinstance(v_ref, (int, float)) and not isinstance(v_ref, bool):
            if not (isinstance(v_new, (int, float)) and not isinstance(v_new, bool)):
                mismatched_keys.append(k)
                continue
            if math.isnan(v_ref) and math.isnan(v_new):
                continue
            if not (math.isfinite(v_ref) and math.isfinite(v_new)):
                mismatched_keys.append(k)
                continue
            d = abs(float(v_ref) - float(v_new))
            if d > max_abs_diff:
                max_abs_diff = d
            if d > 1e-6:
                mismatched_keys.append(k)
        elif isinstance(v_ref, (bool, str)):
            if v_new != v_ref:
                mismatched_keys.append(k)
        elif v_ref is None:
            if v_new is not None:
                mismatched_keys.append(k)

    return {
        "checkpoint_path": str(ckpt_path),
        "arm_name": arm,
        "root_seed": int(rm["root_seed"]),
        "world_key": str(rm["world_key"]),
        "matched": len(mismatched_keys) == 0,
        "max_abs_diff": max_abs_diff,
        "mismatched_keys": mismatched_keys,
        "reevaluated_metrics": re_eval,
    }


# ---------- Statistics & Preregistered Adjudicators (Smoke + DEV P1ST-G5-H1..H5) ----------

def _to_float_or_nan(v: Any) -> float:
    if v is None:
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def sanitize_json_strict(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_strict(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def bootstrap_mean_ci(values: Sequence[Any], n_boot: int = 2000, seed: int = 20261202) -> Dict[str, Any]:
    raw = np.asarray([_to_float_or_nan(v) for v in values], dtype=np.float64)
    n_total = int(raw.size)
    arr = raw[np.isfinite(raw)]
    n_valid = int(arr.size)
    if n_valid == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "n": 0,
            "n_total": n_total,
            "has_missing": True,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_valid, size=(n_boot, n_valid))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": n_valid,
        "n_total": n_total,
        "has_missing": bool(n_valid < n_total),
    }


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Dict[str, Any]:
    if n <= 0:
        return {"rate": float("nan"), "k": 0, "n": 0, "ci_lo": float("nan"), "ci_hi": float("nan")}

    def binom_upper(p: float, k_v: int) -> float:
        return sum(math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j)) for j in range(k_v, n + 1))

    def binom_lower(p: float, k_v: int) -> float:
        return sum(math.comb(n, j) * (p ** j) * ((1.0 - p) ** (n - j)) for j in range(0, k_v + 1))

    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            m = 0.5 * (a + b)
            if binom_upper(m, k) < alpha / 2.0:
                a = m
            else:
                b = m
        lo = 0.5 * (a + b)
    if k == n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            m = 0.5 * (a + b)
            if binom_lower(m, k) < alpha / 2.0:
                b = m
            else:
                a = m
        hi = 0.5 * (a + b)
    return {"rate": float(k / n), "k": int(k), "n": int(n), "ci_lo": float(lo), "ci_hi": float(hi)}


def paired_diff(cand: Sequence[Any], base: Sequence[Any]) -> List[float]:
    return [
        float(c - b) if (math.isfinite(c) and math.isfinite(b)) else float("nan")
        for c, b in ((_to_float_or_nan(x), _to_float_or_nan(y)) for x, y in zip(cand, base))
    ]


def paired_rel_change(cand: Sequence[Any], base: Sequence[Any]) -> List[float]:
    out: List[float] = []
    for x, y in zip(cand, base):
        c, b = _to_float_or_nan(x), _to_float_or_nan(y)
        if not (math.isfinite(c) and math.isfinite(b)):
            out.append(float("nan"))
        elif abs(b) <= 1e-10:
            out.append(0.0 if abs(c) <= 1e-10 else float("inf"))
        else:
            out.append(float((c - b) / abs(b)))
    return out


def _complete(m: Dict[str, Any]) -> bool:
    return (
        not bool(m.get("has_missing", True))
        and int(m.get("n", 0)) > 0
        and math.isfinite(_to_float_or_nan(m.get("mean")))
        and math.isfinite(_to_float_or_nan(m.get("ci_lo")))
        and math.isfinite(_to_float_or_nan(m.get("ci_hi")))
    )


def check_smoke_pass_criteria(
    smoke_payload: Dict[str, Any],
    ledger_check: Dict[str, Any],
    ckpt_roundtrip_ok: bool,
) -> Dict[str, Any]:
    """Preregistered operational & gradient-propagation smoke pass gate (seed 1102025, 18 runs)."""
    roots = smoke_payload.get("roots", [])
    n_runs = 0
    all_moved = True
    all_grad_pos = True
    sow1_arms_checked = 0
    all_finite_sow1 = True
    sow4_ok = False
    for r in roots:
        for wkey, wrec in r.get("worlds", {}).items():
            if wkey == "SOW4_negative_H9":
                sow4_ok = len(wrec.get("neural_arms", {})) == 3
            for arm_name, arec in wrec.get("neural_arms", {}).items():
                n_runs += 1
                hists = arec.get("start_histories", [])
                if not hists or not any(_to_float_or_nan(h.get("param_delta_l2")) > 1e-4 for h in hists):
                    all_moved = False
                if not hists or not any(_to_float_or_nan(h.get("max_grad_norm")) > 0.0 for h in hists):
                    all_grad_pos = False
                if wkey == "SOW1_sig001":
                    sow1_arms_checked += 1
                    ev = arec.get("eval_metrics", {})
                    if arm_name == "NEURAL_DIRECT_MLP":
                        if not math.isfinite(_to_float_or_nan(ev.get("k5_nmse_raw"))):
                            all_finite_sow1 = False
                    else:
                        if not (
                            math.isfinite(_to_float_or_nan(ev.get("abs_corr")))
                            and math.isfinite(_to_float_or_nan(ev.get("k5_nmse_raw")))
                        ):
                            all_finite_sow1 = False
    all_finite_sow1 = bool(all_finite_sow1 and sow1_arms_checked == 5)

    smoke_cpu_h = float(smoke_payload.get("measured_cpu_hours_total", float("inf")))
    projected_25_roots_cpu_h = 25.0 * smoke_cpu_h
    criteria = {
        "exact_18_runs_12600_steps": (n_runs == 18 and int(ledger_check.get("mode_steps", -1)) == 12600),
        "ledger_consistent": bool(ledger_check.get("consistent", False)),
        "single_thread_verified": int(smoke_payload.get("torch_num_threads", -1)) == 1,
        "all_18_models_real_param_update": bool(all_moved),
        "all_18_models_nonzero_grad_norm": bool(all_grad_pos),
        "checkpoint_roundtrip_exact": bool(ckpt_roundtrip_ok),
        "projected_25_roots_cpu_below_075h": bool(projected_25_roots_cpu_h < 0.75),
        "sow1_finite_and_sow4_executed": bool(all_finite_sow1 and sow4_ok),
    }
    return {
        "passed": all(criteria.values()),
        "criteria": criteria,
        "smoke_cpu_hours": round(smoke_cpu_h, 6),
        "projected_25_roots_cpu_hours": round(projected_25_roots_cpu_h, 6),
    }


def _collect_arm_series(
    roots: List[Dict[str, Any]],
    world_key: str,
    arm_name: str,
    is_nongrad: bool = False,
) -> List[Dict[str, Any]]:
    group_key = "nongrad_refs" if is_nongrad else "neural_arms"
    out: List[Dict[str, Any]] = []
    for r in roots:
        rec = r["worlds"][world_key][group_key][arm_name]
        out.append(rec if is_nongrad else rec["eval_metrics"])
    return out


def _summarize_world_arm(series: List[Dict[str, Any]], is_direct: bool = False) -> Dict[str, Any]:
    n = len(series)
    if is_direct:
        n_unavail = sum(1 for s in series if s.get("status") == "UNAVAILABLE")
        return {
            "n_roots": n,
            "unavailable_count": n_unavail,
            "k1_nmse": bootstrap_mean_ci([s.get("k1_nmse_raw") for s in series]),
            "k5_nmse": bootstrap_mean_ci([s.get("k5_nmse_raw") for s in series]),
            "k8_nmse": bootstrap_mean_ci([s.get("k8_nmse_raw") for s in series]),
            "c5_extrap_k1_nmse": bootstrap_mean_ci([s.get("c5_extrap_k1_nmse") for s in series]),
        }

    approved_flags = [bool(s.get("approved_native", False)) for s in series]
    matched_kurt8_flags = [bool(s.get("approved_matched_kurt8", False)) for s in series]
    abstain_count = sum(1 for s in series if s.get("status") == "ABSTAIN")
    unavail_count = sum(1 for s in series if s.get("status") == "UNAVAILABLE")
    approved_rows = [s for s, ok in zip(series, approved_flags) if ok]
    kurt_vals = [_to_float_or_nan((s.get("cert_matched_kurt8") or {}).get("kurt_z")) for s in series]

    return {
        "n_roots": n,
        "approved_native": clopper_pearson_ci(sum(approved_flags), n),
        "approved_matched_kurt8": clopper_pearson_ci(sum(matched_kurt8_flags), n),
        "abstain_count": abstain_count,
        "unavailable_count": unavail_count,
        "all_roots": {
            "abs_corr_raw": bootstrap_mean_ci([s.get("abs_corr") for s in series]),
            "abs_corr_certified": bootstrap_mean_ci([s.get("abs_corr_certified") for s in series]),
            "slope_mae_raw": bootstrap_mean_ci([s.get("slope_mae") for s in series]),
            "k5_nmse_raw": bootstrap_mean_ci([s.get("k5_nmse_raw") for s in series]),
            "k5_nmse_gated": bootstrap_mean_ci([s.get("k5_nmse_gated") for s in series]),
            "k8_nmse_raw": bootstrap_mean_ci([s.get("k8_nmse_raw") for s in series]),
            "k8_nmse_gated": bootstrap_mean_ci([s.get("k8_nmse_gated") for s in series]),
            "ood_abs_corr": bootstrap_mean_ci([s.get("ood_abs_corr") for s in series]),
            "nuis_inv_rmse_std": bootstrap_mean_ci([s.get("nuis_inv_rmse_std") for s in series]),
            "transfer_nmse_raw": bootstrap_mean_ci([s.get("transfer_nmse_raw") for s in series]),
            "transfer_nmse_gated": bootstrap_mean_ci([s.get("transfer_nmse_gated") for s in series]),
            "echo_abs_corr_max": bootstrap_mean_ci([s.get("echo_abs_corr_max") for s in series]),
            "nuis_static_abs_corr": bootstrap_mean_ci([s.get("nuis_static_abs_corr") for s in series]),
            "c5_extrap_abs_corr": bootstrap_mean_ci([s.get("c5_extrap_abs_corr") for s in series]),
            "c5_extrap_u_rmse": bootstrap_mean_ci([s.get("c5_extrap_u_rmse") for s in series]),
            "c5_extrap_k1_nmse": bootstrap_mean_ci([s.get("c5_extrap_k1_nmse") for s in series]),
            "cert_kurt_z": bootstrap_mean_ci(kurt_vals),
            "kurt_gt_65_count": sum(1 for v in kurt_vals if math.isfinite(v) and v > 6.5),
            "kurt_gt_80_count": sum(1 for v in kurt_vals if math.isfinite(v) and v > 8.0),
        },
        "approved_only": {
            "n_approved": len(approved_rows),
            "abs_corr": bootstrap_mean_ci([s.get("abs_corr") for s in approved_rows]),
            "slope_mae": bootstrap_mean_ci([s.get("slope_mae") for s in approved_rows]),
            "k5_nmse": bootstrap_mean_ci([s.get("k5_nmse_raw") for s in approved_rows]),
            "k8_nmse": bootstrap_mean_ci([s.get("k8_nmse_raw") for s in approved_rows]),
            "c5_extrap_abs_corr": bootstrap_mean_ci([s.get("c5_extrap_abs_corr") for s in approved_rows]),
        },
    }


def adjudicate_g05_dev(dev_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Frozen preregistered P1ST-G5-H1..H5 adjudicator + full comparative diagnostic tables."""
    roots = dev_payload["roots"]
    summaries: Dict[str, Dict[str, Any]] = {}
    for wkey, _, _ in WORLD_SPECS_ORDER:
        summaries[wkey] = {}
        first_w = roots[0]["worlds"][wkey]
        for arm in first_w["neural_arms"]:
            s = _collect_arm_series(roots, wkey, arm, is_nongrad=False)
            summaries[wkey][arm] = _summarize_world_arm(s, is_direct=(arm == "NEURAL_DIRECT_MLP"))
        for ref in first_w.get("nongrad_refs", {}):
            s = _collect_arm_series(roots, wkey, ref, is_nongrad=True)
            summaries[wkey][ref] = _summarize_world_arm(s, is_direct=False)

    # --- P1ST-G5-H1: SOW1_sig001 recovery & neural competitor superiority ---
    deh_s1 = _collect_arm_series(roots, "SOW1_sig001", "NEURAL_DEH_CO_JEPA")
    sig_s1 = _collect_arm_series(roots, "SOW1_sig001", "NEURAL_SIGREG_JEPA")
    idm_s1 = _collect_arm_series(roots, "SOW1_sig001", "NEURAL_IDM_JEPA")
    dmlp_s1 = _collect_arm_series(roots, "SOW1_sig001", "NEURAL_DIRECT_MLP")
    ng_s1 = _collect_arm_series(roots, "SOW1_sig001", "NONGRAD_ACOR_V3", is_nongrad=True)

    h1_app = summaries["SOW1_sig001"]["NEURAL_DEH_CO_JEPA"]["approved_native"]
    h1_corr = summaries["SOW1_sig001"]["NEURAL_DEH_CO_JEPA"]["all_roots"]["abs_corr_raw"]
    h1_slope = summaries["SOW1_sig001"]["NEURAL_DEH_CO_JEPA"]["all_roots"]["slope_mae_raw"]
    h1_vs_sig_corr = bootstrap_mean_ci(paired_diff([x["abs_corr"] for x in deh_s1], [x["abs_corr"] for x in sig_s1]))
    h1_vs_sig_inv = bootstrap_mean_ci(
        paired_rel_change([x["nuis_inv_rmse_std"] for x in deh_s1], [x["nuis_inv_rmse_std"] for x in sig_s1])
    )
    h1_vs_idm_corr = bootstrap_mean_ci(paired_diff([x["abs_corr"] for x in deh_s1], [x["abs_corr"] for x in idm_s1]))
    h1_vs_idm_echo = bootstrap_mean_ci(
        paired_diff([x["echo_abs_corr_max"] for x in deh_s1], [x["echo_abs_corr_max"] for x in idm_s1])
    )
    h1_vs_dmlp_k5 = bootstrap_mean_ci(
        paired_rel_change([x["k5_nmse_gated"] for x in deh_s1], [x["k5_nmse_raw"] for x in dmlp_s1])
    )
    h1_vs_ng_slope = bootstrap_mean_ci(paired_diff([x["slope_mae"] for x in deh_s1], [x["slope_mae"] for x in ng_s1]))

    h1_beats_sig = (_complete(h1_vs_sig_corr) and h1_vs_sig_corr["ci_lo"] > 0.0) or (
        _complete(h1_vs_sig_inv) and h1_vs_sig_inv["ci_hi"] < 0.0
    )
    h1_beats_idm = (_complete(h1_vs_idm_corr) and h1_vs_idm_corr["ci_lo"] > 0.0) or (
        _complete(h1_vs_idm_echo) and h1_vs_idm_echo["ci_hi"] < 0.0
    )
    h1_beats_dmlp = _complete(h1_vs_dmlp_k5) and h1_vs_dmlp_k5["ci_hi"] < 0.0
    h1_supported = bool(
        h1_app["rate"] >= 0.85
        and h1_app["ci_lo"] >= 0.65
        and _complete(h1_corr)
        and h1_corr["mean"] >= 0.90
        and _complete(h1_slope)
        and h1_slope["mean"] <= 0.06
        and h1_beats_sig
        and h1_beats_idm
        and h1_beats_dmlp
    )

    # --- P1ST-G5-H2: SOW3_atanh_H8 slope recovery & improvement over Phase 1A ACOR-V3 ---
    deh_s3 = _collect_arm_series(roots, "SOW3_atanh_H8", "NEURAL_DEH_CO_JEPA")
    ng_s3 = _collect_arm_series(roots, "SOW3_atanh_H8", "NONGRAD_ACOR_V3", is_nongrad=True)
    h2_app = summaries["SOW3_atanh_H8"]["NEURAL_DEH_CO_JEPA"]["approved_native"]
    h2_corr = summaries["SOW3_atanh_H8"]["NEURAL_DEH_CO_JEPA"]["all_roots"]["abs_corr_raw"]
    h2_slope = summaries["SOW3_atanh_H8"]["NEURAL_DEH_CO_JEPA"]["all_roots"]["slope_mae_raw"]
    h2_vs_ng_slope = bootstrap_mean_ci(paired_diff([x["slope_mae"] for x in deh_s3], [x["slope_mae"] for x in ng_s3]))
    h2_supported = bool(
        h2_app["rate"] >= 0.85
        and h2_app["ci_lo"] >= 0.65
        and _complete(h2_corr)
        and h2_corr["mean"] >= 0.90
        and _complete(h2_slope)
        and h2_slope["mean"] <= 0.08
        and _complete(h2_vs_ng_slope)
        and h2_vs_ng_slope["ci_hi"] < 0.0
    )

    # --- P1ST-G5-H3: SOW1_sig008_H10 stability & N-C3 diagnostic ---
    deh_n8 = _collect_arm_series(roots, "SOW1_sig008_H10", "NEURAL_DEH_CO_JEPA")
    dmlp_n8 = _collect_arm_series(roots, "SOW1_sig008_H10", "NEURAL_DIRECT_MLP")
    ng_n8 = _collect_arm_series(roots, "SOW1_sig008_H10", "NONGRAD_ACOR_V3", is_nongrad=True)
    b2_n8 = _collect_arm_series(roots, "SOW1_sig008_H10", "NONGRAD_ACOR_V3_NO_STAGE2", is_nongrad=True)
    h3_app = summaries["SOW1_sig008_H10"]["NEURAL_DEH_CO_JEPA"]["approved_native"]
    h3_k5_gated = summaries["SOW1_sig008_H10"]["NEURAL_DEH_CO_JEPA"]["all_roots"]["k5_nmse_gated"]
    h3_k5_approved = summaries["SOW1_sig008_H10"]["NEURAL_DEH_CO_JEPA"]["approved_only"]["k5_nmse"]
    h3_vs_dmlp_k5 = bootstrap_mean_ci(
        paired_rel_change([x["k5_nmse_gated"] for x in deh_n8], [x["k5_nmse_raw"] for x in dmlp_n8])
    )
    h3_vs_ng_k5 = bootstrap_mean_ci(
        paired_rel_change([x["k5_nmse_gated"] for x in deh_n8], [x["k5_nmse_gated"] for x in ng_n8])
    )
    h3_vs_b2_k5 = bootstrap_mean_ci(
        paired_rel_change([x["k5_nmse_gated"] for x in deh_n8], [x["k5_nmse_gated"] for x in b2_n8])
    )
    h3_supported = bool(
        h3_app["rate"] >= 0.75
        and h3_app["ci_lo"] >= 0.55
        and _complete(h3_vs_dmlp_k5)
        and h3_vs_dmlp_k5["ci_hi"] < 0.0
        and _complete(h3_k5_approved)
        and h3_k5_approved["max"] < 0.80
    )

    # --- P1ST-G5-H4: SOW4_negative_H9 self-falsification & positive coverage ---
    deh_s4 = _collect_arm_series(roots, "SOW4_negative_H9", "NEURAL_DEH_CO_JEPA")
    sig_s4 = _collect_arm_series(roots, "SOW4_negative_H9", "NEURAL_SIGREG_JEPA")
    idm_s4 = _collect_arm_series(roots, "SOW4_negative_H9", "NEURAL_IDM_JEPA")
    h4_abstain = clopper_pearson_ci(sum(1 for x in deh_s4 if not bool(x["approved_native"])), len(deh_s4))
    h4_abstain_only = clopper_pearson_ci(sum(1 for x in deh_s4 if x.get("status") == "ABSTAIN"), len(deh_s4))
    h4_unavailable_count = sum(1 for x in deh_s4 if x.get("status") == "UNAVAILABLE")
    pos_approved_total = (
        h1_app["k"] + h2_app["k"] + h3_app["k"]
    )
    pos_n_total = h1_app["n"] + h2_app["n"] + h3_app["n"]
    h4_pos_cov = clopper_pearson_ci(pos_approved_total, pos_n_total)
    h4_supported = bool(
        h4_abstain["rate"] >= 0.85
        and h4_abstain["ci_lo"] >= 0.65
        and h4_pos_cov["rate"] >= 0.80
        and h4_pos_cov["ci_lo"] >= 0.69
    )

    # --- P1ST-G5-H5: Kurtosis hinge ablation — decoupled objective effect vs gate effect ---
    pos_worlds = ("SOW1_sig001", "SOW1_sig008_H10", "SOW3_atanh_H8")
    deh_pos = [x for w in pos_worlds for x in _collect_arm_series(roots, w, "NEURAL_DEH_CO_JEPA")]
    nk_pos = [x for w in pos_worlds for x in _collect_arm_series(roots, w, "NEURAL_DEH_NO_KURT")]
    h5_corr_diff = bootstrap_mean_ci(paired_diff([x["abs_corr"] for x in deh_pos], [x["abs_corr"] for x in nk_pos]))
    h5_k5_rel = bootstrap_mean_ci(paired_rel_change([x["k5_nmse_raw"] for x in deh_pos], [x["k5_nmse_raw"] for x in nk_pos]))
    deh_kurts = [_to_float_or_nan((x.get("cert_matched_kurt8") or {}).get("kurt_z")) for x in deh_pos]
    nk_kurts = [_to_float_or_nan((x.get("cert_matched_kurt8") or {}).get("kurt_z")) for x in nk_pos]
    deh_kurt_gt8 = sum(1 for v in deh_kurts if math.isfinite(v) and v > 8.0)
    nk_kurt_gt8 = sum(1 for v in nk_kurts if math.isfinite(v) and v > 8.0)
    deh_max_kurt = max((v for v in deh_kurts if math.isfinite(v)), default=float("nan"))
    nk_max_kurt = max((v for v in nk_kurts if math.isfinite(v)), default=float("nan"))
    nk_gate_flip_count = sum(
        1 for x in nk_pos if bool(x["approved_native"]) and not bool(x["approved_matched_kurt8"])
    )
    deh_app_rate_72 = sum(1 for x in deh_pos if bool(x["approved_native"])) / max(1, len(deh_pos))
    nk_matched_app_rate_72 = sum(1 for x in nk_pos if bool(x["approved_matched_kurt8"])) / max(1, len(nk_pos))
    h5_kurt_gt8_reduced = bool(nk_kurt_gt8 > deh_kurt_gt8)
    h5_max_kurt_reduced = bool(math.isfinite(deh_max_kurt) and math.isfinite(nk_max_kurt) and deh_max_kurt < nk_max_kurt)
    h5_k5_improved = bool(_complete(h5_k5_rel) and h5_k5_rel["ci_hi"] < 0.0)
    tail_or_rollout_benefit = h5_kurt_gt8_reduced or h5_max_kurt_reduced or h5_k5_improved
    non_inferior = (
        _complete(h5_corr_diff)
        and h5_corr_diff["ci_lo"] >= -0.02
        and (deh_app_rate_72 - nk_matched_app_rate_72) >= -0.05
    )
    h5_supported = bool(tail_or_rollout_benefit and non_inferior)

    verdicts = {
        "P1ST-G5-H1": {
            "verdict": "SUPPORTED" if h1_supported else "NOT_SUPPORTED",
            "approval": h1_app,
            "all_roots_abs_corr": h1_corr,
            "all_roots_slope_mae": h1_slope,
            "vs_sigreg_corr_diff": h1_vs_sig_corr,
            "vs_sigreg_nuis_inv_rel": h1_vs_sig_inv,
            "vs_idm_corr_diff": h1_vs_idm_corr,
            "vs_idm_echo_diff": h1_vs_idm_echo,
            "vs_direct_mlp_k5_rel": h1_vs_dmlp_k5,
            "vs_nongrad_acor_slope_diff": h1_vs_ng_slope,
            "subgates": {
                "beats_sigreg": h1_beats_sig,
                "beats_idm": h1_beats_idm,
                "beats_direct_mlp": h1_beats_dmlp,
            },
        },
        "P1ST-G5-H2": {
            "verdict": "SUPPORTED" if h2_supported else "NOT_SUPPORTED",
            "approval": h2_app,
            "all_roots_abs_corr": h2_corr,
            "all_roots_slope_mae": h2_slope,
            "vs_nongrad_acor_slope_diff": h2_vs_ng_slope,
        },
        "P1ST-G5-H3": {
            "verdict": "SUPPORTED" if h3_supported else "NOT_SUPPORTED",
            "approval": h3_app,
            "all_roots_k5_nmse_gated": h3_k5_gated,
            "approved_only_k5_nmse": h3_k5_approved,
            "vs_direct_mlp_k5_rel": h3_vs_dmlp_k5,
            "vs_nongrad_acor_k5_rel": h3_vs_ng_k5,
            "vs_nongrad_b2_no_stage2_k5_rel": h3_vs_b2_k5,
            "nc3_echo_abs_corr_max": summaries["SOW1_sig008_H10"]["NEURAL_DEH_CO_JEPA"]["all_roots"]["echo_abs_corr_max"],
        },
        "P1ST-G5-H4": {
            "verdict": "SUPPORTED" if h4_supported else "NOT_SUPPORTED",
            "sow4_deh_abstain": h4_abstain,
            "sow4_deh_abstain_only": h4_abstain_only,
            "sow4_deh_unavailable_count": h4_unavailable_count,
            "positive_72_coverage": h4_pos_cov,
            "sow4_sigreg_posthoc_false_approval": clopper_pearson_ci(
                sum(1 for x in sig_s4 if bool(x["approved_matched_kurt8"])), len(sig_s4)
            ),
            "sow4_idm_posthoc_false_approval": clopper_pearson_ci(
                sum(1 for x in idm_s4 if bool(x["approved_matched_kurt8"])), len(idm_s4)
            ),
        },
        "P1ST-G5-H5": {
            "verdict": "SUPPORTED" if h5_supported else "NOT_SUPPORTED",
            "triggered_subconditions": {
                "kurt_gt8_reduced": h5_kurt_gt8_reduced,
                "max_kurt_reduced": h5_max_kurt_reduced,
                "k5_nmse_raw_improved": h5_k5_improved,
            },
            "objective_effect_matched_gate": {
                "corr_diff_deh_minus_nokurt": h5_corr_diff,
                "k5_nmse_rel_deh_vs_nokurt": h5_k5_rel,
                "deh_kurt_gt8_count_of_72": deh_kurt_gt8,
                "nokurt_kurt_gt8_count_of_72": nk_kurt_gt8,
                "deh_max_kurt": deh_max_kurt,
                "nokurt_max_kurt": nk_max_kurt,
                "deh_approval_rate_72": deh_app_rate_72,
                "nokurt_matched_kurt8_approval_rate_72": nk_matched_app_rate_72,
            },
            "gate_effect_same_nokurt_weights": {
                "nokurt_native_inf_approved_72": sum(1 for x in nk_pos if bool(x["approved_native"])),
                "nokurt_matched_kurt8_approved_72": sum(1 for x in nk_pos if bool(x["approved_matched_kurt8"])),
                "gate_only_abstain_flips_72": nk_gate_flip_count,
            },
        },
    }
    supported_count = sum(1 for v in verdicts.values() if v["verdict"] == "SUPPORTED")
    return {
        "supported_count": supported_count,
        "total_hypotheses": len(verdicts),
        "verdicts": verdicts,
        "world_arm_summaries": summaries,
    }
