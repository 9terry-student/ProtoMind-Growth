"""EVALUATOR_ONLY evaluation metrics for Phase 1 Single-Tool CO-JEPA (P1ST-001).

Evaluates:
1. Canonical coordinate alignment: |corr(z, u)| and affine fit R^2(u | z) (gauge-invariant).
2. Operator slope recovery error: MAE(|A_hat - gamma_true|).
3. OOD Nuisance Shift invariance: |corr(z, u)| and k-step rollout NMSE under shifted nuisance P(nu).
4. Multi-step compositional rollout NMSE at k = 2, 5, 10 (in evaluator canonical u-space via
   affine gauge alignment fitted ONLY on training/reference observations — never test outputs!).
5. Algebraic law discovery F1 across identities, inverses, commuting/non-commuting pairs,
   and 2-step word equivalences, PLUS independent empirical verification on unseen states.
6. 2-pair relational transfer NMSE for unseen held-out affine actions.
7. Finite-horizon goal planning success rate and canonical u error.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Set, Tuple
import numpy as np

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.core.types import AffineOperator
from .baselines_nongrad import AblationUnconstrainedCausalJEPA, DirectKernelPredictor
from .scalar_worlds import (
    WorldDataset,
    WorldSpec,
    ground_truth_algebraic_relations,
    render_observation,
    sample_episodes,
    step_canonical_state,
    _u_to_raw_s,
    _echo_from_action,
    _step_nuisance,
)


def fit_affine_gauge_z_to_u(z_ref: np.ndarray, u_ref: np.ndarray) -> Tuple[float, float]:
    """Fits u ~ c1 * z + c0 on reference points (EVALUATOR_ONLY gauge alignment)."""
    zm = float(np.mean(z_ref))
    um = float(np.mean(u_ref))
    vz = float(np.mean((z_ref - zm) ** 2))
    if vz < 1e-12:
        return 0.0, um
    c1 = float(np.mean((z_ref - zm) * (u_ref - um))) / vz
    c0 = um - c1 * zm
    return c1, c0


def coordinate_alignment(z: np.ndarray, u: np.ndarray) -> Dict[str, float]:
    if float(np.std(z)) < 1e-10 or float(np.std(u)) < 1e-10:
        return {"abs_corr": 0.0, "affine_r2": 0.0}
    r = float(np.corrcoef(z, u)[0, 1])
    if not np.isfinite(r):
        return {"abs_corr": 0.0, "affine_r2": 0.0}
    return {"abs_corr": abs(r), "affine_r2": float(r * r)}


def slope_recovery_mae(model: COJEPALearner, spec: WorldSpec) -> float:
    assert spec.generators is not None
    errs = [
        abs(model.operators_[a].a - spec.generators[a][0])
        for a in range(spec.n_actions)
    ]
    return float(np.mean(errs))


def eval_latent_rollout_nmse(
    model_rollout_fn,
    c1: float,
    c0: float,
    dataset: WorldDataset,
    k: int,
    decode_fn=None,
) -> float:
    """Evaluates k-step latent rollout mapped to canonical u via fixed training decoder."""
    x0 = dataset.batch.obs[:, 0, :]
    act_seq = dataset.batch.actions[:, :k]
    u_true_k = dataset.canonical_u[:, k]
    z_pred_k = model_rollout_fn(x0, act_seq)
    u_pred_k = decode_fn(z_pred_k) if decode_fn is not None else (c1 * z_pred_k + c0)
    var_u = float(np.var(u_true_k))
    if var_u < 1e-10:
        return float("nan")
    return float(np.mean((u_true_k - u_pred_k) ** 2) / var_u)


def fit_oracle_obs_to_u_decoder(train_ds: WorldDataset) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """EVALUATOR_ONLY kernel decoder x -> u used strictly to score DirectKernelPredictor's x-rollout."""
    x = train_ds.batch.obs.reshape(-1, train_ds.batch.obs_dim)
    u = train_ds.canonical_u.reshape(-1)
    rng = np.random.default_rng(12345)
    from mixdog_phase1_single_tool.core.co_jepa_acor import GeneralRKHSFeatureMap

    fmap = GeneralRKHSFeatureMap(n_landmarks=64, max_pca_dim=48)
    fmap.fit(x, rng)
    psi = fmap.transform(x)
    p = psi.shape[1]
    u_m = float(np.mean(u))
    gram = (psi.T @ psi) / float(psi.shape[0]) + 1e-4 * np.eye(p)
    w = np.linalg.solve(gram, (psi.T @ (u - u_m)) / float(psi.shape[0]))
    return fmap, w, u_m, 0.0


def eval_direct_rollout_nmse(
    direct_model: DirectKernelPredictor,
    oracle_decoder,
    dataset: WorldDataset,
    k: int,
) -> float:
    fmap, w, u_m, _ = oracle_decoder
    x0 = dataset.batch.obs[:, 0, :]
    act_seq = dataset.batch.actions[:, :k]
    u_true_k = dataset.canonical_u[:, k]
    x_pred_k = direct_model.rollout_obs(x0, act_seq)
    u_pred_k = fmap.transform(x_pred_k) @ w + u_m
    var_u = float(np.var(u_true_k))
    return float(np.mean((u_true_k - u_pred_k) ** 2) / max(var_u, 1e-10))


def _set_f1(pred: Set, truth: Set) -> float:
    if len(pred) == 0 and len(truth) == 0:
        return 1.0
    if len(pred) == 0 or len(truth) == 0:
        return 0.0
    tp = len(pred & truth)
    prec = tp / float(len(pred))
    rec = tp / float(len(truth))
    if prec + rec == 0.0:
        return 0.0
    return float(2.0 * prec * rec / (prec + rec))


def eval_algebraic_laws(
    model: COJEPALearner,
    spec: WorldSpec,
    tol: float = 0.12,
    rng: np.random.Generator | None = None,
) -> Dict[str, float]:
    """Evaluates F1 on discovered algebraic laws + independent empirical verification on unseen states."""
    gt = ground_truth_algebraic_relations(spec)
    rel = model.discover_algebraic_relations(tol=tol)

    f1_id = _set_f1(set(rel.identities), gt["identities"])
    f1_inv = _set_f1(set(rel.inverse_pairs), gt["inverse_pairs"])
    f1_comm = _set_f1(set(rel.commuting_pairs), gt["commuting_pairs"])
    f1_noncomm = _set_f1(set(rel.non_commuting_pairs), gt["non_commuting_pairs"])
    pred_w2 = {(w1, w2) for w1, w2, _ in rel.word2_equivalences}
    f1_w2 = _set_f1(pred_w2, gt["word2_equivalences"])

    # Independent empirical cross-check on unseen states for discovered commuting pairs
    emp_comm_err = 0.0
    if len(rel.commuting_pairs) > 0:
        r_gen = np.random.default_rng(777) if rng is None else rng
        u_probe = r_gen.uniform(-1.0, 1.0, size=64)
        errs = []
        for a, b in rel.commuting_pairs:
            u_ab = step_canonical_state(spec, step_canonical_state(spec, u_probe, np.full(64, a)), np.full(64, b))
            u_ba = step_canonical_state(spec, step_canonical_state(spec, u_probe, np.full(64, b)), np.full(64, a))
            errs.append(float(np.sqrt(np.mean((u_ab - u_ba) ** 2))))
        emp_comm_err = float(np.mean(errs))

    macro_f1 = float(np.mean([f1_id, f1_inv, f1_comm, f1_noncomm, f1_w2]))
    return {
        "f1_identity": f1_id,
        "f1_inverse": f1_inv,
        "f1_commuting": f1_comm,
        "f1_non_commuting": f1_noncomm,
        "f1_word2_equiv": f1_w2,
        "macro_f1": macro_f1,
        "empirical_comm_u_rmse": emp_comm_err,
    }


def eval_two_pair_relational_transfer(
    model,
    c1: float,
    c0: float,
    spec: WorldSpec,
    rng: np.random.Generator,
    n_trials: int = 40,
    min_sep: float = 0.15,
    decode_fn=None,
) -> float:
    """Evaluates 2-pair relational transfer for UNSEEN held-out affine actions (gamma_new, delta_new).

    Calls model.infer_operator_two_pairs(x0_a, x1_a, x0_b, x1_b, min_sep=min_sep) directly.
    If the model abstains (None due to |dz| < min_sep), predicts the uninformative training-prior
    constant decode(0.0) (NEVER evaluator truth u_src[2]!).
    """
    sq_errs = []
    u3_list = []
    prior_u = float(decode_fn(np.array([0.0]))[0]) if decode_fn is not None else float(c0)
    for _ in range(n_trials):
        g_new = float(rng.uniform(0.75, 1.25))
        d_new = float(rng.uniform(-0.4, 0.4))
        u0_a = float(rng.uniform(-0.7, -0.15))
        u0_b = float(rng.uniform(0.15, 0.7))
        u2 = float(rng.uniform(-0.6, 0.6))

        u_src = np.array([u0_a, u0_b, u2])
        u_dst = g_new * u_src + d_new
        s_src = _u_to_raw_s(spec.world_type, u_src)
        s_dst = _u_to_raw_s(spec.world_type, u_dst)

        nu_src = rng.normal(0.0, 1.0, size=(3, 4))
        nu_dst = rng.normal(0.0, 1.0, size=(3, 4))
        ec_src = _echo_from_action(rng.integers(0, spec.n_actions, size=3))
        ec_dst = _echo_from_action(rng.integers(0, spec.n_actions, size=3))

        x_src = render_observation(spec, s_src, nu_src, ec_src, rng)
        x_dst = render_observation(spec, s_dst, nu_dst, ec_dst, rng)

        op = model.infer_operator_two_pairs(
            x_src[0], x_dst[0], x_src[1], x_dst[1], min_sep=min_sep
        )
        if op is None:
            u3_pred = prior_u
        else:
            z2 = float(model.encode(x_src[2:3])[0])
            z3_pred = float(op.apply(np.array([z2]))[0])
            u3_pred = (
                float(decode_fn(np.array([z3_pred]))[0])
                if decode_fn is not None
                else float(c1 * z3_pred + c0)
            )
        sq_errs.append(float((u_dst[2] - u3_pred) ** 2))
        u3_list.append(u_dst[2])

    var_u3 = float(np.var(u3_list))
    return float(np.mean(sq_errs) / max(var_u3, 1e-10))


def eval_fixed_state_nuisance_invariance(
    model_encode_fn,
    z_train_std: float,
    spec: WorldSpec,
    rng: np.random.Generator,
    n_states: int = 128,
    ood_shift: bool = True,
) -> float:
    """Direct causal purification test (D2.2, addresses Counterexample C7).

    Holds true tool state u strictly fixed while drawing two independent (nu, echo)
    realizations (one in-distribution, one OOD shifted if ood_shift=True), and
    measures code change in the frozen training gauge: RMSE(z_1 - z_2) / std(z_train).
    """
    u = rng.uniform(-0.65, 0.65, size=n_states)
    s = _u_to_raw_s(spec.world_type, u)

    nu1 = rng.normal(0.0, 1.0, size=(n_states, 4))
    ec1 = _echo_from_action(rng.integers(0, spec.n_actions, size=n_states), phase_shift=0.0)
    x1 = render_observation(spec, s, nu1, ec1, rng, noise_std_override=0.0)

    scale = 2.0 if ood_shift else 1.0
    shift = 1.5 if ood_shift else 0.0
    ph = 1.0 if ood_shift else 0.0
    nu2 = scale * rng.normal(0.0, 1.0, size=(n_states, 4))
    nu2[:, 2] += shift
    ec2 = _echo_from_action(rng.integers(0, spec.n_actions, size=n_states), phase_shift=ph)
    x2 = render_observation(spec, s, nu2, ec2, rng, noise_std_override=0.0)

    z1 = model_encode_fn(x1)
    z2 = model_encode_fn(x2)
    rmse = float(np.sqrt(np.mean((z1 - z2) ** 2)))
    return float(rmse / max(float(z_train_std), 1e-10))


def eval_goal_planning(
    model: COJEPALearner,
    spec: WorldSpec,
    rng: np.random.Generator,
    n_trials: int = 40,
    plan_len: int = 3,
    goal_tol_u: float = 0.15,
) -> Dict[str, float]:
    """Tests finite-horizon reachable goal planning purely via learned latent operators."""
    u_errs = []
    rand_u_errs = []
    successes = 0
    for _ in range(n_trials):
        u_start = float(rng.uniform(-0.6, 0.6))
        true_word = rng.integers(0, spec.n_actions, size=plan_len)
        u_cur = np.array([u_start])
        for a in true_word:
            u_cur = step_canonical_state(spec, u_cur, np.array([a]))
        u_goal = float(u_cur[0])

        nu0 = rng.normal(0.0, 1.0, size=(2, 4))
        ec0 = _echo_from_action(rng.integers(0, spec.n_actions, size=2))
        s_pair = _u_to_raw_s(spec.world_type, np.array([u_start, u_goal]))
        x_pair = render_observation(spec, s_pair, nu0, ec0, rng)

        plan_seq, _ = model.plan_action_sequence(x_pair[0], x_pair[1], max_len=plan_len)

        # Execute planned actions in true environment
        u_exec = np.array([u_start])
        for a in plan_seq:
            u_exec = step_canonical_state(spec, u_exec, np.array([a]))
        err = abs(float(u_exec[0]) - u_goal)
        u_errs.append(err)
        if err <= goal_tol_u:
            successes += 1

        # Random baseline word of same length
        rand_word = rng.integers(0, spec.n_actions, size=plan_len)
        u_rand = np.array([u_start])
        for a in rand_word:
            u_rand = step_canonical_state(spec, u_rand, np.array([a]))
        rand_u_errs.append(abs(float(u_rand[0]) - u_goal))

    return {
        "plan_u_mae": float(np.mean(u_errs)),
        "random_u_mae": float(np.mean(rand_u_errs)),
        "plan_success_rate": float(successes / float(n_trials)),
    }
