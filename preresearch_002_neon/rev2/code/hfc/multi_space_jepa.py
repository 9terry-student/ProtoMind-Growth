"""NOUS-HFC Rev 2 Core Module 3: Two-Tier Multi-Space JEPA (Shared Causal Trunk + Local Cell Spaces).

Pure CORE module (zero imports of world, evaluator, run scripts, or torch).
Redesigns JEPA's role (Section 4):
  - Tier 1 (Shared Action-Causal + C-JEPA Backbone): strips high-dimensional slow distractors (rho=0.985)
    from unlabeled scrambled sensory streams WITHOUT human channel labels or evaluator rewards.
  - Tier 2 (Local Heterogeneous Cell JEPA Spaces): each specialist/cell learns its OWN local predictive
    representation (arbitrary dim d_k, arbitrary local coordinate frame) conditioned on upstream certified cells.
  - JEPA Structural Residual Detector: detects persistent, action-coupled unexplained structure (NOT raw noise!)
    to autonomously trigger new Concept Cell spawning!
"""
from __future__ import annotations
import numpy as np


def fit_shared_action_causal_jepa(
    obs: np.ndarray,
    actions: np.ndarray,
    d_ctrl: int = 3,
    d_coup: int = 1,
    ridge: float = 1e-3,
) -> dict:
    """Tier-1 Shared Action-Causal + C-JEPA Backbone (closed-form, 0 gradient steps).

    Extracts:
      - W_ctrl (D x d_ctrl): action-intervention excess variance subspace (expels slow distractors!)
      - W_coup (D x d_coup): C-JEPA coupled-influence subspace (recovers passive modulators of active dynamics!)
    """
    O = np.asarray(obs, float)
    a = np.asarray(actions, int).ravel()
    T = len(a)
    O_t = O[:T]
    O_tp1 = O[1 : T + 1]
    D = O.shape[1]

    mu = O_t.mean(axis=0)
    Ot = O_t - mu[None, :]
    Otp1 = O_tp1 - mu[None, :]

    # 1. Marginal 1-step linear predictor residual covariance (action-agnostic)
    G_m = Ot.T @ Ot + ridge * T * np.eye(D)
    A_m = np.linalg.solve(G_m, Ot.T @ Otp1)
    R_m = Otp1 - Ot @ A_m
    Sig_marg = (R_m.T @ R_m) / max(T, 1)

    # 2. Action-conditioned 1-step predictor residual covariance
    uniq_a = np.unique(a)
    Sig_cond = np.zeros((D, D))
    R_cond_all = np.zeros_like(Otp1)
    for act in uniq_a:
        ix = np.where(a == act)[0]
        if len(ix) < 3:
            continue
        Xa = np.hstack([Ot[ix], np.ones((len(ix), 1))])
        Ga = Xa.T @ Xa + ridge * len(ix) * np.eye(D + 1)
        Ga[-1, -1] = 1e-6
        Ba = np.linalg.solve(Ga, Xa.T @ Otp1[ix])
        Ra = Otp1[ix] - Xa @ Ba
        R_cond_all[ix] = Ra
        Sig_cond += (len(ix) / T) * ((Ra.T @ Ra) / max(len(ix), 1))

    # Action-intervention excess covariance: exact zero on disconnected slow distractors!
    Delta_act = 0.5 * ((Sig_marg - Sig_cond) + (Sig_marg - Sig_cond).T)
    eigvals, eigvecs = np.linalg.eigh(Delta_act)
    order = np.argsort(eigvals)[::-1]
    d_c = min(d_ctrl, D)
    W_ctrl = eigvecs[:, order[:d_c]]

    # 3. C-JEPA Coupled-Influence Subspace (recovers passive causes modulating controllable dynamics!)
    if d_coup > 0 and d_c < D:
        Z_ctrl = Ot @ W_ctrl
        Z_ctrl_tp1 = Otp1 @ W_ctrl
        # Residual of Z_ctrl predicted only from Z_ctrl & action
        E_ctrl = np.zeros_like(Z_ctrl_tp1)
        for act in uniq_a:
            ix = np.where(a == act)[0]
            if len(ix) < 3:
                continue
            Za = np.hstack([Z_ctrl[ix], np.ones((len(ix), 1))])
            Ba = np.linalg.solve(Za.T @ Za + 1e-3 * np.eye(d_c + 1), Za.T @ Z_ctrl_tp1[ix])
            E_ctrl[ix] = Z_ctrl_tp1[ix] - Za @ Ba

        # Orthogonal complement observations O_perp
        O_perp = Ot - Z_ctrl @ W_ctrl.T
        # Coupled-influence cross-covariance (linear + bilinear modulation proxy E_ctrl * Z_ctrl)
        E_aug_list = [E_ctrl]
        for j in range(d_c):
            E_aug_list.append(E_ctrl * Z_ctrl[:, j : j + 1])
        E_aug = np.hstack(E_aug_list)
        E_aug = E_aug - E_aug.mean(axis=0, keepdims=True)
        C_pe = (O_perp.T @ E_aug) / max(T, 1)
        C_ee = (E_aug.T @ E_aug) / max(T, 1) + 1e-2 * np.eye(E_aug.shape[1])
        Sig_coup = C_pe @ np.linalg.solve(C_ee, C_pe.T)
        Sig_coup = 0.5 * (Sig_coup + Sig_coup.T)
        # Deflate W_ctrl directions strictly
        P_perp = np.eye(D) - W_ctrl @ W_ctrl.T
        Sig_coup = P_perp @ Sig_coup @ P_perp
        ev_c, evec_c = np.linalg.eigh(Sig_coup)
        ord_c = np.argsort(ev_c)[::-1]
        d_cp = min(d_coup, D - d_c)
        W_coup = evec_c[:, ord_c[:d_cp]]
        W_shared = np.hstack([W_ctrl, W_coup])
    else:
        W_coup = np.zeros((D, 0))
        W_shared = W_ctrl

    # Orthonormalize W_shared
    W_shared, _ = np.linalg.qr(W_shared)
    d_tot = W_shared.shape[1]
    return dict(
        mean=mu,
        W_ctrl=W_ctrl,
        W_coup=W_coup,
        W_shared=W_shared,
        latent_dim=d_tot,
        action_eigvals=eigvals[order[:d_c]].tolist(),
        active_flops_per_step=int(2 * D * d_tot),
        param_count=int(D * d_tot + D),
    )


def encode_shared_jepa(backbone: dict, obs: np.ndarray) -> np.ndarray:
    O = np.atleast_2d(np.asarray(obs, float))
    return (O - backbone["mean"][None, :]) @ backbone["W_shared"]


def jepa_structural_residual_score(
    Z: np.ndarray,
    residual: np.ndarray,
    window_split: float = 0.7,
) -> dict:
    """JEPA Structural Residual Detector: separates LEARNABLE nonlinear/stateful structure in `residual`
    from pure irreducible white noise!

    Checks whether a lightweight nonlinear/state probe on Z strictly reduces forward held-out variance
    of `residual` (zero task labels; strictly internal self-supervision!).
    """
    Z = np.atleast_2d(np.asarray(Z, float))
    r = np.asarray(residual, float).ravel()
    T, d = Z.shape
    split = max(int(window_split * T), 12)
    r_tr, r_va = r[:split], r[split:]
    var_va = max(float(np.var(r_va)), 1e-10)

    # Probe 1: Bilinear pairwise interactions z_i * z_j
    pairs = []
    pair_names = []
    for i in range(d):
        for j in range(i, d):
            pairs.append(Z[:, i] * Z[:, j])
            pair_names.append((i, j))
    if pairs:
        Fb = np.column_stack(pairs + [np.ones(T)])
        wb = np.linalg.solve(Fb[:split].T @ Fb[:split] + 1e-2 * np.eye(Fb.shape[1]), Fb[:split].T @ r_tr)
        mse_b = float(np.mean((r_va - Fb[split:] @ wb) ** 2))
        gain_bilin = max(0.0, 1.0 - mse_b / var_va)
    else:
        gain_bilin = 0.0

    # Probe 2: Temporal autocorrelation / stateful memory in residual (lag-1 predictable energy)
    if len(r_va) > 3:
        r_lag_tr = r_tr[:-1]
        r_nxt_tr = r_tr[1:]
        rho_est = float(np.dot(r_lag_tr, r_nxt_tr) / max(float(np.dot(r_lag_tr, r_lag_tr)), 1e-8))
        rho_est = float(np.clip(rho_est, -0.98, 0.98))
        mse_ar = float(np.mean((r_va[1:] - rho_est * r_va[:-1]) ** 2))
        gain_state = max(0.0, 1.0 - mse_ar / max(float(np.var(r_va[1:])), 1e-10))
    else:
        gain_state = 0.0

    return dict(
        gain_bilinear=float(gain_bilin),
        gain_stateful=float(gain_state),
        max_structural_gain=float(max(gain_bilin, gain_state)),
        should_spawn=bool(max(gain_bilin, gain_state) > 0.12),
        suggested_kind="event_latch" if gain_state > gain_bilin else "bilinear_rel",
    )
