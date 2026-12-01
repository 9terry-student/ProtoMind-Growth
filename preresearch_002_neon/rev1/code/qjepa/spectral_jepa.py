"""NOUS-QJEPA Rev 1 Core Module 1: Action-Causal & Coupled-Influence Spectral JEPA.

Pure CORE module (zero imports of world, evaluator, or experiment scripts).
Implements closed-form (0-gradient) spectral realization of the reconstructed JEPA principle:
  - Operates on UNKNOWN, arbitrarily mixed, noisy, distractor-filled sensory vectors o_t in R^D
    (no known channel meanings, no human-given input/output channel separation, no evaluator targets).
  - Expels slow persistent uncontrollable distractors (solving PR001 V6a without task labels!)
    via Action-Intervention Variance Excess (Delta Sigma_act) + C-JEPA Multi-Step Coupled-Influence
    (Sigma_coup) + Conditional Innovation Whitening (LeJEPA isotropic geometry).
  - Supports Knowledge-Conditioned Latent Learning: given crystallized concepts z^K, learns the
    free plastic fiber z^free conditionally independent of z^K while enabling nonlinear/bilinear
    interaction with z^K in the joint latent transition predictor.
  - Extracts action-conditioned behavioral operators directly inside learned latent space.
"""
from __future__ import annotations
import numpy as np


def _sym(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


def _whiten_projector(X: np.ndarray, reg: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean and regularized whitening transform W_wh such that Cov((X-mu) @ W_wh) ~= I."""
    mu = X.mean(axis=0)
    Xc = X - mu
    C = _sym((Xc.T @ Xc) / max(len(X), 1))
    tr = float(np.trace(C)) / max(C.shape[0], 1)
    C_reg = C + max(reg * tr, 1e-6) * np.eye(C.shape[0])
    eigvals, eigvecs = np.linalg.eigh(C_reg)
    eigvals = np.maximum(eigvals, 1e-8)
    W_wh = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return mu, W_wh, C_reg


def fit_passive_jepa_spectral(O_cur: np.ndarray, O_nxt: np.ndarray, d_z: int) -> dict:
    """Vanilla passive self-predictive JEPA (closed-form whitened CCA / SFA).

    Maximizes temporal predictability ||P z_t - z_{t+1}||^-2 under isotropic whitening (no action contrast).
    Used as direct scientific control demonstrating slow-distractor capture (PR001 V6a).
    """
    mu, W_wh, _ = _whiten_projector(O_cur)
    X0 = (O_cur - mu) @ W_wh
    X1 = (O_nxt - mu) @ W_wh
    C01 = (X0.T @ X1) / max(len(X0), 1)
    M = _sym(C01 @ C01.T)
    evals, evecs = np.linalg.eigh(M)
    idx = np.argsort(-evals)[:d_z]
    U = evecs[:, idx]
    W_enc = W_wh @ U  # (D, d_z), orthonormal in whitened sensory metric (LeJEPA isotropic!)
    Z0 = (O_cur - mu) @ W_enc
    Z1 = (O_nxt - mu) @ W_enc
    P_pass = np.linalg.lstsq(Z0, Z1, rcond=None)[0]
    return dict(mu=mu, W_enc=W_enc, evals=evals[idx], P_pass=P_pass, d_z=d_z)


def fit_action_causal_qjepa(
    O_cur: np.ndarray,
    A_cur: np.ndarray,
    O_nxt: np.ndarray,
    d_z: int,
    n_actions: int,
    gamma_coup: float = 0.6,
    Z_known_cur: np.ndarray | None = None,
    reg: float = 1e-3,
) -> dict:
    """Reconstructed Action-Causal + Coupled-Influence Spectral JEPA (NOUS-QJEPA closed-form).

    Pure embodied self-supervision (zero evaluator labels, zero channel names):
      1. Whiten sensory observations (or conditional innovation residual given Z_known_cur,
         enforcing LeJEPA conditional isotropic geometry!).
      2. Compute Action-Intervention Difference Operator:
           Delta_Sigma_act = sum_a p(a) Cov(E[x_{t+1} | x_t, a] - E[x_{t+1} | x_t])
         Slow uncontrollable distractors have identical transition regardless of action a -> ZERO eigenvalue!
      3. Identify action-controllable subspace Z_ctrl from leading modes of Delta_Sigma_act.
      4. Compute C-JEPA Multi-Step Coupled-Influence Operator:
           Sigma_coup = Cov(x_t, z_{t+1}^ctrl_innov) @ Cov(z_{t+1}^ctrl_innov)^-1 @ Cov(z_{t+1}^ctrl_innov, x_t)
         Captures autonomous/passive latent factors ONLY IF they causally modulate controllable dynamics!
      5. Joint generalized eigenproblem recovers both controllable AND causally coupled latents
         up to orthogonal transform O(d_z) while expelling disconnected distractors!
    """
    N, D = O_cur.shape
    mu, W_wh, _ = _whiten_projector(O_cur, reg=reg)
    X0 = (O_cur - mu) @ W_wh
    X1 = (O_nxt - mu) @ W_wh

    # If crystallized knowledge coordinates Z_known_cur are provided, project out linear redundancy
    # ONLY from the encoding basis search (conditional innovation independence for z^free!)
    if Z_known_cur is not None and Z_known_cur.shape[1] > 0:
        Zk = np.asarray(Z_known_cur, dtype=float)
        Zk_c = Zk - Zk.mean(axis=0)
        B_k = np.linalg.lstsq(Zk_c, X0, rcond=None)[0]
        X0_free = X0 - Zk_c @ B_k
        B_k1 = np.linalg.lstsq(Zk_c, X1, rcond=None)[0]
        X1_free = X1 - Zk_c @ B_k1
    else:
        X0_free = X0
        X1_free = X1

    # Step 1: Fit passive predictor E[x_{t+1} | x_t] and action-conditioned predictors E[x_{t+1} | x_t, a]
    # Add intercept to capture action-induced mean shifts (additive impulses!) AND action-modulated rotations!
    X0_aug = np.c_[np.ones(N), X0]
    G_all = X0_aug.T @ X0_aug + (reg * N + 1.0) * np.eye(D + 1)
    P_passive = np.linalg.solve(G_all, X0_aug.T @ X1_free)
    pred_passive = X0_aug @ P_passive

    Delta_act = np.zeros((D, D))
    pred_act_all = np.zeros_like(X1_free)
    for a in range(n_actions):
        idx = np.flatnonzero(A_cur == a)
        if len(idx) < 4:
            pred_act_all[idx] = pred_passive[idx]
            continue
        Xa = X0_aug[idx]
        Ya = X1_free[idx]
        Ga = Xa.T @ Xa + (reg * len(idx) + 1.0) * np.eye(D + 1)
        Pa = np.linalg.solve(Ga, Xa.T @ Ya)
        pa_pred = Xa @ Pa
        pred_act_all[idx] = pa_pred
        diff = pa_pred - pred_passive[idx]
        # Both next-state action-effect variance (in X1) AND source-state modulation sensitivity (in X0)
        # Note: diff is in target space X1; map symmetrically via both next-state effect covariance and
        # action-differential regression cross-covariance!
        Delta_act += (len(idx) / N) * ((diff.T @ diff) / len(idx))
        # Also measure which X0 directions drive differential action outcomes (dP_a = Pa[1:] - P_passive[1:])
        dPa = Pa[1:] - P_passive[1:]  # (D, D): row i = how X0_i modulates action-specific shift
        Delta_act += (len(idx) / N) * (dPa @ dPa.T)
    Delta_act = _sym(Delta_act)

    # Step 2: Preliminary action-controllable subspace (top modes with significant action variance)
    ev_a, U_a = np.linalg.eigh(Delta_act)
    ord_a = np.argsort(-ev_a)
    ev_a = np.maximum(ev_a[ord_a], 0.0)
    U_a = U_a[:, ord_a]
    # Keep top d_ctrl modes carrying meaningful action-intervention variance
    d_ctrl = max(1, min(d_z, int(np.sum(ev_a > 0.08 * max(ev_a[0], 1e-8)))))
    U_ctrl = U_a[:, :d_ctrl]

    # Step 3: C-JEPA Coupled-Influence Operator!
    # Which directions in X0_free predict the next-step transition of Z_ctrl (beyond trivial self-persistence)?
    Z1_ctrl = X1_free @ U_ctrl
    # Remove self-prediction from Z0_ctrl alone to isolate CROSS-FACTOR causal couplings!
    Z0_ctrl = X0_free @ U_ctrl
    P_self = np.linalg.lstsq(np.c_[np.ones(N), Z0_ctrl], Z1_ctrl, rcond=None)[0]
    Z1_ctrl_innov = Z1_ctrl - np.c_[np.ones(N), Z0_ctrl] @ P_self
    # Cross-covariance between full sensory X0_free and controllable innovations (within each action)
    Sigma_coup = np.zeros((D, D))
    for a in range(n_actions):
        idx = np.flatnonzero(A_cur == a)
        if len(idx) < 4:
            continue
        C_xz = (X0_free[idx].T @ Z1_ctrl_innov[idx]) / len(idx)  # (D, d_ctrl)
        Sigma_coup += (len(idx) / N) * (C_xz @ C_xz.T)
    Sigma_coup = _sym(Sigma_coup)

    # Step 4: Joint Action-Causal + Coupled-Influence Spectral Score
    M_joint = _sym(Delta_act + gamma_coup * Sigma_coup)
    evals, evecs = np.linalg.eigh(M_joint)
    top = np.argsort(-evals)[:d_z]
    U_z = evecs[:, top]
    W_enc = W_wh @ U_z  # (D, d_z)

    # Fit action-conditioned latent dynamics M_a in learned latent space (for latent rollouts & concepts!)
    Z0 = (O_cur - mu) @ W_enc
    Z1 = (O_nxt - mu) @ W_enc
    # Combine with Z_known_cur if present for joint predictor
    Z0_full = np.hstack([Z_known_cur, Z0]) if (Z_known_cur is not None and Z_known_cur.shape[1] > 0) else Z0
    Z0_f_aug = np.c_[np.ones(N), Z0_full]
    M_actions = {}
    for a in range(n_actions):
        idx = np.flatnonzero(A_cur == a)
        if len(idx) < 3:
            M_actions[a] = np.zeros((Z0_f_aug.shape[1], d_z))
            continue
        Ga = Z0_f_aug[idx].T @ Z0_f_aug[idx] + 1e-2 * np.eye(Z0_f_aug.shape[1])
        M_actions[a] = np.linalg.solve(Ga, Z0_f_aug[idx].T @ Z1[idx])

    return dict(
        mu=mu,
        W_enc=W_enc,
        evals=evals[top],
        evals_all=evals[::-1],
        d_z=d_z,
        d_ctrl=d_ctrl,
        M_actions=M_actions,
    )


def encode_latent(enc: dict, O: np.ndarray) -> np.ndarray:
    return (O - enc["mu"]) @ enc["W_enc"]


def predict_latent_step(enc: dict, Z_cur: np.ndarray, A_cur: np.ndarray, Z_known_cur: np.ndarray | None = None) -> np.ndarray:
    Z_in = np.hstack([Z_known_cur, Z_cur]) if (Z_known_cur is not None and Z_known_cur.shape[1] > 0) else Z_cur
    Z_aug = np.c_[np.ones(len(Z_in)), Z_in]
    out = np.zeros((len(Z_in), enc["d_z"]))
    for a, Ma in enc["M_actions"].items():
        idx = np.flatnonzero(A_cur == a)
        if len(idx) > 0:
            out[idx] = Z_aug[idx] @ Ma
    return out
