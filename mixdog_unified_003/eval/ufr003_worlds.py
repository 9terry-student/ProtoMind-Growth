from __future__ import annotations

"""Evaluator-only scientific test worlds for UFR-003 (Studies U3-1 through U3-5).

NEVER imported by mixdog_unified_003/core/ (strictly enforced by P0 AST test).
Every world uses fresh independent seeds (999001-999499) disjoint from all prior studies
and protected confirmation seeds.
"""

from typing import Callable, Dict, Tuple
import numpy as np


def _orthonormal(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    A = rng.normal(0.0, 1.0, size=(n, k))
    Q, _ = np.linalg.qr(A)
    return Q[:, :k]


def _simulate_pomdp_trajectories(
    rng: np.random.Generator,
    n_eps: int,
    T: int,
    A_dyn: np.ndarray,
    B_dyn: np.ndarray,
    C_obs: np.ndarray,
    obs_noise: float = 0.06,
    proc_noise: float = 0.12,
    nonlinear_obs_scale: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate partially observable persistent-state trajectories (B, T, d_h), (B, T, d_o), (B, T, d_a).

    Hidden state h_t in R^{12} evolves via h_{t+1} = A_dyn h_t + B_dyn a_t + w_t.
    Observation O_t in R^{8} = C_obs h_t + nonlinear_obs_scale * tanh(C_obs h_t) + eta_t.
    Because d_o = 8 < d_h = 12, memoryless O_t has a 4D null-space aliasing kernel ker(C_obs),
    whereas a lag-4 Hankel observable subspace recovers the hidden state via observability!
    """
    d_h = A_dyn.shape[0]
    d_a = B_dyn.shape[1]
    d_o = C_obs.shape[0]
    H = np.zeros((n_eps, T, d_h), dtype=np.float64)
    O = np.zeros((n_eps, T, d_o), dtype=np.float64)
    Act = rng.normal(0.0, 1.0, size=(n_eps, T, d_a))

    h = rng.normal(0.0, 0.7, size=(n_eps, d_h))
    for t in range(T):
        H[:, t, :] = h
        lin_o = h @ C_obs.T
        O[:, t, :] = lin_o + nonlinear_obs_scale * np.tanh(lin_o) + rng.normal(0.0, obs_noise, size=(n_eps, d_o))
        h = h @ A_dyn.T + Act[:, t, :] @ B_dyn.T + rng.normal(0.0, proc_noise, size=(n_eps, d_h))
    return H, O, Act


def _make_observable_pomdp_params(rng: np.random.Generator, d_h: int = 12, d_o: int = 8, d_a: int = 4):
    """Construct a stable, observable state-space system with genuine 4D hidden delayed state."""
    # Coupled oscillator + shift chain so hidden dims 8..11 influence O_t at lag 1..2 (observable!)
    A = np.zeros((d_h, d_h), dtype=np.float64)
    # Observable block (0..7) receives delayed coupling from hidden block (8..11)
    Q_o = _orthonormal(rng, d_o, d_o)
    A[:d_o, :d_o] = 0.55 * Q_o
    # Hidden block (8..11) decays smoothly and injects into observable channels 0..3 at next step
    Q_h = _orthonormal(rng, d_h - d_o, d_h - d_o)
    A[d_o:, d_o:] = 0.72 * Q_h
    A[:4, d_o:] = 0.65 * _orthonormal(rng, 4, d_h - d_o)
    A[d_o:, :4] = 0.35 * _orthonormal(rng, d_h - d_o, 4)

    # Guarantee strict spectral radius < 0.88 for stability
    max_ev = max(float(np.max(np.abs(np.linalg.eigvals(A)))), 1e-6)
    if max_ev > 0.85:
        A = A * (0.85 / max_ev)

    B = np.zeros((d_h, d_a), dtype=np.float64)
    B[:4, :] = 0.50 * _orthonormal(rng, 4, d_a)
    B[d_o:, :] = 0.75 * _orthonormal(rng, d_h - d_o, d_a)  # actions drive hidden state strongly!

    # Random orthogonal mix of observable channels ONLY -> ker(C_obs) = hidden dims 8..11!
    C = np.zeros((d_o, d_h), dtype=np.float64)
    C[:, :d_o] = _orthonormal(rng, d_o, d_o)
    return A, B, C


def generate_persistent_state_world(seed: int) -> Dict[str, object]:
    """Study U3-1: POMDP persistent-state necessity + overcomplete near-null test + Markovian control."""
    rng = np.random.default_rng(int(seed))
    A, B, C = _make_observable_pomdp_params(rng, d_h=12, d_o=8, d_a=4)

    H_tr, O_tr, Act_tr = _simulate_pomdp_trajectories(rng, n_eps=48, T=14, A_dyn=A, B_dyn=B, C_obs=C)
    H_te, O_te, Act_te = _simulate_pomdp_trajectories(rng, n_eps=32, T=14, A_dyn=A, B_dyn=B, C_obs=C)

    # Target y_hid depends strictly on the 4D HIDDEN state h[8:12] (in ker(C) -> aliased in raw O_t!)
    w_hid = rng.normal(0.0, 1.0, size=4)
    w_hid /= np.linalg.norm(w_hid)
    y_hid_tr = H_tr[:, :, 8:12] @ w_hid + rng.normal(0.0, 0.12, size=(H_tr.shape[0], H_tr.shape[1]))
    y_hid_te = H_te[:, :, 8:12] @ w_hid + rng.normal(0.0, 0.12, size=(H_te.shape[0], H_te.shape[1]))

    # Overcomplete 20D representation test (reproducing G-MIXDOG-03's rank-16 in 20D structure!)
    # 16D latent sources: 12D known background + 4D innovation; embedded into 20D with 4 near-null noise dims
    n_unsup, n_few, n_test_oc = 600, 28, 300
    Q_emb = _orthonormal(rng, 20, 20)
    S_u = rng.normal(0.0, 1.0, size=(n_unsup, 16))
    S_f = rng.normal(0.0, 1.0, size=(n_few, 16))
    S_t = rng.normal(0.0, 1.0, size=(n_test_oc, 16))

    def _embed_overcomplete(S: np.ndarray) -> np.ndarray:
        near_null = rng.normal(0.0, 1.5e-2, size=(S.shape[0], 4))  # ~0.02% variance like G-03!
        return np.hstack([S, near_null]) @ Q_emb.T

    Z_u = _embed_overcomplete(S_u)
    Z_f = _embed_overcomplete(S_f)
    Z_t = _embed_overcomplete(S_t)
    # Unsupervised innovation residual exposes dims 12:16 (with noise)
    W_e = rng.normal(0.0, 1.0, size=(4, 6))
    E_u = S_u[:, 12:16] @ W_e + rng.normal(0.0, 0.25, size=(n_unsup, 6))
    w_y2 = rng.normal(0.0, 1.0, size=4)
    w_y2 /= np.linalg.norm(w_y2)
    w_bg = rng.normal(0.0, 1.0, size=12)
    w_bg /= np.linalg.norm(w_bg)
    y2_f = S_f[:, 12:16] @ w_y2 + rng.normal(0.0, 0.18, size=n_few)
    y2_t = S_t[:, 12:16] @ w_y2 + rng.normal(0.0, 0.18, size=n_test_oc)
    ybg_f = S_f[:, :12] @ w_bg + rng.normal(0.0, 0.18, size=n_few)
    ybg_t = S_t[:, :12] @ w_bg + rng.normal(0.0, 0.18, size=n_test_oc)

    # Markovian Full-Obs Control (ker(C) == {0}): raw O_t directly contains all 8D state -> encoder unnecessary!
    H_m_tr, O_m_tr, Act_m_tr = _simulate_pomdp_trajectories(
        rng, n_eps=48, T=14, A_dyn=A[:8, :8], B_dyn=B[:8, :], C_obs=np.eye(8), nonlinear_obs_scale=0.0
    )
    H_m_te, O_m_te, Act_m_te = _simulate_pomdp_trajectories(
        rng, n_eps=32, T=14, A_dyn=A[:8, :8], B_dyn=B[:8, :], C_obs=np.eye(8), nonlinear_obs_scale=0.0
    )
    w_markov = rng.normal(0.0, 1.0, size=8)
    w_markov /= np.linalg.norm(w_markov)
    ym_tr = H_m_tr @ w_markov + rng.normal(0.0, 0.15, size=(H_m_tr.shape[0], H_m_tr.shape[1]))
    ym_te = H_m_te @ w_markov + rng.normal(0.0, 0.15, size=(H_m_te.shape[0], H_m_te.shape[1]))

    return {
        "pomdp": {
            "O_tr": O_tr, "A_tr": Act_tr, "y_tr": y_hid_tr,
            "O_te": O_te, "A_te": Act_te, "y_te": y_hid_te,
        },
        "overcomplete": {
            "Z_u": Z_u, "E_u": E_u, "Z_f": Z_f, "Z_t": Z_t,
            "y2_f": y2_f, "y2_t": y2_t, "ybg_f": ybg_f, "ybg_t": ybg_t,
        },
        "markov_control": {
            "O_tr": O_m_tr, "A_tr": Act_m_tr, "y_tr": ym_tr,
            "O_te": O_m_te, "A_te": Act_m_te, "y_te": ym_te,
        },
    }


def generate_cooperation_world(seed: int) -> Dict[str, object]:
    """Study U3-2: Complementary vs Competing vs Correlated Poison cooperation regimes."""
    rng = np.random.default_rng(int(seed))
    n_cal, n_val, n_test = 160, 160, 300
    n_tot = n_cal + n_val + n_test

    X = rng.normal(0.0, 1.0, size=(n_tot, 6))
    f1 = np.sin(1.4 * X[:, 0])
    f2 = np.abs(X[:, 1]) - 0.8
    f3 = np.tanh(1.2 * X[:, 2]) * X[:, 3]
    noise_comp = rng.normal(0.0, 0.18, size=n_tot)

    # Regime A: Complementary orthogonal sub-laws (y = 1.2 f1 + 1.1 f2 + 1.0 f3)
    y_comp = 1.2 * f1 + 1.1 * f2 + 1.0 * f3 + noise_comp
    preds_comp = {
        "L_sub1": f1 + rng.normal(0.0, 0.05, size=n_tot),
        "L_sub2": f2 + rng.normal(0.0, 0.05, size=n_tot),
        "L_sub3": f3 + rng.normal(0.0, 0.05, size=n_tot),
        "L_noise_irrel": rng.normal(0.0, 1.0, size=n_tot),
    }

    # Regime B: Competing hypotheses (L_a and L_b estimate the SAME law with correlation ~0.96, plus worse L_c)
    y_single = 1.5 * f1 + 0.7 * f2 + rng.normal(0.0, 0.20, size=n_tot)
    preds_single = {
        "L_hyp_a": 1.5 * f1 + 0.7 * f2 + rng.normal(0.0, 0.14, size=n_tot),
        "L_hyp_b": 1.5 * f1 + 0.7 * f2 + rng.normal(0.0, 0.16, size=n_tot),
        "L_hyp_weak": 0.9 * f1 + rng.normal(0.0, 0.55, size=n_tot),
    }

    # Regime C: Complementary + Subtle/Gross Poisoned learner & DAG descendant
    drift = rng.normal(0.0, 1.0, size=n_tot)
    preds_poison = {
        "L_sub1": f1 + rng.normal(0.0, 0.05, size=n_tot),
        "L_sub2": f2 + rng.normal(0.0, 0.05, size=n_tot),
        "L_sub3": f3 + rng.normal(0.0, 0.05, size=n_tot),
        "L_poison_subtle": 0.6 * f1 + 1.8 * drift,
        "L_poison_gross": -2.5 * f1 + 3.0 * drift,
    }
    parent_map = {
        "L_child_of_poison": ("L_poison_gross", "L_sub2"),
        "L_sibling_valid": ("L_sub1", "L_sub3"),
    }

    def _split(preds: Dict[str, np.ndarray], y: np.ndarray):
        sl_c = slice(0, n_cal)
        sl_v = slice(n_cal, n_cal + n_val)
        sl_t = slice(n_cal + n_val, n_tot)
        return (
            {k: v[sl_c] for k, v in preds.items()}, y[sl_c],
            {k: v[sl_v] for k, v in preds.items()}, y[sl_v],
            {k: v[sl_t] for k, v in preds.items()}, y[sl_t],
        )

    return {
        "complementary": _split(preds_comp, y_comp),
        "competing": _split(preds_single, y_single),
        "poison": _split(preds_poison, y_comp),
        "parent_map": parent_map,
    }


def generate_nongrammar_world(seed: int) -> Dict[str, object]:
    """Study U3-3: Out-of-grammar laws + optimization failure control + pure null control."""
    rng = np.random.default_rng(int(seed))
    n_cal, n_val, n_test = 160, 160, 300
    n_tot = n_cal + n_val + n_test
    d = 16
    Q = _orthonormal(rng, d, d)
    S = rng.normal(0.0, 1.0, size=(n_tot, d))
    X = S @ Q.T  # ambient 16D space
    # Discovered concept coordinates (8 concepts including S[:, 0..3] mixed into first 8)
    C = S[:, :8].copy()

    w_lin = rng.normal(0.0, 0.5, size=d)
    y_base = S @ w_lin

    laws = {
        "abs_mul": y_base + 1.3 * (np.abs(C[:, 0]) * C[:, 1]) + rng.normal(0.0, 0.22, size=n_tot),
        "sin_mul": y_base + 1.4 * (np.sin(2.0 * C[:, 1]) * C[:, 2]) + rng.normal(0.0, 0.22, size=n_tot),
        "hinge_mul": y_base + 1.5 * (np.maximum(0.0, C[:, 2] - 0.25) * C[:, 3]) + rng.normal(0.0, 0.22, size=n_tot),
    }

    # Optimization failure control: true law is purely linear, current predictor is under-optimized 0.45 * y_base
    y_optfail = y_base + rng.normal(0.0, 0.22, size=n_tot)
    e_optfail = y_optfail - 0.45 * y_base

    # Pure null control: pure symmetric noise orthogonal to all concepts
    y_null = rng.normal(0.0, 0.6, size=n_tot)

    sl_c, sl_v, sl_t = slice(0, n_cal), slice(n_cal, n_cal + n_val), slice(n_cal + n_val, n_tot)
    return {
        "X": (X[sl_c], X[sl_v], X[sl_t]),
        "C": (C[sl_c], C[sl_v], C[sl_t]),
        "laws": {k: (v[sl_c], v[sl_v], v[sl_t]) for k, v in laws.items()},
        "opt_fail_residual": (e_optfail[sl_c], e_optfail[sl_v], e_optfail[sl_t]),
        "null_residual": (y_null[sl_c], y_null[sl_v], y_null[sl_t]),
    }


def generate_closed_loop_inquiry_world(seed: int) -> Dict[str, object]:
    """Study U3-4: Anisotropic closed-loop Shannon EIG parameter world + correlated-parent DAG world."""
    rng = np.random.default_rng(int(seed))

    # Part 4a: Anisotropic action menu (M=40: 34 redundant correlated bulk actions + 6 rare orthogonal actions)
    d = 8
    theta_true = rng.normal(0.0, 1.0, size=d)
    theta_true /= np.linalg.norm(theta_true)
    theta_true *= 2.0
    n_steps = 20
    M = 40
    n_bulk = 34
    Q_sub = _orthonormal(rng, d, d)
    bulk_basis = Q_sub[:, :2]  # 34 bulk actions stay near a 2D subspace!
    rare_basis = Q_sub[:, 2:]  # 6 rare informative actions probe the remaining 6 orthogonal dimensions!

    menus_4a = []
    masks_bulk_4a = []
    noises_4a = []
    for _ in range(n_steps):
        bulk = rng.normal(0.0, 1.0, size=(n_bulk, 2)) @ bulk_basis.T + rng.normal(0.0, 0.08, size=(n_bulk, d))
        rare = np.zeros((M - n_bulk, d), dtype=np.float64)
        for j in range(M - n_bulk):
            rare[j] = 1.6 * rare_basis[:, j % rare_basis.shape[1]] + rng.normal(0.0, 0.15, size=d)
        menu = np.vstack([bulk, rare])
        perm = rng.permutation(M)
        mask_bulk = np.zeros(M, dtype=bool)
        mask_bulk[:n_bulk] = True
        menus_4a.append(menu[perm])
        masks_bulk_4a.append(mask_bulk[perm])
        noises_4a.append(rng.normal(0.0, 0.25, size=M))

    Phi_test_4a = rng.normal(0.0, 1.0, size=(300, d))
    y_test_4a = Phi_test_4a @ theta_true + rng.normal(0.0, 0.25, size=300)

    # Part 4b: Subtle correlated-parent poison DAG attribution world!
    # Under bulk actions (34/40), c1 and c2 are strongly correlated (rho ~ 0.90) -> passive cannot tell who failed!
    # Under rare decorrelating interventions (6/40), either |c1| >> |c2| or |c2| >> |c1|!
    true_hyp = "H_poison_1" if (seed % 2 == 0) else "H_poison_2"
    n_steps_4b = 16
    menus_4b = []
    masks_bulk_4b = []
    resids_4b = []
    for _ in range(n_steps_4b):
        # 34 bulk correlated states
        z_common = rng.normal(0.0, 1.0, size=n_bulk)
        c1_b = z_common + rng.normal(0.0, 0.25, size=n_bulk)
        c2_b = 0.92 * z_common + rng.normal(0.0, 0.25, size=n_bulk)
        # 6 rare decorrelating interventions (3 with large c1 & near-zero c2, 3 with near-zero c1 & large c2)
        c1_r = np.array([1.7, -1.6, 1.5, 0.05, -0.05, 0.08], dtype=np.float64) + rng.normal(0.0, 0.1, size=6)
        c2_r = np.array([0.06, -0.04, 0.05, 1.7, -1.6, 1.5], dtype=np.float64) + rng.normal(0.0, 0.1, size=6)
        c1_all = np.concatenate([c1_b, c1_r])
        c2_all = np.concatenate([c2_b, c2_r])
        mask_b = np.zeros(M, dtype=bool)
        mask_b[:n_bulk] = True
        perm = rng.permutation(M)
        c1_p, c2_p, mb_p = c1_all[perm], c2_all[perm], mask_b[perm]

        # Subtle poison: 0.8 * true + 0.6 * independent_drift (same UFR-002 D4 regime!)
        drift = rng.normal(0.0, 1.0, size=M)
        obs_noise = rng.normal(0.0, 0.22, size=M)
        if true_hyp == "H_poison_1":
            c1_tilde = 0.8 * c1_p + 0.6 * drift
            e_all = (c1_tilde * c2_p) - (c1_p * c2_p) + obs_noise
        else:
            c2_tilde = 0.8 * c2_p + 0.6 * drift
            e_all = (c1_p * c2_tilde) - (c1_p * c2_p) + obs_noise

        menus_4b.append((c1_p, c2_p))
        masks_bulk_4b.append(mb_p)
        resids_4b.append(e_all)

    return {
        "param_inquiry": {
            "d": d,
            "theta_true": theta_true,
            "n_steps": n_steps,
            "menus": menus_4a,
            "bulk_masks": masks_bulk_4a,
            "noises": noises_4a,
            "Phi_test": Phi_test_4a,
            "y_test": y_test_4a,
        },
        "dag_attribution": {
            "true_hyp": true_hyp,
            "n_steps": n_steps_4b,
            "menus": menus_4b,
            "bulk_masks": masks_bulk_4b,
            "residuals": resids_4b,
        },
    }


def generate_recursive_five_era_world(
    seed: int, shared_structure: bool = True, n_eps: Tuple[int, int, int] = (22, 22, 24)
) -> Dict[str, object]:
    """Study U3-5: Integrated 5-Era persistent-state recursive compositional ladder (+ Negative Control).

    All eras share the SAME partially observable persistent-state dynamical environment (d_h=12, d_o=8, d_a=4),
    and receive IDENTICAL per-era novel sample budgets (n_cal_eps=20, n_val_eps=20, n_test_eps=24, T=11 -> 160/160/192 transitions).

    When shared_structure=True:
    - Era 1 (depth 1, out-of-grammar): y1 = lin(h) + 1.3 * |c1| * c2   (c1 uses hidden state h[8], c2 uses h[0])
    - Era 2 (depth 2, recursive!):     y2 = lin(h) + 1.4 * sin(1.3 * f1_true) * c3
    - Era 3 (depth 3, recursive!):     y3 = lin(h) + 1.5 * max(0, f2_true + 0.25) * c4
    - Era 4 (complementary multi-era): y4 = lin(h) + 0.9 * f1_true + 1.0 * f2_true + 1.1 * f3_true
    - Era 5 (fresh independent sibling): y5 = lin(h) + 1.3 * |c3| * c4 (independent of f1_true for selective revision test!)

    When shared_structure=False (Negative Control U3-C5):
    - Every era is pure orthogonal Gaussian noise added to a fresh linear law (NO nonlinear compositional ladder),
      testing that NOUS_RKC_FULL does NOT hallucinate recursive promotions or degrade vs non-recursive baseline!
    """
    rng = np.random.default_rng(int(seed))
    A, B, C_obs = _make_observable_pomdp_params(rng, d_h=12, d_o=8, d_a=4)

    # Concept projections over hidden+observable persistent state
    # c1 uses hidden state h[8] (requires persistent state filter!), c2..c4 use mixed state coords
    u1 = np.zeros(12); u1[8] = 0.85; u1[0] = 0.52
    u2 = np.zeros(12); u2[1] = 0.85; u2[9] = 0.52
    u3 = np.zeros(12); u3[2] = 0.85; u3[10] = 0.52
    u4 = np.zeros(12); u4[3] = 0.85; u4[11] = 0.52

    # Standardization constants are fixed at the first evaluation (era-1 D_cal), so each law is one
    # function across splits and eras while SNR stays matched across depths 1->2->3.
    law_scale: Dict[str, Tuple[float, float]] = {}

    def _std(name: str, f: np.ndarray) -> np.ndarray:
        if name not in law_scale:
            law_scale[name] = (float(np.mean(f)), max(float(np.std(f)), 1e-6))
        mu, sd = law_scale[name]
        return (f - mu) / sd

    def _eval_laws(H: np.ndarray) -> Dict[str, np.ndarray]:
        c1 = H @ u1
        c2 = H @ u2
        c3 = H @ u3
        c4 = H @ u4
        f1 = _std("f1", np.abs(c1) * c2)
        f2 = _std("f2", np.sin(1.3 * f1) * c3)
        f3 = _std("f3", np.maximum(0.0, f2 + 0.25) * c4)
        f_sib = _std("f_sib", np.abs(c3) * c4)
        return {"f1": f1, "f2": f2, "f3": f3, "f_sib": f_sib}

    eras = []
    for era_idx in range(1, 6):
        nl = 0.15 if shared_structure else 0.0
        H_c, O_c, A_c = _simulate_pomdp_trajectories(rng, n_eps=n_eps[0], T=11, A_dyn=A, B_dyn=B, C_obs=C_obs, nonlinear_obs_scale=nl)
        H_v, O_v, A_v = _simulate_pomdp_trajectories(rng, n_eps=n_eps[1], T=11, A_dyn=A, B_dyn=B, C_obs=C_obs, nonlinear_obs_scale=nl)
        H_t, O_t, A_t = _simulate_pomdp_trajectories(rng, n_eps=n_eps[2], T=11, A_dyn=A, B_dyn=B, C_obs=C_obs, nonlinear_obs_scale=nl)

        w_lin = rng.normal(0.0, 0.35, size=12)

        def _make_y(H: np.ndarray) -> np.ndarray:
            y_lin = H @ w_lin
            eps = rng.normal(0.0, 0.20, size=(H.shape[0], H.shape[1]))
            if not shared_structure:
                return y_lin + rng.normal(0.0, 0.45, size=(H.shape[0], H.shape[1]))
            laws = _eval_laws(H)
            if era_idx == 1:
                return y_lin + 1.35 * laws["f1"] + eps
            if era_idx == 2:
                return y_lin + 1.35 * laws["f2"] + eps
            if era_idx == 3:
                return y_lin + 1.35 * laws["f3"] + eps
            if era_idx == 4:
                return y_lin + 0.85 * laws["f1"] + 0.85 * laws["f2"] + 0.85 * laws["f3"] + eps
            return y_lin + 1.35 * laws["f_sib"] + eps

        eras.append({
            "era_index": era_idx,
            "O_cal": O_c, "A_cal": A_c, "y_cal": _make_y(H_c),
            "O_val": O_v, "A_val": A_v, "y_val": _make_y(H_v),
            "O_test": O_t, "A_test": A_t, "y_test": _make_y(H_t),
        })

    return {"shared_structure": shared_structure, "eras": eras}
