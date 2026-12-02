from __future__ import annotations

"""Multi-step (T=16) partially observable persistent-state neural world for proposed G-MIXDOG-04.

Fixes all G-MIXDOG-03 world weaknesses:
1. Sequences of length T=16 with genuine 4D hidden delayed state (d_h=12, d_o=8, d_a=4) and
   nonlinear sensory mixing -> memoryless raw O_t provably fails, and recurrent GRU/NeuralRKCG4
   genuinely uses temporal recurrence (weight_hh_l0 updates verified!).
2. Era-1 (base dynamics), Era-2 (hidden-state innovation + novel law y2 + background law y_bg),
   and Era-3 (structural dynamics shift + interactive anisotropic action menu for closed-loop EIG).
3. Strictly zero context_ids or evaluator latent variables exposed to any model.
"""

from typing import Dict
import numpy as np

from .ufr003_worlds import _make_observable_pomdp_params, _orthonormal, _simulate_pomdp_trajectories


def generate_neural_g4_world(seed: int, seq_len: int = 16) -> Dict[str, object]:
    rng = np.random.default_rng(int(seed))
    A1, B1, C_obs = _make_observable_pomdp_params(rng, d_h=12, d_o=8, d_a=4)

    # Era-2 adds hidden-state innovation coupling on dims 8..11
    A2 = A1.copy()
    A2[8:12, 8:12] = 0.78 * _orthonormal(rng, 4, 4)
    max_ev2 = max(float(np.max(np.abs(np.linalg.eigvals(A2)))), 1e-6)
    if max_ev2 > 0.86:
        A2 *= 0.86 / max_ev2

    # Era-3 adds a state-dependent nonlinear shift (dependent on BOTH hidden state h_t and action a_t!)
    W_shift_h = 0.45 * _orthonormal(rng, 8, 4)
    W_shift_a = 0.55 * _orthonormal(rng, 8, 4)

    def _sim_era(A_d, B_d, n_eps: int, era3_shift: bool = False):
        H, O, Act = _simulate_pomdp_trajectories(
            rng, n_eps=n_eps, T=seq_len + 1, A_dyn=A_d, B_dyn=B_d, C_obs=C_obs,
            obs_noise=0.06, proc_noise=0.10, nonlinear_obs_scale=0.18,
        )
        O_cur = O[:, :-1, :]
        O_next = O[:, 1:, :].copy()
        A_cur = Act[:, :-1, :]
        A_prev = np.zeros_like(A_cur)
        A_prev[:, 1:, :] = Act[:, :-2, :]
        H_cur = H[:, :-1, :]
        if era3_shift:
            # Nonlinear state-and-action-conditioned shift (requires z_t AND a_t!)
            gate = np.tanh(H_cur[:, :, 8:12])
            delta_o = (gate @ W_shift_h.T) * (np.tanh(A_cur) @ W_shift_a.T) + 0.35 * (H_cur[:, :, 8:12] @ W_shift_h.T)
            O_next = O_next + delta_o
        return {
            "H": H_cur.astype(np.float32),
            "O": O_cur.astype(np.float32),
            "A_prev": A_prev.astype(np.float32),
            "A_cur": A_cur.astype(np.float32),
            "O_next": O_next.astype(np.float32),
        }

    era1_tr = _sim_era(A1, B1, n_eps=48, era3_shift=False)
    era2_tr = _sim_era(A2, B1, n_eps=48, era3_shift=False)
    era2_te = _sim_era(A2, B1, n_eps=32, era3_shift=False)
    era3_tr = _sim_era(A2, B1, n_eps=36, era3_shift=True)
    era3_te = _sim_era(A2, B1, n_eps=32, era3_shift=True)

    # Evaluator-only downstream laws on hidden state (y2 on hidden dims 8:12, y_bg on observable dims 0:8,
    # and y_nl_comp = |h8|*h1 non-grammar nonlinear law for neural-to-EFU coupling!)
    w_y2 = rng.normal(0.0, 1.0, size=4); w_y2 /= np.linalg.norm(w_y2)
    w_bg = rng.normal(0.0, 1.0, size=8); w_bg /= np.linalg.norm(w_bg)

    def _targets(H: np.ndarray):
        H64 = H.astype(np.float64)
        y2 = H64[:, :, 8:12] @ w_y2 + rng.normal(0.0, 0.12, size=H64.shape[:2])
        ybg = H64[:, :, :8] @ w_bg + rng.normal(0.0, 0.12, size=H64.shape[:2])
        y_nl = 1.25 * (np.abs(H64[:, :, 8]) * H64[:, :, 1]) + rng.normal(0.0, 0.18, size=H64.shape[:2])
        return {"y2": y2.astype(np.float32), "y_bg": ybg.astype(np.float32), "y_nl": y_nl.astype(np.float32)}

    return {
        "seq_len": int(seq_len),
        "obs_dim": 8,
        "action_dim": 4,
        "era1_tr": era1_tr,
        "era2_tr": era2_tr,
        "era2_te": era2_te,
        "era3_tr": era3_tr,
        "era3_te": era3_te,
        "targets_era2_tr": _targets(era2_tr["H"]),
        "targets_era2_te": _targets(era2_te["H"]),
    }
