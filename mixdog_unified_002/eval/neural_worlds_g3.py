from __future__ import annotations

"""Frozen neural benchmark world for proposed G-MIXDOG-03 (0 gradient steps executed prior to approval).

Strictly observable (O_t, A_t) -> O_{t+1} transitions across 3 eras:
  - Era 1 (prior knowledge): linear + mild nonlinear dynamics on (s0, s1, s2, A)
  - Era 2 (innovation shift): novel dynamics concentrated on s3 (4D innovation subspace)
  - Era 3 (regime shift for live closed-loop tilt & inquiry): action-coupled additive predictive shift
    on top of Era 2 so detached live predictive tilt actively improves evaluated Era-3 prediction MSE
    and creates measurable predictive disagreement vs base_pred for active inquiry.

P0 Information Boundary:
  - Latent sources s0..s3 are EVALUATOR_ONLY (never passed to Core training).
  - Never imported by core/.
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from scipy import linalg


def _rand_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    Q, R = linalg.qr(rng.standard_normal((d, d)))
    s = np.sign(np.diag(R))
    s[s == 0.0] = 1.0
    return Q * s[None, :]


@dataclass
class NeuralG3WorldData:
    seed: int
    O_e1: np.ndarray
    A_e1: np.ndarray
    O_next_e1: np.ndarray
    O_e2: np.ndarray
    A_e2: np.ndarray
    O_next_e2: np.ndarray
    O_e3_train: np.ndarray
    A_e3_train: np.ndarray
    O_next_e3_train: np.ndarray
    O_e3_test: np.ndarray
    A_e3_test: np.ndarray
    O_next_e3_test: np.ndarray
    O_few: np.ndarray
    y2_few: np.ndarray
    ybg_few: np.ndarray
    O_test: np.ndarray
    y2_test: np.ndarray
    ybg_test: np.ndarray
    sources_train: Dict[str, np.ndarray]  # EVALUATOR_ONLY
    sources_test: Dict[str, np.ndarray]   # EVALUATOR_ONLY
    candidate_actions: np.ndarray


def generate_neural_g3_world(
    seed: int,
    n_e1: int = 320,
    n_e2: int = 320,
    n_e3_train: int = 160,
    n_e3_test: int = 160,
    n_few: int = 24,
    n_test: int = 240,
) -> NeuralG3WorldData:
    rng = np.random.default_rng(int(seed))
    d_o, d_a = 16, 4
    Mix = _rand_orth(d_o, rng)
    src_scales = np.array([1.2, 0.82, 1.1, 1.1], dtype=np.float64)

    def _sample(n: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        S = rng.standard_normal((n, d_o))
        for k in range(4):
            S[:, 4 * k : 4 * (k + 1)] *= src_scales[k]
        O = S @ Mix.T
        A = rng.standard_normal((n, d_a))
        srcs = {f"s{k}": S[:, 4 * k : 4 * (k + 1)].copy() for k in range(4)}
        return O.astype(np.float32), A.astype(np.float32), srcs

    W_base = rng.standard_normal((d_o, d_o)) * 0.25
    W_base[12:, :] *= 0.15
    W_act = rng.standard_normal((d_a, d_o)) * 0.35
    W_s3 = rng.standard_normal((4, d_o)) * 0.90
    # Era 3 live-tilt regime shift: smooth nonlinear function of (base_pred, A)
    W_tilt_o = rng.standard_normal((d_o, d_o)) * 0.25
    W_tilt_a = rng.standard_normal((d_a, d_o)) * 0.55

    def _dyn_e1(S: np.ndarray, A: np.ndarray) -> np.ndarray:
        return (S @ W_base + A @ W_act + 0.15 * np.tanh(S @ W_base)) @ Mix.T

    def _dyn_e2(S: np.ndarray, A: np.ndarray) -> np.ndarray:
        return _dyn_e1(S, A) + (S[:, 12:] @ W_s3) @ Mix.T

    def _dyn_e3(S: np.ndarray, A: np.ndarray) -> np.ndarray:
        base = _dyn_e2(S, A)
        shift = 0.65 * np.tanh(base @ W_tilt_o + A @ W_tilt_a)
        return base + shift

    O1, A1, srcs1 = _sample(n_e1)
    S1 = np.hstack([srcs1["s0"], srcs1["s1"], srcs1["s2"], srcs1["s3"]])
    On1 = (_dyn_e1(S1, A1) + rng.standard_normal((n_e1, d_o)) * 0.12).astype(np.float32)

    O2, A2, srcs2 = _sample(n_e2)
    S2 = np.hstack([srcs2["s0"], srcs2["s1"], srcs2["s2"], srcs2["s3"]])
    On2 = (_dyn_e2(S2, A2) + rng.standard_normal((n_e2, d_o)) * 0.12).astype(np.float32)

    O3tr, A3tr, srcs3tr = _sample(n_e3_train)
    S3tr = np.hstack([srcs3tr["s0"], srcs3tr["s1"], srcs3tr["s2"], srcs3tr["s3"]])
    On3tr = (_dyn_e3(S3tr, A3tr) + rng.standard_normal((n_e3_train, d_o)) * 0.12).astype(np.float32)

    O3te, A3te, srcs3te = _sample(n_e3_test)
    S3te = np.hstack([srcs3te["s0"], srcs3te["s1"], srcs3te["s2"], srcs3te["s3"]])
    On3te = (_dyn_e3(S3te, A3te) + rng.standard_normal((n_e3_test, d_o)) * 0.12).astype(np.float32)

    Of, _, srcsf = _sample(n_few)
    Ot, _, srcst = _sample(n_test)

    w_y2 = rng.standard_normal(4)
    w_y2 = w_y2 / linalg.norm(w_y2) * 1.6
    w_ybg = rng.standard_normal(12)
    w_ybg = w_ybg / linalg.norm(w_ybg) * 1.6

    y2_f = (srcsf["s3"] @ w_y2 + rng.standard_normal(n_few) * 0.35).astype(np.float32)
    y2_t = (srcst["s3"] @ w_y2 + rng.standard_normal(n_test) * 0.35).astype(np.float32)
    bg_f = np.hstack([srcsf["s0"], srcsf["s1"], srcsf["s2"]])
    bg_t = np.hstack([srcst["s0"], srcst["s1"], srcst["s2"]])
    ybg_f = (bg_f @ w_ybg + rng.standard_normal(n_few) * 0.35).astype(np.float32)
    ybg_t = (bg_t @ w_ybg + rng.standard_normal(n_test) * 0.35).astype(np.float32)

    cand_a = rng.uniform(-1.8, 1.8, size=(16, d_a)).astype(np.float64)

    return NeuralG3WorldData(
        seed=int(seed),
        O_e1=O1,
        A_e1=A1,
        O_next_e1=On1,
        O_e2=O2,
        A_e2=A2,
        O_next_e2=On2,
        O_e3_train=O3tr,
        A_e3_train=A3tr,
        O_next_e3_train=On3tr,
        O_e3_test=O3te,
        A_e3_test=A3te,
        O_next_e3_test=On3te,
        O_few=Of,
        y2_few=y2_f,
        ybg_few=ybg_f,
        O_test=Ot,
        y2_test=y2_t,
        ybg_test=ybg_t,
        sources_train=srcs2,
        sources_test=srcst,
        candidate_actions=cand_a,
    )
