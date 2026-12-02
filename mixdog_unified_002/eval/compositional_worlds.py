from __future__ import annotations

"""Compositional, multi-era, and active-inquiry benchmark worlds for UFR-002 (NOUS-ESLS).

P0 Information Boundary:
  - Latent sources (s0..s3), true concept vectors (u_k), and era labels are EVALUATOR_ONLY.
  - Core receives strictly observable (O_t, A_t, O_{t+1}) streams and few-shot (X, y) samples.
  - This module lives under eval/ and is NEVER imported by core/.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from scipy import linalg


def _random_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    M = rng.standard_normal((d, d))
    Q, R = linalg.qr(M)
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    return Q * signs[None, :]


def _random_gl(d: int, rng: np.random.Generator, cond_scale: float = 2.5) -> np.ndarray:
    """Well-conditioned random invertible matrix in GL(d) with non-orthogonal singular spectrum."""
    U = _random_orthogonal(d, rng)
    V = _random_orthogonal(d, rng)
    s = np.geomspace(1.0 / np.sqrt(cond_scale), np.sqrt(cond_scale), d)
    return U @ np.diag(s) @ V.T


# =============================================================================
# Study U2-1: Spectral Transport, Lossless Sufficiency & GL(d) Invariance World
# =============================================================================

@dataclass
class SpectralWorldData:
    O_unsup: np.ndarray            # (n_unsup, 16)
    A_unsup: np.ndarray            # (n_unsup, 4)
    O_next_era1: np.ndarray        # (n_unsup, 16) prior era transitions
    O_next_era2: np.ndarray        # (n_unsup, 16) novel era transitions (residual depends on s3)
    sources_unsup: Dict[str, np.ndarray]  # EVALUATOR_ONLY: s0, s1, s2, s3
    O_few: np.ndarray              # (n_few, 16)
    y2_few: np.ndarray             # (n_few,) novel law on s3
    ybg_few: np.ndarray            # (n_few,) background law on (s0, s1, s2)
    O_test: np.ndarray             # (n_test, 16)
    y2_test: np.ndarray            # (n_test,)
    ybg_test: np.ndarray           # (n_test,)
    sources_test: Dict[str, np.ndarray]   # EVALUATOR_ONLY
    G_gl: np.ndarray               # (16, 16) random invertible GL(16) transform
    Q_orth: np.ndarray             # (16, 16) random orthogonal O(16) rotation


def generate_spectral_world(
    seed: int,
    n_unsup: int = 360,
    n_few: int = 24,
    n_test: int = 240,
) -> SpectralWorldData:
    rng = np.random.default_rng(seed)
    d_o, d_a = 16, 4
    # Arbitrary orthogonal mixing so NO raw coordinate axis aligns with s0..s3
    Mix = _random_orthogonal(d_o, rng)
    # Mild anisotropic scales across sources (s1 is the lower-variance background source dropped by lossy 14D bottleneck)
    src_scales = np.array([1.2, 0.82, 1.1, 1.1], dtype=np.float64)

    def _sample_sources(n: int) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        S_raw = rng.standard_normal((n, d_o))
        for k in range(4):
            S_raw[:, 4 * k : 4 * (k + 1)] *= src_scales[k]
        O = S_raw @ Mix.T
        srcs = {f"s{k}": S_raw[:, 4 * k : 4 * (k + 1)].copy() for k in range(4)}
        return O, srcs

    O_u, srcs_u = _sample_sources(n_unsup)
    A_u = rng.standard_normal((n_unsup, d_a))

    # Era 1 known linear law operates on (s0, s1, s2) + A; s3 has passive identity/small damping
    W_base_s = rng.standard_normal((d_o, d_o)) * 0.25
    W_base_s[12:, :] *= 0.15  # s3 barely active in Era 1
    W_act = rng.standard_normal((d_a, d_o)) * 0.35

    S_u = np.hstack([srcs_u["s0"], srcs_u["s1"], srcs_u["s2"], srcs_u["s3"]])
    O_next_1 = (S_u @ W_base_s + A_u @ W_act) @ Mix.T + rng.standard_normal((n_unsup, d_o)) * 0.12

    # Era 2 introduces a novel dynamics shift concentrated strictly in s3 (4D innovation subspace!)
    W_shift_s3 = rng.standard_normal((4, d_o)) * 0.95
    O_next_2 = (
        (S_u @ W_base_s + A_u @ W_act + srcs_u["s3"] @ W_shift_s3) @ Mix.T
        + rng.standard_normal((n_unsup, d_o)) * 0.12
    )

    # Few-shot and test downstream targets
    O_few, srcs_f = _sample_sources(n_few)
    O_test, srcs_t = _sample_sources(n_test)

    w_y2 = rng.standard_normal(4)
    w_y2 = w_y2 / linalg.norm(w_y2) * 1.6
    w_ybg = rng.standard_normal(12)
    w_ybg = w_ybg / linalg.norm(w_ybg) * 1.6

    y2_few = srcs_f["s3"] @ w_y2 + rng.standard_normal(n_few) * 0.35
    y2_test = srcs_t["s3"] @ w_y2 + rng.standard_normal(n_test) * 0.35

    bg_f = np.hstack([srcs_f["s0"], srcs_f["s1"], srcs_f["s2"]])
    bg_t = np.hstack([srcs_t["s0"], srcs_t["s1"], srcs_t["s2"]])
    ybg_few = bg_f @ w_ybg + rng.standard_normal(n_few) * 0.35
    ybg_test = bg_t @ w_ybg + rng.standard_normal(n_test) * 0.35

    return SpectralWorldData(
        O_unsup=O_u,
        A_unsup=A_u,
        O_next_era1=O_next_1,
        O_next_era2=O_next_2,
        sources_unsup=srcs_u,
        O_few=O_few,
        y2_few=y2_few,
        ybg_few=ybg_few,
        O_test=O_test,
        y2_test=y2_test,
        ybg_test=ybg_test,
        sources_test=srcs_t,
        G_gl=_random_gl(d_o, rng, cond_scale=3.0),
        Q_orth=_random_orthogonal(d_o, rng),
    )


# =============================================================================
# Study U2-2: Optimization Failure vs Structural Novelty World
# =============================================================================

@dataclass
class DeficitWorldData:
    X_cal: np.ndarray
    Y_cal: np.ndarray
    X_val: np.ndarray
    Y_val: np.ndarray
    W_underopt: np.ndarray  # deliberately under-optimized linear predictor
    is_structural_novelty: bool


def generate_deficit_world(
    seed: int,
    *,
    structural_novelty: bool,
    n_cal: int = 160,
    n_val: int = 120,
    d_in: int = 16,
    d_out: int = 8,
) -> DeficitWorldData:
    rng = np.random.default_rng(seed)
    X_cal = rng.standard_normal((n_cal, d_in))
    X_val = rng.standard_normal((n_val, d_in))

    W_true = rng.standard_normal((d_in, d_out)) * 0.55
    # Under-optimized linear predictor (e.g., over-regularized / early stopping -> large residual!)
    W_under = 0.45 * W_true + rng.standard_normal((d_in, d_out)) * 0.08

    if not structural_novelty:
        # Purely inside linear tangent space T_B (Counterexample U2-C2)
        Y_cal = X_cal @ W_true + rng.standard_normal((n_cal, d_out)) * 0.30
        Y_val = X_val @ W_true + rng.standard_normal((n_val, d_out)) * 0.30
    else:
        # Genuine nonlinear bilinear + gated structural law strictly outside T_B
        u1 = rng.standard_normal(d_in)
        u1 /= linalg.norm(u1)
        u2 = rng.standard_normal(d_in)
        u2 -= (u2 @ u1) * u1
        u2 /= linalg.norm(u2)
        v_out = rng.standard_normal(d_out)
        v_out /= linalg.norm(v_out)

        def _nl(X: np.ndarray) -> np.ndarray:
            c1 = X @ u1
            c2 = X @ u2
            return ((c1 * c2) + 0.6 * np.tanh(c1) * c2)[:, None] * (1.5 * v_out[None, :])

        Y_cal = X_cal @ W_true + _nl(X_cal) + rng.standard_normal((n_cal, d_out)) * 0.30
        Y_val = X_val @ W_true + _nl(X_val) + rng.standard_normal((n_val, d_out)) * 0.30

    return DeficitWorldData(
        X_cal=X_cal,
        Y_cal=Y_cal,
        X_val=X_val,
        Y_val=Y_val,
        W_underopt=W_under,
        is_structural_novelty=structural_novelty,
    )


# =============================================================================
# Study U2-3 & U2-4: Compositional Multi-Era & Chaining World
# =============================================================================

@dataclass
class EraBatch:
    X_cal: np.ndarray
    Y_cal: np.ndarray
    X_val: np.ndarray
    Y_val: np.ndarray
    X_test: np.ndarray
    Y_test: np.ndarray


@dataclass
class CompositionalMultiEraData:
    d_in: int
    d_out: int
    base_batch: EraBatch
    prior_eras: List[EraBatch]      # Eras 1..3 (or diverse/non-diverse)
    single_era_matched: EraBatch    # Single era with 3x sample budget (for U2-H9 matched control)
    era4_composed: EraBatch         # Novel nonlinear composition of Era 1 & Era 2 concepts
    era4_null: EraBatch             # Orthogonal/null era (U2-H7 false-synthesis test)
    era5_depth2: EraBatch           # Depth-2 recursive chaining: composes Era-4 law with Era-3 concept!
    comp_kind_era4: str             # EVALUATOR_ONLY
    comp_kind_era5: str             # EVALUATOR_ONLY


def generate_compositional_multiera_world(
    seed: int,
    *,
    diverse_eras: bool = True,
    d_in: int = 20,
    d_out: int = 8,
    n_prior_cal: int = 90,
    n_prior_val: int = 60,
    n_target_cal: int = 90,
    n_target_val: int = 60,
    n_test: int = 240,
    noise_std: float = 0.25,
) -> CompositionalMultiEraData:
    """Generate a 5-era compositional world with hidden orthonormal concepts u_1..u_4 (EVALUATOR_ONLY)."""
    rng = np.random.default_rng(seed)
    Q = _random_orthogonal(d_in, rng)
    u1, u2, u3, u4 = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]

    W_base = rng.standard_normal((d_in, d_out)) * 0.25
    v_outs = [rng.standard_normal(d_out) for _ in range(6)]
    v_outs = [v / linalg.norm(v) * 1.65 for v in v_outs]

    def _make_batch(n_c: int, n_v: int, n_t: int, delta_fn) -> EraBatch:
        Xc = rng.standard_normal((n_c, d_in))
        Xv = rng.standard_normal((n_v, d_in))
        Xt = rng.standard_normal((n_t, d_in))
        Yc = Xc @ W_base + delta_fn(Xc) + rng.standard_normal((n_c, d_out)) * noise_std
        Yv = Xv @ W_base + delta_fn(Xv) + rng.standard_normal((n_v, d_out)) * noise_std
        Yt = Xt @ W_base + delta_fn(Xt) + rng.standard_normal((n_t, d_out)) * noise_std
        return EraBatch(Xc, Yc, Xv, Yv, Xt, Yt)

    zero_fn = lambda X: np.zeros((X.shape[0], d_out), dtype=np.float64)
    base_batch = _make_batch(240, 80, 120, zero_fn)

    if diverse_eras:
        era_vecs = [u1, u2, u3]
        prior_eras = [
            _make_batch(
                n_prior_cal,
                n_prior_val,
                80,
                (lambda u, vo: (lambda X: (X @ u)[:, None] * vo[None, :]))(era_vecs[k], v_outs[k]),
            )
            for k in range(3)
        ]
        # SingleEra-Matched-N has 3x samples of Era 1 only!
        single_era_matched = _make_batch(
            3 * n_prior_cal,
            3 * n_prior_val,
            80,
            lambda X: (X @ u1)[:, None] * v_outs[0][None, :],
        )
        # Era 4: novel nonlinear composition of c1 and c2
        use_gated_4 = bool(rng.integers(0, 2))
        comp4_kind = "GATED_INTERACTION" if use_gated_4 else "BILINEAR_PRODUCT"

        def _delta4(X: np.ndarray) -> np.ndarray:
            c1 = X @ u1
            c2 = X @ u2
            feat = (np.tanh(c1) * c2) if use_gated_4 else (c1 * c2)
            return feat[:, None] * (1.15 * v_outs[3][None, :])

        era4_composed = _make_batch(n_target_cal, n_target_val, n_test, _delta4)
    else:
        # Non-diverse control world (Counterexample U2-C5): all 3 eras share u1 + tiny perturbation
        prior_eras = []
        for k in range(3):
            eps_u = rng.standard_normal(d_in)
            eps_u /= linalg.norm(eps_u)
            uk = u1 + 0.05 * eps_u
            uk /= linalg.norm(uk)
            prior_eras.append(
                _make_batch(
                    n_prior_cal,
                    n_prior_val,
                    80,
                    (lambda u, vo: (lambda X: (X @ u)[:, None] * vo[None, :]))(uk, v_outs[0]),
                )
            )
        single_era_matched = _make_batch(
            3 * n_prior_cal,
            3 * n_prior_val,
            80,
            lambda X: (X @ u1)[:, None] * v_outs[0][None, :],
        )
        comp4_kind = "NON_DIVERSE_SINGLE_CONCEPT"
        # Target law depends ONLY on u1 (plus tiny nonlinear self-term on u1) -> no cross-era composition benefit
        era4_composed = _make_batch(
            n_target_cal,
            n_target_val,
            n_test,
            lambda X: ((X @ u1) * 0.9 + 0.2 * np.tanh(X @ u1))[:, None] * v_outs[0][None, :],
        )

    # Era 4 Null: pure noise around base law (NO compositional law to synthesize -> tests U2-H7)
    era4_null = _make_batch(n_target_cal, n_target_val, n_test, zero_fn)

    # Era 5 Depth-2 Chaining: composes Era-4 synthesized concept g4(X) with Era-3 concept c3(X)!
    use_gated_5 = bool(rng.integers(0, 2))
    comp5_kind = "GATED_DEPTH2" if use_gated_5 else "BILINEAR_DEPTH2"

    def _delta5(X: np.ndarray) -> np.ndarray:
        c1 = X @ u1
        c2 = X @ u2
        c3 = X @ u3
        g4 = (np.tanh(c1) * c2) if (diverse_eras and comp4_kind == "GATED_INTERACTION") else (c1 * c2)
        feat5 = (np.tanh(g4) * c3) if use_gated_5 else (g4 * c3)
        # Clip extreme 3rd-order tails mildly for realistic physical saturation
        feat5 = np.clip(feat5, -6.0, 6.0)
        return feat5[:, None] * (1.05 * v_outs[4][None, :])

    era5_depth2 = _make_batch(n_target_cal + 20, n_target_val + 20, n_test, _delta5)

    return CompositionalMultiEraData(
        d_in=d_in,
        d_out=d_out,
        base_batch=base_batch,
        prior_eras=prior_eras,
        single_era_matched=single_era_matched,
        era4_composed=era4_composed,
        era4_null=era4_null,
        era5_depth2=era5_depth2,
        comp_kind_era4=comp4_kind,
        comp_kind_era5=comp5_kind,
    )


# =============================================================================
# Study U2-5: Active EIG Inquiry, Correlated-Parent DAG Revision, & Heterogeneous FFL
# =============================================================================

class ActionCoupledInquiryEnv:
    """Interactive world where passive actions induce high parent correlation (rho ~ 0.85),
    while active EIG inquiry can choose decorrelating actions from a candidate action menu.
    """

    def __init__(self, seed: int, d_o: int = 12, d_a: int = 4, d_out: int = 6, noise_std: float = 0.22) -> None:
        self.rng = np.random.default_rng(seed)
        self.d_o = d_o
        self.d_a = d_a
        self.d_in = d_o + d_a
        self.d_out = d_out
        self.noise_std = noise_std

        Qo = _random_orthogonal(d_o, self.rng)
        # Construct 4 concept vectors with distinct action sensitivities (nabla_A c_i not parallel!)
        self.u1 = np.concatenate([Qo[:, 0] * 0.45, np.array([1.25, 0.15, 0.0, 0.0])])
        self.u2 = np.concatenate([Qo[:, 1] * 0.45, np.array([0.15, 1.25, 0.0, 0.0])])
        self.u3 = np.concatenate([Qo[:, 2] * 0.45, np.array([0.0, 0.0, 1.25, 0.15])])
        self.u4 = np.concatenate([Qo[:, 3] * 0.45, np.array([0.0, 0.0, 0.15, 1.25])])
        for u in (self.u1, self.u2, self.u3, self.u4):
            u /= linalg.norm(u)

        self.W_base = self.rng.standard_normal((self.d_in, d_out)) * 0.22
        self.v_out = [self.rng.standard_normal(d_out) for _ in range(5)]
        self.v_out = [v / linalg.norm(v) * 1.8 for v in self.v_out]

        # Candidate action pool spanning correlated AND decorrelating corners in [-2, 2]^4
        cand = []
        for s0 in (-1.8, 0.0, 1.8):
            for s1 in (-1.8, 0.0, 1.8):
                for s2 in (-1.5, 1.5):
                    if s0 == 0.0 and s1 == 0.0:
                        continue
                    cand.append([s0, s1, s2, -s2 * 0.5])
        self.candidate_actions = np.array(cand, dtype=np.float64)

    def sample_obs(self, n: int) -> np.ndarray:
        return self.rng.standard_normal((n, self.d_o))

    def sample_passive_actions(self, n: int, rho: float = 0.85) -> np.ndarray:
        """Passive policy with strong correlation rho=0.85 between a0 and a1 (Counterexample U2-C4)."""
        z0 = self.rng.standard_normal(n)
        z1 = rho * z0 + np.sqrt(max(1.0 - rho * rho, 1e-6)) * self.rng.standard_normal(n)
        z2 = self.rng.standard_normal(n)
        z3 = rho * z2 + np.sqrt(max(1.0 - rho * rho, 1e-6)) * self.rng.standard_normal(n)
        return np.column_stack([z0, z1, z2, z3]) * 0.75

    def sample_active_eval_actions(self, n: int) -> np.ndarray:
        """Uniform balanced evaluation actions across full action support."""
        return self.rng.uniform(-1.8, 1.8, size=(n, self.d_a))

    def step_base(self, O: np.ndarray, A: np.ndarray) -> np.ndarray:
        X = np.hstack([O, A])
        return X @ self.W_base + self.rng.standard_normal((len(X), self.d_out)) * self.noise_std

    def step_era_concept(self, O: np.ndarray, A: np.ndarray, idx: int) -> np.ndarray:
        X = np.hstack([O, A])
        u = (self.u1, self.u2, self.u3, self.u4)[idx]
        return X @ self.W_base + (X @ u)[:, None] * self.v_out[idx][None, :] + self.rng.standard_normal((len(X), self.d_out)) * self.noise_std

    def step_composite_12(self, O: np.ndarray, A: np.ndarray, *, include_linear: bool = False) -> np.ndarray:
        X = np.hstack([O, A])
        c1 = X @ self.u1
        c2 = X @ self.u2
        delta = (c1 * c2)[:, None] * self.v_out[4][None, :]
        if include_linear:
            delta = delta + 0.55 * (c1[:, None] * self.v_out[0][None, :] + c2[:, None] * self.v_out[1][None, :])
        return X @ self.W_base + delta + self.rng.standard_normal((len(X), self.d_out)) * self.noise_std

    def step_heterogeneous_law(self, O: np.ndarray, A: np.ndarray) -> np.ndarray:
        """World combining linear + bilinear + gated effects (for U2-H12 Heterogeneous FFL)."""
        X = np.hstack([O, A])
        c1 = X @ self.u1
        c2 = X @ self.u2
        c3 = X @ self.u3
        delta = (
            0.75 * c1[:, None] * self.v_out[0][None, :]
            + 0.85 * (c1 * c2)[:, None] * self.v_out[4][None, :]
            + 0.85 * (np.tanh(c2) * c3)[:, None] * self.v_out[2][None, :]
        )
        return X @ self.W_base + delta + self.rng.standard_normal((len(X), self.d_out)) * self.noise_std
