"""EVALUATOR_ONLY: Phase 1 Single-Tool Scalar Operational Worlds (SOW-1..SOW-4).

All worlds share an identical 1D scalar sensory-action interface (obs_dim=10, n_actions=6)
with per-seed random action index permutations and per-seed random orthogonal mixing.

SOW-1: Scalar Affine Tool Aff+(1): s' = gamma_a * s + delta_a, u(s) = s
SOW-2: Conjugate Power/Log Tool: s' = c_a * s^(p_a) (s > 0), u(s) = log(s), Psi acts on raw s
SOW-3: Conjugate Hyperbolic/Atanh Tool: s' = tanh(gamma_a * atanh(s) + delta_a), u(s) = atanh(s), Psi acts on raw s
SOW-4: Non-Linearizable Folding Negative Control: s' = sin(2.5*s + theta_a) + 0.3*cos(2*s), no 1D Aff+(1) conjugacy

PROVENANCE: EVALUATOR_ONLY. NEVER imported by core/.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from mixdog_phase1_single_tool.core.types import AffineOperator, EpisodeBatch


# Base Aff+(1) generators before per-seed random permutation:
# 0: identity, 1/2: inverse shifts, 3/4: inverse scalings, 5: combined affine (equals 3 then 1)
BASE_GENERATORS: Tuple[Tuple[float, float], ...] = (
    (1.0, 0.0),
    (1.0, 0.35),
    (1.0, -0.35),
    (1.25, 0.0),
    (1.0 / 1.25, 0.0),
    (1.25, 0.35),
)

SOW4_PHASES: Tuple[float, ...] = (-1.2, -0.5, 0.0, 0.6, 1.3, 2.0)


@dataclass
class WorldSpec:
    world_type: str  # "SOW-1" | "SOW-2" | "SOW-3" | "SOW-4"
    seed: int
    obs_noise_std: float = 0.01
    obs_dim: int = 10
    n_actions: int = 6
    rot_matrix: Optional[np.ndarray] = None
    action_perm: Optional[np.ndarray] = None  # perm[observed_a] = canonical_idx
    generators: Optional[List[Tuple[float, float]]] = None  # indexed by observed_a
    sow4_thetas: Optional[List[float]] = None  # indexed by observed_a
    osc_omega: float = 0.73


@dataclass
class WorldDataset:
    batch: EpisodeBatch
    raw_s: np.ndarray  # (n_ep, T+1) EVALUATOR_ONLY
    canonical_u: np.ndarray  # (n_ep, T+1) EVALUATOR_ONLY (equals raw_s for SOW-4)
    nuisance: np.ndarray  # (n_ep, T+1, 4) EVALUATOR_ONLY
    echo: np.ndarray  # (n_ep, T+1, 2) EVALUATOR_ONLY


def create_world_spec(
    world_type: str,
    seed: int,
    obs_noise_std: float = 0.01,
) -> WorldSpec:
    if world_type not in ("SOW-1", "SOW-2", "SOW-3", "SOW-4"):
        raise ValueError(f"Unknown world_type: {world_type}")
    rng = np.random.default_rng(seed)
    # Random orthogonal mixing matrix R in O(10)
    raw_m = rng.standard_normal((10, 10))
    q_mat, r_mat = np.linalg.qr(raw_m)
    signs = np.sign(np.diag(r_mat))
    signs[signs == 0] = 1.0
    rot = q_mat * signs[None, :]

    perm = rng.permutation(6)
    if world_type in ("SOW-1", "SOW-2", "SOW-3"):
        gens = [BASE_GENERATORS[int(perm[a])] for a in range(6)]
        thetas = None
    else:
        gens = None
        thetas = [SOW4_PHASES[int(perm[a])] for a in range(6)]

    return WorldSpec(
        world_type=world_type,
        seed=seed,
        obs_noise_std=obs_noise_std,
        rot_matrix=rot,
        action_perm=perm,
        generators=gens,
        sow4_thetas=thetas,
    )


def _u_to_raw_s(world_type: str, u: np.ndarray) -> np.ndarray:
    if world_type == "SOW-1":
        return u.copy()
    if world_type == "SOW-2":
        return np.exp(u)
    if world_type == "SOW-3":
        return np.tanh(u)
    return u.copy()


def _sensory_features_raw_s(world_type: str, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Smoothly invertible nonlinear embeddings acting directly on raw state s."""
    if world_type == "SOW-2":
        # Strictly positive raw s = exp(u); NO log(s) feature provided!
        g1 = s / (1.0 + 0.15 * s)
        g2 = np.sqrt(np.maximum(s, 1e-8))
        g3 = 1.0 / (1.0 + s)
        g4 = s / (1.0 + s * s)
        return g1, g2, g3, g4
    if world_type == "SOW-3":
        # Bounded raw s = tanh(u) in (-1, 1); NO atanh(s) feature provided!
        g1 = s + 0.25 * (s ** 3)
        g2 = s * s
        g3 = np.sin(1.4 * s)
        g4 = np.cos(1.4 * s)
        return g1, g2, g3, g4
    # SOW-1 and SOW-4
    g1 = s + 0.25 * np.tanh(s)
    g2 = np.sinh(0.45 * np.clip(s, -4.5, 4.5))
    g3 = 0.5 * np.cos(0.7 * s)
    g4 = 0.4 * s / np.sqrt(1.0 + s * s)
    return g1, g2, g3, g4


def render_observation(
    spec: WorldSpec,
    s: np.ndarray,
    nu: np.ndarray,
    echo: np.ndarray,
    rng: np.random.Generator,
    noise_std_override: Optional[float] = None,
) -> np.ndarray:
    """Renders raw sensory vector x = Psi(s, nu, echo) @ R^T + eps."""
    assert spec.rot_matrix is not None
    g1, g2, g3, g4 = _sensory_features_raw_s(spec.world_type, s)
    raw = np.stack(
        [
            g1 + 0.25 * nu[..., 2],
            g2 - 0.20 * nu[..., 0],
            g3 + 0.25 * echo[..., 0],
            g4 + 0.25 * nu[..., 3],
            nu[..., 0],
            nu[..., 1],
            nu[..., 2],
            nu[..., 3],
            echo[..., 0],
            echo[..., 1],
        ],
        axis=-1,
    )
    x = raw @ spec.rot_matrix.T
    sig = spec.obs_noise_std if noise_std_override is None else noise_std_override
    if sig > 0.0:
        x = x + rng.normal(0.0, sig, size=x.shape)
    return x


def _echo_from_action(a: np.ndarray, phase_shift: float = 0.0) -> np.ndarray:
    angle = 1.1 * a.astype(np.float64) + 0.3 + phase_shift
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def _step_nuisance(
    nu: np.ndarray,
    omega: float,
    rng: np.random.Generator,
    ar_std: float = 0.8,
) -> np.ndarray:
    c, s = np.cos(omega), np.sin(omega)
    nu_next = np.empty_like(nu)
    # 0,1: 100% deterministic 2D planar oscillator
    nu_next[..., 0] = c * nu[..., 0] - s * nu[..., 1]
    nu_next[..., 1] = s * nu[..., 0] + c * nu[..., 1]
    # 2: static per-episode offset (100% predictable!)
    nu_next[..., 2] = nu[..., 2]
    # 3: stationary stochastic AR(1)
    nu_next[..., 3] = 0.6 * nu[..., 3] + ar_std * rng.standard_normal(nu.shape[:-1])
    return nu_next


def step_canonical_state(
    spec: WorldSpec,
    u: np.ndarray,
    actions: np.ndarray,
) -> np.ndarray:
    """Steps latent state u (canonical u for SOW-1..3; raw s for SOW-4)."""
    u_next = np.empty_like(u)
    if spec.world_type in ("SOW-1", "SOW-2", "SOW-3"):
        assert spec.generators is not None
        for a in range(spec.n_actions):
            mask = actions == a
            if np.any(mask):
                g, d = spec.generators[a]
                u_next[mask] = g * u[mask] + d
    else:
        assert spec.sow4_thetas is not None
        for a in range(spec.n_actions):
            mask = actions == a
            if np.any(mask):
                th = spec.sow4_thetas[a]
                u_next[mask] = np.sin(2.5 * u[mask] + th) + 0.3 * np.cos(2.0 * u[mask])
    return u_next


def sample_episodes(
    spec: WorldSpec,
    n_episodes: int,
    horizon: int,
    rng: np.random.Generator,
    ood_nuisance_shift: bool = False,
    fixed_actions: Optional[np.ndarray] = None,
    init_u_range: Optional[Tuple[float, float]] = None,
    noise_std_override: Optional[float] = None,
) -> WorldDataset:
    """Samples exogenous randomized episodes without clipping."""
    if init_u_range is None:
        if spec.world_type in ("SOW-1", "SOW-2", "SOW-3"):
            u_lo, u_hi = -0.65, 0.65
        else:
            u_lo, u_hi = -1.5, 1.5
    else:
        u_lo, u_hi = init_u_range

    u_arr = np.empty((n_episodes, horizon + 1), dtype=np.float64)
    s_arr = np.empty((n_episodes, horizon + 1), dtype=np.float64)
    nu_arr = np.empty((n_episodes, horizon + 1, 4), dtype=np.float64)
    echo_arr = np.empty((n_episodes, horizon + 1, 2), dtype=np.float64)
    obs_arr = np.empty((n_episodes, horizon + 1, spec.obs_dim), dtype=np.float64)

    if fixed_actions is not None:
        act_arr = fixed_actions.astype(np.int64)
    else:
        act_arr = rng.integers(0, spec.n_actions, size=(n_episodes, horizon), dtype=np.int64)

    nu_scale = 2.0 if ood_nuisance_shift else 1.0
    nu_stat_shift = 1.5 if ood_nuisance_shift else 0.0
    omega = -1.3 * spec.osc_omega if ood_nuisance_shift else spec.osc_omega
    echo_phase = 1.0 if ood_nuisance_shift else 0.0

    # Initial states
    u_arr[:, 0] = rng.uniform(u_lo, u_hi, size=n_episodes)
    s_arr[:, 0] = _u_to_raw_s(spec.world_type, u_arr[:, 0])
    phi0 = rng.uniform(0.0, 2.0 * np.pi, size=n_episodes)
    rad0 = nu_scale * rng.uniform(0.6, 1.4, size=n_episodes)
    nu_arr[:, 0, 0] = rad0 * np.cos(phi0)
    nu_arr[:, 0, 1] = rad0 * np.sin(phi0)
    nu_arr[:, 0, 2] = nu_stat_shift + nu_scale * rng.normal(0.0, 1.0, size=n_episodes)
    nu_arr[:, 0, 3] = nu_scale * rng.normal(0.0, 1.0, size=n_episodes)
    a_prev = rng.integers(0, spec.n_actions, size=n_episodes)
    echo_arr[:, 0] = _echo_from_action(a_prev, phase_shift=echo_phase)
    obs_arr[:, 0] = render_observation(
        spec, s_arr[:, 0], nu_arr[:, 0], echo_arr[:, 0], rng, noise_std_override
    )

    for t in range(horizon):
        u_arr[:, t + 1] = step_canonical_state(spec, u_arr[:, t], act_arr[:, t])
        s_arr[:, t + 1] = _u_to_raw_s(spec.world_type, u_arr[:, t + 1])
        nu_arr[:, t + 1] = _step_nuisance(nu_arr[:, t], omega, rng, ar_std=0.8 * nu_scale)
        echo_arr[:, t + 1] = _echo_from_action(act_arr[:, t], phase_shift=echo_phase)
        obs_arr[:, t + 1] = render_observation(
            spec, s_arr[:, t + 1], nu_arr[:, t + 1], echo_arr[:, t + 1], rng, noise_std_override
        )

    batch = EpisodeBatch(obs=obs_arr, actions=act_arr, n_actions=spec.n_actions)
    return WorldDataset(
        batch=batch,
        raw_s=s_arr,
        canonical_u=u_arr,
        nuisance=nu_arr,
        echo=echo_arr,
    )


def ground_truth_algebraic_relations(spec: WorldSpec) -> Dict[str, object]:
    """EVALUATOR_ONLY ground-truth algebraic relation sets for SOW-1..3."""
    assert spec.generators is not None
    m = spec.n_actions
    ops = [AffineOperator(a=g, b=d) for g, d in spec.generators]
    id_op = AffineOperator(a=1.0, b=0.0)
    tol = 1e-6

    def comp(word: Sequence[int]) -> AffineOperator:
        op = AffineOperator(a=1.0, b=0.0)
        for a in word:
            op = ops[a].compose(op)
        return op

    identities = {a for a in range(m) if ops[a].l2_std_distance(id_op) <= tol}
    inverse_pairs = {
        (a, b)
        for a in range(m)
        for b in range(a, m)
        if max(comp((a, b)).l2_std_distance(id_op), comp((b, a)).l2_std_distance(id_op)) <= tol
    }
    commuting_pairs = {
        (a, b)
        for a in range(m)
        for b in range(a + 1, m)
        if comp((a, b)).l2_std_distance(comp((b, a))) <= tol
    }
    non_commuting_pairs = {
        (a, b)
        for a in range(m)
        for b in range(a + 1, m)
        if comp((a, b)).l2_std_distance(comp((b, a))) > tol
    }
    words2 = [(a, b) for a in range(m) for b in range(m)]
    word2_equiv = set()
    for i in range(len(words2)):
        for j in range(i + 1, len(words2)):
            if words2[i] == (words2[j][1], words2[j][0]):
                continue
            if comp(words2[i]).l2_std_distance(comp(words2[j])) <= tol:
                word2_equiv.add((words2[i], words2[j]))

    return {
        "identities": identities,
        "inverse_pairs": inverse_pairs,
        "commuting_pairs": commuting_pairs,
        "non_commuting_pairs": non_commuting_pairs,
        "word2_equivalences": word2_equiv,
    }
