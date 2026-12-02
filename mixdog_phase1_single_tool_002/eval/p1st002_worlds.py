"""EVALUATOR_ONLY worlds and reproducible episode streams for P1ST-002."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool.eval.scalar_worlds import (
    WorldDataset,
    WorldSpec,
    _echo_from_action,
    _step_nuisance,
    _u_to_raw_s,
    create_world_spec,
    render_observation,
    sample_episodes,
    step_canonical_state,
)

WORLD_KEYS = (
    "SOW1_s001",
    "SOW1_s008",
    "SOW2_s001",
    "SOW3_s001",
    "SOW4_s001",
    "SOW5_k1_s001",
    "SOW5_k4_s001",
    "SOW6_abelian_s001",
)
WORLD_TYPES = ("SOW-1", "SOW-1", "SOW-2", "SOW-3", "SOW-4", "SOW-5", "SOW-5", "SOW-6")
TRANSLATIONS = (0.0, 0.35, -0.35, 0.2, -0.2, 0.5)
StateStep = Callable[[WorldSpec, np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class WorldBundle:
    world_type: str
    spec: WorldSpec
    train: WorldDataset
    eval_id: WorldDataset
    eval_ood: WorldDataset
    c5_tail: WorldDataset | None
    seeds: dict[str, int]
    kappa: float | None


def step_sow5(spec: WorldSpec, u: np.ndarray, actions: np.ndarray, kappa: float) -> np.ndarray:
    out = step_canonical_state(spec, u, actions)
    mask = spec.action_perm[actions] == 5
    x = u[mask]
    target = 1.25 * (x + kappa * np.tanh(x)) + 0.35
    # psi is increasing and |psi(v) - v| <= kappa.
    lo, hi = target - kappa, target + kappa
    for _ in range(56):
        mid = (lo + hi) * 0.5
        below = mid + kappa * np.tanh(mid) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    out[mask] = (lo + hi) * 0.5
    return out


def sample_with_state_step(
    spec: WorldSpec,
    n_episodes: int,
    horizon: int,
    rng: np.random.Generator,
    *,
    state_step: StateStep = step_canonical_state,
    ood_nuisance_shift: bool = False,
    fixed_actions: np.ndarray | None = None,
    init_u_range: tuple[float, float] | None = None,
    noise_std_override: float | None = None,
) -> WorldDataset:
    if init_u_range is None:
        init_u_range = (-1.5, 1.5) if spec.world_type == "SOW-4" else (-0.65, 0.65)
    shape = (n_episodes, horizon + 1)
    u, s = np.empty(shape), np.empty(shape)
    nu, echo = np.empty((*shape, 4)), np.empty((*shape, 2))
    obs = np.empty((*shape, spec.obs_dim))
    actions = (
        fixed_actions.astype(np.int64)
        if fixed_actions is not None
        else rng.integers(0, spec.n_actions, size=(n_episodes, horizon), dtype=np.int64)
    )
    nu_scale = 2.0 if ood_nuisance_shift else 1.0
    nu_stat_shift = 1.5 if ood_nuisance_shift else 0.0
    omega = -1.3 * spec.osc_omega if ood_nuisance_shift else spec.osc_omega
    echo_phase = 1.0 if ood_nuisance_shift else 0.0

    u[:, 0] = rng.uniform(*init_u_range, size=n_episodes)
    s[:, 0] = _u_to_raw_s(spec.world_type, u[:, 0])
    phi0 = rng.uniform(0.0, 2.0 * np.pi, size=n_episodes)
    rad0 = nu_scale * rng.uniform(0.6, 1.4, size=n_episodes)
    nu[:, 0, 0] = rad0 * np.cos(phi0)
    nu[:, 0, 1] = rad0 * np.sin(phi0)
    nu[:, 0, 2] = nu_stat_shift + nu_scale * rng.normal(0.0, 1.0, size=n_episodes)
    nu[:, 0, 3] = nu_scale * rng.normal(0.0, 1.0, size=n_episodes)
    a_prev = rng.integers(0, spec.n_actions, size=n_episodes)
    echo[:, 0] = _echo_from_action(a_prev, phase_shift=echo_phase)
    obs[:, 0] = render_observation(spec, s[:, 0], nu[:, 0], echo[:, 0], rng, noise_std_override)

    for t in range(horizon):
        u[:, t + 1] = state_step(spec, u[:, t], actions[:, t])
        s[:, t + 1] = _u_to_raw_s(spec.world_type, u[:, t + 1])
        nu[:, t + 1] = _step_nuisance(nu[:, t], omega, rng, ar_std=0.8 * nu_scale)
        echo[:, t + 1] = _echo_from_action(actions[:, t], phase_shift=echo_phase)
        obs[:, t + 1] = render_observation(
            spec, s[:, t + 1], nu[:, t + 1], echo[:, t + 1], rng, noise_std_override
        )
    return WorldDataset(EpisodeBatch(obs, actions, spec.n_actions), s, u, nu, echo)


def _concat(a: WorldDataset, b: WorldDataset) -> WorldDataset:
    return WorldDataset(
        EpisodeBatch(
            np.concatenate((a.batch.obs, b.batch.obs)),
            np.concatenate((a.batch.actions, b.batch.actions)),
            a.batch.n_actions,
        ),
        np.concatenate((a.raw_s, b.raw_s)),
        np.concatenate((a.canonical_u, b.canonical_u)),
        np.concatenate((a.nuisance, b.nuisance)),
        np.concatenate((a.echo, b.echo)),
    )


def build_world_bundle(root: int, world_key: str) -> WorldBundle:
    world_idx = WORLD_KEYS.index(world_key)
    world_type = WORLD_TYPES[world_idx]
    streams = ("spec", "train", "eval_id", "eval_ood", "c5_pos", "c5_neg", "transfer", "invariance", "laws", "planning")
    seeds = {
        name: int(np.random.SeedSequence([root, world_idx, stream]).generate_state(1)[0])
        for stream, name in enumerate(streams, 1)
    }
    rendering_type = "SOW-1" if world_type in ("SOW-5", "SOW-6") else world_type
    spec = create_world_spec(rendering_type, seeds["spec"], 0.08 if world_key == "SOW1_s008" else 0.01)
    kappa = {"SOW5_k1_s001": 1.0, "SOW5_k4_s001": 4.0}.get(world_key)

    if world_type == "SOW-6":
        spec.generators = [(1.0, TRANSLATIONS[a]) for a in spec.action_perm]

    def draw(stream: str, n: int, horizon: int, **options) -> WorldDataset:
        rng = np.random.default_rng(seeds[stream])
        if kappa is not None:
            return sample_with_state_step(
                spec, n, horizon, rng, state_step=lambda w, u, a: step_sow5(w, u, a, kappa), **options
            )
        return sample_episodes(spec, n, horizon, rng, **options)

    train = draw("train", 180, 5)
    eval_id = draw("eval_id", 160, 8)
    eval_ood = draw("eval_ood", 160, 5, ood_nuisance_shift=True)
    tail = None
    bounds = {"SOW-1": (2.2, 3.2), "SOW-3": (1.8, 2.5)}.get(world_type)
    if bounds is not None:
        lo, hi = bounds
        tail = _concat(
            draw("c5_pos", 80, 2, init_u_range=(lo, hi)),
            draw("c5_neg", 80, 2, init_u_range=(-hi, -lo)),
        )
    return WorldBundle(world_type, spec, train, eval_id, eval_ood, tail, seeds, kappa)
