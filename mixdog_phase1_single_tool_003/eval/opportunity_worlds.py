"""Evaluator-only sensory interventions on the six-action SOW-1 dynamics."""

from dataclasses import dataclass, replace

import numpy as np

from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import WorldBundle


REGIMES = {
    "control": "Stock 10-dimensional SOW-1.",
    "wide_distractors": "One state channel, 95 action-independent slow distractors (SD 8), jointly rotated.",
    "phase_entangled": "Three independent uniform carrier phases; the signed state modulates a fourth complex channel at their summed phase.",
    "sensor_shift": "Stock SOW-1 with an independent orthogonal sensor rotation at target evaluation; separate target calibration.",
    "small_data": "Stock SOW-1 with 60 rather than 180 training episodes.",
}
CARRIER_RADII = np.array([0.80, 1.35, 2.05])


@dataclass(frozen=True)
class OpportunityWorld:
    bundle: WorldBundle
    target_rotation: np.ndarray | None
    target_calibration: EpisodeBatch | None
    probe_data: EpisodeBatch | None = None
    probe_state: np.ndarray | None = None


def _rng(root, stream):
    return np.random.default_rng(np.random.SeedSequence(root, spawn_key=(stream,)))


def _rotation(rng, dim):
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    return q * np.sign(np.diag(r))


def build_opportunity_world(root: int, regime: str, *, probe_episodes: int = 0) -> OpportunityWorld:
    if not 2300400 <= root <= 2300499 or regime not in REGIMES:
        raise ValueError((root, regime))
    stock = create_world_spec("SOW-1", root)
    wide = regime == "wide_distractors"
    rotation = _rotation(_rng(root, 5), 96) if wide else stock.rot_matrix
    target_rotation = (
        _rotation(_rng(root, 5), 10) if regime == "sensor_shift" else rotation
    )

    def draw(stream, n, horizon, *, target=False):
        ds = sample_episodes(
            stock, n, horizon, _rng(root, stream),
            ood_nuisance_shift=target and regime != "sensor_shift",
        )
        rng = _rng(root, stream + 10)
        u = ds.canonical_u
        rot = target_rotation if target else rotation
        if wide:
            scale = 16.0 if target else 8.0
            distractors = np.empty((*u.shape, 95))
            distractors[:, 0] = rng.normal(0.0, scale, (n, 95))
            for t in range(horizon):
                rho = 0.99995
                distractors[:, t + 1] = (
                    rho * distractors[:, t] + scale * np.sqrt(1 - rho**2) * rng.normal(size=(n, 95))
                )
            raw = np.concatenate((u[..., None], distractors), axis=-1)
        elif regime == "phase_entangled":
            phase = rng.uniform(-np.pi, np.pi, (*u.shape, 3))
            carrier = CARRIER_RADII * np.exp(1j * phase)
            modulated = u * np.exp(1j * phase.sum(axis=-1))
            complex_channels = np.concatenate((carrier, modulated[..., None]), axis=-1)
            pairs = np.stack((complex_channels.real, complex_channels.imag), axis=-1)
            raw = np.concatenate((pairs.reshape(*u.shape, 8), ds.nuisance[..., 2:]), axis=-1)
        elif regime == "sensor_shift" and target:
            x = ds.batch.obs @ stock.rot_matrix @ rot.T
            return replace(ds, batch=EpisodeBatch(x, ds.batch.actions, stock.n_actions))
        else:
            return ds
        x = raw @ rot.T + rng.normal(0.0, stock.obs_noise_std, raw.shape)
        return replace(ds, batch=EpisodeBatch(x, ds.batch.actions, stock.n_actions))

    train = draw(1, 60 if regime == "small_data" else 180, 5)
    eval_id = draw(2, 160, 8)
    eval_ood = draw(3, 160, 5, target=True)
    calibration = draw(4, 180, 5, target=True).batch if regime == "sensor_shift" else None
    probe = draw(6, probe_episodes, 5, target=regime == "sensor_shift") if probe_episodes else None
    spec = replace(stock, obs_dim=rotation.shape[0], rot_matrix=rotation)
    seeds = dict(root=root, spec=0, train=1, eval_id=2, eval_ood=3, target_calibration=4, rotation=5)
    return OpportunityWorld(
        WorldBundle(regime, spec, train, eval_id, eval_ood, None, seeds, None),
        target_rotation, calibration,
        probe.batch if probe is not None else None, probe.canonical_u if probe is not None else None,
    )


def oracle_inverse(x: np.ndarray, rotation: np.ndarray, regime: str) -> np.ndarray:
    """Privileged sensor inverse on noisy observed x; does not read clean state."""
    raw = x @ rotation
    if regime == "wide_distractors":
        return raw[..., 0]
    if regime == "phase_entangled":
        pairs = raw[..., :8:2] + 1j * raw[..., 1:8:2]
        phase = np.angle(pairs[..., :3]).sum(axis=-1)
        return (pairs[..., 3] * np.exp(-1j * phase)).real
    mixed = raw[..., 0] - 0.25 * raw[..., 6]
    lo, hi = mixed - 0.25, mixed + 0.25
    for _ in range(24):
        mid = (lo + hi) * 0.5
        below = mid + 0.25 * np.tanh(mid) < mixed
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (lo + hi) * 0.5
