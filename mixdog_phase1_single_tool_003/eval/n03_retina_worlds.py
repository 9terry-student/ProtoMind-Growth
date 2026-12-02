"""Evaluator-only width-cued retina and an observation-only calibrated inverse."""

from dataclasses import replace

import numpy as np

from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import WorldBundle
from mixdog_phase1_single_tool_003.eval.opportunity_worlds import OpportunityWorld, _rng


PIXELS = np.arange(48)
MID = 23.5
SPAN = 17.5
LATENT_SCALE = 2.2
WIDTHS = (2.55, 1.05, 1.05, 1.05)
NOISE = 0.025


def _positions(u):
    return MID + SPAN * np.tanh(u / LATENT_SCALE)


def _templates(p, width):
    return np.exp(-0.5 * ((PIXELS - np.asarray(p)[..., None]) / width) ** 2)


def build_retina_world(root, *, probe_episodes):
    if not 2300410 <= root <= 2300421:
        raise ValueError(root)
    stock = create_world_spec("SOW-1", root)

    def draw(stream, n, horizon, *, ood=False):
        ds = sample_episodes(stock, n, horizon, _rng(root, stream))
        rng = _rng(root, 16 + stream)
        nuisance = np.empty((n, horizon + 1, len(WIDTHS) - 1))
        stationary_sigma = 0.8 if ood else 0.65
        rho = 0.83 if ood else 0.90
        nuisance[:, 0] = rng.normal(0, stationary_sigma, size=nuisance[:, 0].shape)
        for t in range(horizon):
            nuisance[:, t + 1] = (
                rho * nuisance[:, t]
                + stationary_sigma * np.sqrt(1 - rho**2) * rng.normal(size=nuisance[:, t].shape)
            )
        positions = _positions(np.concatenate((ds.canonical_u[..., None], nuisance), axis=-1))
        x = sum(_templates(positions[..., j], w) for j, w in enumerate(WIDTHS))
        x += rng.normal(0, NOISE, size=x.shape)
        return replace(ds, batch=EpisodeBatch(x, ds.batch.actions, stock.n_actions))

    train, test, ood = draw(1, 180, 5), draw(2, 160, 8), draw(3, 160, 5, ood=True)
    probe = draw(6, probe_episodes, 5)
    spec = replace(stock, obs_dim=len(PIXELS), rot_matrix=None)
    bundle = WorldBundle(
        "retina", spec, train, test, ood, None,
        dict(root=root, train=1, eval_id=2, eval_ood=3, probe=6), None,
    )
    return OpportunityWorld(bundle, None, None, probe.batch, probe.canonical_u)


class RetinaInverse:
    def __init__(self):
        self.grid = np.arange(6.25, 41, 0.25)
        self.banks = {w: _templates(self.grid, w) for w in set(WIDTHS)}
        self.norm = {w: (bank**2).sum(axis=1) for w, bank in self.banks.items()}

    def _match(self, residual, w):
        score = 2 * residual @ self.banks[w].T - self.norm[w]
        row = np.arange(len(residual))
        i = score.argmax(axis=1)
        lo = score[row, np.maximum(i - 1, 0)]
        mid = score[row, i]
        hi = score[row, np.minimum(i + 1, len(self.grid) - 1)]
        denom = 2 * (lo + hi - 2 * mid)
        delta = np.divide(lo - hi, denom, out=np.zeros_like(mid), where=denom < 0)
        interior = (i > 0) & (i + 1 < len(self.grid))
        p = self.grid[i] + np.where(interior, np.clip(delta, -0.5, 0.5) * 0.25, 0)
        return p, _templates(p, w)

    def __call__(self, obs):
        original_shape = obs.shape[:-1]
        x = obs.reshape(-1, len(PIXELS))
        best = np.full(len(x), np.inf)
        target = np.zeros(len(x))
        for order in ((0, 1, 2, 3), (1, 0, 2, 3), (1, 2, 0, 3), (1, 2, 3, 0)):
            residual = x.copy()
            pred = np.zeros((len(WIDTHS), *x.shape))
            for _ in range(6):
                for j in order:
                    residual += pred[j]
                    p, pred[j] = self._match(residual, WIDTHS[j])
                    residual -= pred[j]
                    if j == 0:
                        target_p = p
            err = (residual**2).sum(axis=1)
            target = np.where(err < best, target_p, target)
            best = np.minimum(err, best)
        return (LATENT_SCALE * np.arctanh((target - MID) / SPAN)).reshape(original_shape)
