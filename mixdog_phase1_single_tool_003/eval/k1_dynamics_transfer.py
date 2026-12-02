"""EVALUATOR_ONLY mechanics and scoring for the E-031 transfer probe."""

from dataclasses import dataclass

import numpy as np

from mixdog_phase1_single_tool.eval.metrics import fit_affine_gauge_z_to_u, eval_latent_rollout_nmse
from mixdog_phase1_single_tool.eval.scalar_worlds import _echo_from_action, render_observation
from mixdog_phase1_single_tool_002.core.lc_jepa import latent_trajectories
from mixdog_phase1_single_tool_003.core.lc2 import LC2, PENALTIES

CORRECT = "dpr_correct_f"
WRONG = "dpr_other_world_f"
RANDOM = "dpr_random_f"
ABLATED = "dpr_correct_f_initial_state_ablated"
CONTROLS = (WRONG, RANDOM, ABLATED)
HORIZON = 5


@dataclass(frozen=True)
class DPR:
    slopes: np.ndarray
    offsets: np.ndarray
    weights: np.ndarray
    intercept: float
    residual_target_ratio: float | None

    def encode(self, obs):
        return obs @ self.weights + self.intercept

    def rollout_latent(self, obs, actions, *, ablate_initial=False):
        initial = np.zeros(len(obs)) if ablate_initial else self.encode(obs)
        return latent_trajectories(initial, actions, self.slopes, self.offsets)[:, -1]


def fit_dpr(batch, slopes, offsets):
    actions = batch.actions
    gains = np.cumprod(slopes[actions], axis=1)
    delta = latent_trajectories(np.zeros(len(actions)), actions, slopes, offsets)[:, 1:]
    echo = np.eye(batch.n_actions)[actions]
    directions = gains / np.linalg.norm(gains, axis=1, keepdims=True)

    def project(values):
        return (values - np.einsum("et,etd,es->esd", directions, values, directions)).reshape(
            actions.size, values.shape[-1]
        )

    x = project(batch.obs[:, 1:])
    e = project(echo)
    y = project(delta[..., None]).ravel()
    residual_target = y - e @ np.linalg.lstsq(e, y, rcond=None)[0]
    target_energy = y @ y
    ratio = float((residual_target @ residual_target) / target_energy) if target_energy else None
    fit = np.linalg.lstsq(np.column_stack((x, e)), y, rcond=None)[0]
    weights, lag_intercepts = fit[:batch.obs_dim], fit[batch.obs_dim:]
    return DPR(slopes, offsets, weights, float(lag_intercepts.mean()), ratio)


class ParentLC2(LC2):
    def _fit(self, chart, m, a, *, kind, **kwargs):
        fit = super()._fit(chart, m, a, kind=kind, **kwargs)
        if kind == "selection":
            penalty = kwargs.get("penalty")
            self._affine_candidates[PENALTIES.index(penalty)] = fit
        return fit

    def fit(self, episodes):
        self._affine_candidates = {}
        return super().fit(episodes)

    def selected_affine_f(self, batch):
        # Nonlinear fallback and claim suppression are not part of the affine transfer arm.
        losses = self.diagnostics_.selection_mse
        candidates = [i for i, loss in enumerate(losses) if loss is not None]
        if not candidates:
            return None
        fit = self._affine_candidates[min(candidates, key=losses.__getitem__)]
        z = fit.chart.h(self._measure_batch(batch.slice_episodes(self.splits_[0])))
        return np.column_stack((fit.slopes, (fit.offsets + (fit.slopes - 1) * z.mean()) / z.std()))


def echo_counterfactuals(spec, eval_id, rng):
    u = eval_id.raw_s[:, 0, None]
    nuisance = eval_id.nuisance[:, 0, None, :]
    echo = _echo_from_action(np.arange(spec.n_actions))[None, :, :]
    n, a = len(u), spec.n_actions
    return render_observation(
        spec, np.broadcast_to(u, (n, a)), np.broadcast_to(nuisance, (n, a, 4)),
        np.broadcast_to(echo, (n, a, 2)), rng, noise_std_override=0.0,
    )


def score(encode, rollout, train, eval_id, echo_obs):
    dim = train.batch.obs_dim
    train_z = encode(train.batch.obs.reshape(-1, dim))
    scale, center = fit_affine_gauge_z_to_u(train_z, train.canonical_u.ravel())
    nmse = eval_latent_rollout_nmse(rollout, scale, center, eval_id, HORIZON)

    z = encode(eval_id.batch.obs.reshape(-1, dim))
    u = eval_id.canonical_u.ravel()
    slope, intercept = fit_affine_gauge_z_to_u(u, z)
    residual = z - (slope * u + intercept)
    static = eval_id.nuisance[..., 2].ravel()
    leak = float(np.corrcoef(residual, static)[0, 1]) if residual.std() > 0 else None
    echo_z = encode(echo_obs.reshape(-1, dim)).reshape(echo_obs.shape[:2])
    return {
        "k5_nmse": nmse,
        "echo_spread": float(np.sqrt(np.var(echo_z, axis=1).mean())),
        "resid_corr_nu2": leak,
        "slope_on_u": slope,
        "gauge_to_canonical": {"scale": scale, "intercept": center},
    }


def kill_test(rows):
    roots = []
    for row in rows:
        arms = row["children"]["30"]
        correct = arms[CORRECT]["k5_nmse"]
        comparisons = {}
        for control in CONTROLS:
            nmse = arms[control]["k5_nmse"]
            threshold = None if nmse is None else 0.5 * nmse
            comparisons[control] = {
                "control_k5_nmse": nmse,
                "threshold_k5_nmse": threshold,
                "pass": correct is not None and threshold is not None and correct <= threshold,
            }
        roots.append({
            "root": row["root"], "correct_k5_nmse": correct, "comparisons": comparisons,
            "pass": all(c["pass"] for c in comparisons.values()),
        })
    passed = sum(r["pass"] for r in roots)
    return {
        "sigma": 0.01, "N": 30, "multiplier": 0.5, "required": 5, "total": len(roots),
        "passed": passed, "roots": roots,
        "outcome": "EXPLORATORY_PHENOMENON_ONLY" if passed >= 5 else "REJECT_DYNAMICS_KNOWLEDGE_SENSORY_TRANSFER",
    }
