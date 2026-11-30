"""Bayesian residual correction and label-free acquisition for a two-mode readout."""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, softmax

PATTERNS = ("zero", "indexed", "mirror", "shared", "free")
DESIGNS = (np.empty((2, 0)), np.array([[1.], [0.]]), np.array([[1.], [-1.]]),
           np.array([[1.], [1.]]), np.eye(2))
PRIORS = (.76, .06, .06, .06, .06)
COEF_SD = .45
MIN_AMPLITUDE = .08
UPDATE_PROB = .90


@dataclass(frozen=True)
class Observation:
    lane: int
    mode: int
    index: int
    trace: np.ndarray
    prediction: float


@dataclass(frozen=True)
class Posterior:
    pattern: np.ndarray
    correction: np.ndarray
    revised: np.ndarray
    change_probability: np.ndarray
    between: np.ndarray
    within: np.ndarray
    entropy: np.ndarray


class Controller:
    def __init__(self, sigma):
        self.sigma = np.maximum(np.asarray(sigma, dtype=np.float64), .025)
        self.count = np.zeros((len(sigma), 2), dtype=int)
        self.total = np.zeros_like(self.count, dtype=np.float64)

    def absorb(self, episode):
        key = episode.lane, episode.mode
        if episode.index != self.count[key]:
            raise ValueError("nonchronological lane/mode observation")
        self.count[key] += 1
        self.total[key] += episode.trace[-1, 2] - episode.prediction

    def posterior(self):
        n = len(self.sigma)
        log_evidence = np.broadcast_to(np.log(PRIORS), (n, len(PRIORS))).copy()
        means = np.zeros((n, len(PRIORS), 2))
        var = np.zeros_like(means)
        tail = np.zeros_like(means)
        for i, design in enumerate(DESIGNS[1:], 1):
            k = design.shape[1]
            scaled_n = self.count / self.sigma[:, None]**2
            precision = (design.T * scaled_n[:, None, :]) @ design + np.eye(k) / COEF_SD**2
            information = (self.total / self.sigma[:, None]**2) @ design
            covariance = np.linalg.inv(precision)
            coef = (covariance @ information[..., None])[..., 0]
            logdet = np.linalg.slogdet(precision)[1]
            log_evidence[:, i] += .5 * ((information * coef).sum(-1) - logdet) - k * np.log(COEF_SD)
            means[:, i] = coef @ design.T
            var[:, i] = np.diagonal(design @ covariance @ design.T, axis1=-2, axis2=-1)
            std = np.sqrt(np.maximum(var[:, i], 1e-300))
            m = means[:, i]
            tail[:, i] = ndtr((-MIN_AMPLITUDE - m) / std) + ndtr((m - MIN_AMPLITUDE) / std)
        p = softmax(log_evidence, axis=1)
        weight = p[..., None]
        mean = (weight * means).sum(1)
        odds = (weight * tail).sum(1)
        return Posterior(p, mean, odds >= UPDATE_PROB, odds,
                         (weight * (means - mean[:, None])**2).sum(1), (weight * var).sum(1),
                         -(p * np.log(np.maximum(p, 1e-300))).sum(1))

    def choose(self, posterior):
        scores = ((posterior.between + .25 * posterior.within) / self.sigma[:, None]**2
                  * (1. - .85 * posterior.pattern[:, :1]))
        return tuple(int(x) for x in np.unravel_index(np.argmax(scores), scores.shape)), scores


@dataclass(frozen=True)
class Readout:
    baseline: np.ndarray
    deployed: np.ndarray
    noise: np.ndarray

    def predict(self, base):
        return base + self.deployed[..., None]


def observe(traces, prediction, sigma, policy, warm=6, extra=24):
    """The learner sees a sequential observation API. Future outcomes stay in the provider."""
    controller = Controller(sigma)
    records, seen, checkpoints = [], [], {}

    def request(lane, mode, score_matrix=None):
        ix = int(controller.count[lane, mode])
        obs = Observation(lane, mode, ix, traces[lane, mode, ix].copy(), float(prediction[lane, mode, ix]))
        controller.absorb(obs)
        seen.append(obs)
        records.append(dict(lane=lane, mode=mode, index=ix, prediction=obs.prediction,
                            acquisition_scores=None if score_matrix is None else score_matrix.tolist()))

    for _ in range(warm):
        for lane in range(len(sigma)):
            request(lane, 0)
    checkpoints[0] = controller.posterior()
    for step in range(extra):
        posterior = controller.posterior()
        if policy == "active":
            (lane, mode), scores = controller.choose(posterior)
            request(lane, mode, scores)
        elif policy == "round_robin":
            request(step % len(sigma), (1 + step // len(sigma)) % 2)
        else:
            raise ValueError(f"unknown acquisition policy {policy}")
        if step + 1 in (6, 12, extra):
            checkpoints[step + 1] = controller.posterior()
    return seen, records, checkpoints
