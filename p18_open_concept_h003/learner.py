"""Cold-start learners and inquiry scores. Only numeric observations reach this module."""
import numpy as np
import torch
from torch import nn

from p18_open_concept_h002.core import begin, fit, parameters, predict


def fit_models(seed, rows, steps, neural=False):
    if neural:
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 24),
                              nn.Tanh(), nn.Linear(24, 2))
        return (fit(model, rows, seed + 7, steps),)
    return begin(seed, rows, steps=steps)


def latent(model, xs):
    with torch.no_grad():
        return predict(model.encoder, xs)


class Inquiry:
    """Approximate posterior value using learned features and repeated observations."""

    def __init__(self, models, initial, anchors, replace_representation=False, seed=0):
        self.models = models
        self.initial = np.asarray([row["x"] for row in initial[::4]])
        ys = np.asarray([row["y"] for row in initial]).reshape(-1, 2, 2)
        # Two repeats per action and context. E[(Y1-Y2)^2/2] estimates noise variance.
        self.variance = (ys[:, :, 0] - ys[:, :, 1]) ** 2 / 2
        self.anchors = anchors
        self.replace_representation = replace_representation
        self.projection = np.random.default_rng(seed).normal(size=3)
        self.projection /= np.linalg.norm(self.projection)
        self.feature_calls = 0

    def features(self, xs):
        self.feature_calls += len(xs)
        z = (xs @ self.projection)[:, None] if self.replace_representation else latent(self.models[0], xs)
        return np.column_stack((np.ones(len(xs)), xs, z, z ** 2))

    def noise(self, xs):
        dist = np.sum((xs[:, None, :] - self.initial[None, :, :]) ** 2, axis=2)
        nearest = np.argsort(dist, axis=1, kind="stable")[:, :4]
        weights = 1 / (0.01 + np.take_along_axis(dist, nearest, axis=1))
        return (self.variance[nearest] * weights[:, :, None]).sum(axis=1) / weights.sum(axis=1)[:, None] + 0.0025

    def scores(self, xs, rows, predictions):
        phi = self.features(xs)
        anchor_features = self.features(self.anchors)
        seen = np.asarray([row["x"] for row in rows])
        actions = np.asarray([row["action"] for row in rows])
        seen_features = self.features(seen)
        seen_noise = self.noise(seen)
        candidate_noise = self.noise(xs)
        reductions = []
        variances = []
        for action in range(2):
            use = actions == action
            weighted = seen_features[use] / np.sqrt(seen_noise[use, action, None])
            precision = 4 * np.eye(phi.shape[1]) + weighted.T @ weighted
            cov_phi = np.linalg.solve(precision, phi.T)
            epistemic = np.sum(phi * cov_phi.T, axis=1)
            relevance = ((anchor_features @ cov_phi) ** 2).mean(axis=0)
            reductions.append(relevance / (candidate_noise[:, action] + epistemic))
            variances.append(epistemic)
        reduction = np.asarray(reductions).T
        disagreement = np.abs(predictions[0] - predictions[1])
        # The common costs (one intervention and one new outcome) are charged
        # by the runner. The smooth bounded factor avoids a pure max-gap rule.
        utility = reduction * (1 + disagreement / (0.1 + disagreement))
        return {"utility": utility, "reduction": reduction, "noise": candidate_noise,
                "epistemic": np.asarray(variances).T, "disagreement": disagreement}
