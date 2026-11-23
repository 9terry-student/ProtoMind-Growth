"""Cold-start Bayesian score approximation and neural predictors."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from p18_open_concept_h002.core import IndependentPredictor, SharedRepresentation, predict

FACTORIAL = {"BASE": (False, False), "NOISE_ONLY": (True, False),
             "EPISTEMIC_ONLY": (False, True), "VOI_COMBINED": (True, True)}


@dataclass(frozen=True)
class NeuralRecipe:
    width: tuple
    rate: float


class Learner:
    def __init__(self, seed, recipe=None):
        torch.manual_seed(seed)
        self.recipe = recipe
        if recipe is None:
            self.models = (SharedRepresentation(), IndependentPredictor())
            self.linear_weights = (98, 96)
            rate = 0.025
        else:
            layers = []
            widths = (3, *recipe.width, 2)
            self.linear_weights = (sum(a * b for a, b in zip(widths, widths[1:])),)
            for a, b in zip(widths, widths[1:]):
                if layers:
                    layers.append(nn.Tanh())
                layers.append(nn.Linear(a, b))
            self.models = (nn.Sequential(*layers),)
            rate = recipe.rate
        self.optimizers = [torch.optim.Adam(m.parameters(), lr=rate) for m in self.models]
        self.updates = 0
        self.sample_steps = 0
        self.dense_train_weight_terms = 0
        self.model_contexts = 0
        self.dense_infer_weight_terms = 0

    def update(self, rows, cold=False):
        shaped = np.asarray([r[0] for r in rows])
        x = torch.tensor(shaped, dtype=torch.float32)
        a = torch.tensor([r[1] for r in rows], dtype=torch.long)
        y = torch.tensor([r[2] for r in rows], dtype=torch.float32)
        target_per_model = 90 if cold else 8
        budget = 194 * target_per_model
        steps = target_per_model if self.recipe is None else max(1, round(budget / self.linear_weights[0]))
        for model, optimizer in zip(self.models, self.optimizers):
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                residual = model(x).gather(1, a[:, None])[:, 0] - y
                residual.square().mean().backward()
                optimizer.step()
        self.updates += len(self.models) * steps
        self.sample_steps += len(self.models) * steps * len(rows)
        self.dense_train_weight_terms += sum(self.linear_weights) * steps * len(rows)

    def predict(self, xs):
        self.model_contexts += len(xs) * len(self.models)
        self.dense_infer_weight_terms += len(xs) * sum(self.linear_weights)
        return np.stack([predict(m, xs) for m in self.models])

    def representation(self, xs):
        self.model_contexts += len(xs)
        self.dense_infer_weight_terms += 96 * len(xs)
        return predict(self.models[0].encoder, xs)

    def cost(self):
        return {"updates": self.updates, "sample_steps": self.sample_steps,
                "parameters": sum(p.numel() for m in self.models for p in m.parameters()),
                "parameter_bytes": sum(p.numel() * p.element_size() for m in self.models for p in m.parameters()),
                "dense_train_weight_terms": self.dense_train_weight_terms, "model_contexts": self.model_contexts,
                "dense_infer_weight_terms": self.dense_infer_weight_terms}


class Inquiry:
    def __init__(self, seed, initial):
        self.reference_x = np.asarray([r[0] for r in initial[::4]])
        y = np.asarray([r[2] for r in initial]).reshape(-1, 2, 2)
        self.repeat_variance = (y[:, :, 0] - y[:, :, 1]) ** 2 / 2
        self.direction = np.random.default_rng(seed + 9).normal(size=3)
        self.direction /= np.linalg.norm(self.direction)

    def noise(self, xs):
        distance = ((xs[:, None, :] - self.reference_x[None, :, :]) ** 2).sum(axis=2)
        ix = np.argsort(distance, axis=1, kind="stable")[:, :4]
        weights = 1 / (0.01 + np.take_along_axis(distance, ix, axis=1))
        return (self.repeat_variance[ix] * weights[..., None]).sum(axis=1) / weights.sum(axis=1)[:, None] + 0.0025

    def scores(self, arm, learner, rows, xs, rivals):
        noise_on, ep_on = FACTORIAL.get(arm, (True, True))
        if arm == "PURE_NOISE":
            noise_on, ep_on = True, False
        gap = np.abs(rivals[0] - rivals[1])
        prior = 1 + gap / (0.1 + gap)
        sig = self.noise(xs) if noise_on else np.full(gap.shape, 0.09)
        if not ep_on:
            return (np.ones_like(prior) if arm == "PURE_NOISE" else prior) / sig, {
                "variance": sig, "disagreement": gap}
        seen_x = np.asarray([r[0] for r in rows])
        acts = np.asarray([r[1] for r in rows])
        joined = np.vstack([xs, self.reference_x, seen_x])
        if arm == "REP_RANDOM":
            latent = joined @ self.direction
        else:
            latent = learner.representation(joined)[:, 0]
            if arm == "REP_SIGN":
                latent = -latent
        feats = np.column_stack((np.ones(len(joined)), joined, latent, latent ** 2))
        phi, anchor, seen_f = np.split(feats, [len(xs), len(xs) + len(self.reference_x)])
        seen_noise = self.noise(seen_x) if noise_on else np.full((len(seen_x), 2), 0.09)
        expected = []
        for action in range(2):
            use = acts == action
            weighted = seen_f[use] / np.sqrt(seen_noise[use, action, None])
            precision = 4 * np.eye(phi.shape[1]) + weighted.T @ weighted
            cov = np.linalg.solve(precision, phi.T)
            variance = np.sum(phi * cov.T, axis=1)
            projected = ((anchor @ cov) ** 2).mean(axis=0)
            expected.append(projected / (sig[:, action] + variance))
        reduction = np.asarray(expected).T
        return prior * reduction, {"predicted_variance_reduction": reduction, "variance": sig, "disagreement": gap}


def choose(arm, xs, learner, rows, inquiry, rng):
    rivals = learner.predict(xs)
    if arm in {"RANDOM", "NEURAL_RANDOM"}:
        return [int(rng.integers(len(xs))), int(rng.integers(2))], None, {}, rivals
    if arm in {"ACTION_ONLY", "RIVAL_ACTIVE"}:
        counts = np.bincount([r[1] for r in rows], minlength=2)
        scores = np.abs(rivals[0] - rivals[1]) + 0.07 / np.sqrt(counts + 1)
        if arm == "ACTION_ONLY":
            i = int(rng.integers(len(xs)))
            return [i, int(scores[i].argmax())], scores, {}, rivals
    else:
        scores, components = inquiry.scores(arm, learner, rows, xs, rivals)
        if arm == "QUESTION_REPLACE":
            return [int(rng.integers(len(xs))), int(rng.integers(2))], scores, components, rivals
        if arm == "SCORE_SHUFFLE":
            scores = rng.permutation(scores.ravel()).reshape(scores.shape)
        return list(map(int, np.unravel_index(scores.argmax(), scores.shape))), scores, components, rivals
    return list(map(int, np.unravel_index(scores.argmax(), scores.shape))), scores, {}, rivals


def goal_plan(model_predictions):
    p = np.asarray(model_predictions)
    second = np.argmax(p[:, 1:, :], axis=2)
    first = np.argmax(p[:, 0, :] + p[:, 1:, :].max(axis=2), axis=1)
    return np.column_stack([first, second[np.arange(len(first)), first]]).tolist()
