"""Development world generator and evaluator. The learner receives no world object."""
import numpy as np


class World:
    def __init__(self, seed, family):
        self.family = family
        streams = np.random.SeedSequence(seed).spawn(7)
        self.streams = [np.random.default_rng(s) for s in streams]
        parameters = self.streams[-1]
        self.frequency = parameters.uniform(1.7, 2.45)
        self.interaction = parameters.uniform(0.7, 1.5)
        self.phase = parameters.uniform(-0.25, 0.25)
        self.gain = parameters.uniform(0.72, 1.0)

    def observations(self, stream, count):
        return self.streams[stream].uniform(-1, 1, (count, 3))

    def response_surface(self, xs):
        def f(v):
            x, y, z = v.T
            return self.gain * np.sin(self.frequency * x + self.interaction * y * z + self.phase)
        first = f(xs)
        second = 0.08 - 0.86 * first
        if self.family == "C_UNRELATED":
            second = 0.08 - 0.86 * f(xs[:, [2, 0, 1]])
        means = np.column_stack((first, second))
        means[self.trap(xs)] = 0.0
        return means

    def trap(self, xs):
        if self.family == "B_NOISE":
            return np.asarray(xs)[:, 0] > 0.32
        return np.zeros(len(xs), dtype=bool)

    def feedback(self, x, action, noise):
        xs = np.asarray([x])
        scale = 1.15 if self.trap(xs)[0] else 0.035
        return float(self.response_surface(xs)[0, action] + scale * noise)

    def evaluate(self, xs, predictions):
        truth = self.response_surface(xs)
        errors = (truth - predictions) ** 2
        trap = self.trap(xs)
        return {
            "mse": float(errors.mean()),
            "clean_mse": float(errors[~trap].mean()),
            "trap_mse": float(errors[trap].mean()) if trap.any() else None,
            "action_mse": errors.mean(axis=0).tolist(),
            "rank_accuracy": float((predictions.argmax(axis=1) == truth.argmax(axis=1)).mean()),
        }, truth
