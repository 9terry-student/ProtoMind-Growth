"""EVALUATOR_ONLY. Never import this module from core.py.

Synthetic systems are human-designed. These tests are ENVIRONMENT_NOVEL_RULE
candidates at best; they cannot establish human-unknown scientific discovery.
"""
from __future__ import annotations
import numpy as np


class PrivateWorld:
    def __init__(self, seed, regime):
        self.seed = int(seed)
        self.regime = regime
        rng = np.random.default_rng(seed + 3400)
        mat, _ = np.linalg.qr(rng.normal(size=(3,3)))
        self.q = mat if regime == "ROTATED_SHARED" else np.eye(3)
        self.rng = np.random.default_rng(seed + 983)

    def observation(self, n):
        raw = self.rng.uniform(-1., 1., size=(n, 3))
        return raw @ self.q

    def expected(self, x, action):
        x = np.asarray(x) @ self.q.T
        f = 0.85*np.sin(2.1*x[...,0] + 1.3*x[...,1]*x[...,2]) + 0.25*x[...,0]*x[...,2]
        g = 0.65*np.cos(2.4*x[...,2] - 1.2*x[...,0]*x[...,1]) + 0.24*x[...,1]
        if self.regime == "UNRELATED_NEGATIVE":
            return f if action == 0 else g
        return f if action == 0 else -0.9*f + 0.07

    def respond(self, x, action):
        return float(self.expected(x, action) + self.rng.normal(0, 0.035))


def evaluate_predictions(world, xs, both_predictions):
    # EVALUATOR_ONLY: outcomes created after all predictions have been locked.
    ys = np.stack([world.expected(xs, a) for a in range(2)], axis=-1)
    return {"mse": float(np.mean((both_predictions-ys)**2)),
            "per_action_mse": np.mean((both_predictions-ys)**2, axis=0).tolist()}, ys
