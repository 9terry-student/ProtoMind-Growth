"""Policies use online pre-update errors. No audit category enters these statistics."""
from collections import deque
import numpy as np
from .environment import ACTIONS, OBS


class Policy:
    def __init__(self, name, seed):
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.local = {}
        self.global_errors = [deque(maxlen=48) for _ in range(ACTIONS)]

    @staticmethod
    def bin(history):
        # Fixed quantization of numeric sensors, with no simulator labels.
        return tuple(np.signbit(history[:3]).tolist())

    def observe(self, history, action, error):
        self.local.setdefault((self.bin(history), action), deque(maxlen=48)).append(error)
        self.global_errors[action].append(error)

    def _estimate(self, bucket, action):
        local = self.local.get((bucket, action), ())
        errors = np.asarray(local if len(local) >= 12 else self.global_errors[action])
        if self.name == "error":
            score = float(np.mean(errors[-12:])) if len(errors) else 0.
        else:
            score = 0.
            if len(errors) >= 12:
                old, recent = np.array_split(errors, 2)
                uncertainty = np.sqrt(old.var()/len(old) + recent.var()/len(recent))
                score = max(0., float(old.mean()-recent.mean()-uncertainty))
        return score, len(local), len(errors)

    def scores(self, history, means):
        if self.name == "random":
            return np.zeros(ACTIONS), []
        # Common tie breaker/exploration terms. Effect estimate lets cells affect action choice.
        effects = ((means-history[:OBS])**2).mean(axis=1)
        estimates = [self._estimate(self.bin(history), a) for a in range(ACTIONS)]
        scores = np.array([s + 0.065/np.sqrt(n+1) for s, n, _ in estimates]) + 0.32*effects
        return scores, estimates

    def select(self, history, means):
        scores, estimates = self.scores(history, means)
        explore = self.name == "random" or self.rng.random() < 0.24
        action = int(self.rng.integers(ACTIONS)) if explore else int(scores.argmax())
        return action, scores.tolist(), estimates, explore

