"""Fixed self-probe progress with an uncertainty and residual-dispersion control."""
from time import perf_counter

import numpy as np

from track_b_origin.environment import ACTIONS
from track_b_origin.exploration import Policy


class ProbePolicy(Policy):
    def __init__(self, name, seed):
        super().__init__(name, seed)
        self.previous = None
        self.progress = np.zeros(ACTIONS)
        self.snapshots = []
        self.probe_seconds = 0.

    def measure(self, ids, actions, mean, y, step):
        start = perf_counter()
        residual = mean-y
        errors = (residual**2).mean(axis=1)
        previous = errors if self.previous is None else self.previous
        delta = previous-errors
        stats = []
        for action in range(ACTIONS):
            where = actions == action
            sample = delta[where]
            gain = float(sample.mean())
            sem = float(sample.std(ddof=1)/np.sqrt(len(sample)))
            dispersion = float(residual[where].var(axis=0, ddof=1).mean())
            # Residual dispersion approximates persistent stochasticity; misspecification also contributes.
            robust = max(0., gain-sem)/(1+dispersion/.035)
            self.progress[action] = robust if self.name == "robust_progress" else max(0., gain)
            stats.append(dict(gain=gain, sem=sem, dispersion=dispersion, robust=robust,
                              mse=float(errors[where].mean()), n=len(sample)))
        self.previous = errors
        self.snapshots.append(dict(step=step, ids=list(ids), mean=mean.copy(), action_stats=stats))
        self.probe_seconds += perf_counter()-start

    def _estimate(self, bucket, action):
        if self.name not in ("probe_progress", "robust_progress"):
            return super()._estimate(bucket, action)
        n = len(self.local.get((bucket, action), ()))
        return float(self.progress[action]), n, 0
