"""v3.8 AKT worlds in the v3.7 sensor/action format (action in 0..4, binary sensors s1,s2).
Hidden laws are coefficient vectors in the v3.7 action direct-sum basis; families share a core and
differ by local block changes; an 'alias' family copies common-action behaviour but differs on the rare
action. Passive actions are skewed (action 4 rare), so rare-action knowledge is what learning lacks.
Everything here except emitted rows and outcomes is evaluator-only."""
from itertools import product

from common_akt import seed
import numpy as np

from core_mdi import features

POLICY = np.array([.30, .30, .25, .11, .04])
PANEL = np.array(list(product(range(5), [-1., 1.], [-1., 1.])))
NOISE = .09
D = 15


def block(a):
    return slice(3 * a, 3 * a + 3)


class Laws:
    """Family structure for one root."""

    def __init__(self, root, n_families=4, tag="akt-laws"):
        g = np.random.default_rng(seed(tag, root))
        self.g = g
        self.cores = []
        for _ in range(n_families):
            c = np.zeros(D)
            for a in range(5):
                c[block(a)] = [g.uniform(-.22, .22), g.uniform(-.08, .08), g.uniform(-.08, .08)]
            self.cores.append(c)

    def member(self, f, changes=()):
        w = self.cores[f].copy()
        for a, d in changes:
            if np.ndim(d) == 0:
                w[3 * a] += d          # scalar change: the action's intercept
            else:
                w[block(a)] += d
        return w

    def alias(self, w, rare_shift):
        """Same common-action behaviour as w, different rare-action behaviour."""
        v = w.copy()
        v[block(4)] += rare_shift
        return v

    def check(self, w):
        return float(np.max(np.abs(features(PANEL) @ w))) + NOISE < 1.


class Stream:
    """Passive (or chosen) actions and binary sensors; common random numbers per time step."""

    def __init__(self, key, n):
        g = np.random.default_rng(seed("akt-stream", *key))
        self.u = g.uniform(size=(n, 3))
        self.e = g.uniform(-1, 1, size=(n, 5))

    def rows(self, w, t0, t1, policy=POLICY):
        cum = np.cumsum(policy)
        a = np.minimum(np.searchsorted(cum, self.u[t0:t1, 0] * cum[-1], side="right"), 4)
        s1 = np.where(self.u[t0:t1, 1] < .5, -1., 1.)
        s2 = np.where(self.u[t0:t1, 2] < .5, -1., 1.)
        rows = np.column_stack((a, s1, s2))
        y = features(rows) @ w + NOISE * self.e[np.arange(t0, t1), a]
        return rows, y


def panel_mse(w_hat_pred, w_true):
    """Evaluator panel: every action x sensor cell with equal weight (true mean, no noise)."""
    P = features(PANEL)
    return float(np.mean((w_hat_pred(P) - P @ w_true) ** 2))
