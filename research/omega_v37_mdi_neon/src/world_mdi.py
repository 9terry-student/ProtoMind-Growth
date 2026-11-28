"""Evaluator-only interventions. Learners consume observed action and sensor packets."""
from itertools import product

from common_mdi import DEV, np, seed
from world_aci import ACTIONS

CELLS = tuple("".join(map(str, x)) for x in product(range(2), repeat=3))
PANEL = np.array(list(product(range(5), [-1., 1.], [-1., 1.])))


def bounded_mean(mu, halfwidth):
    """E[clip(mu + U,-1,1)] for U uniform on [-halfwidth,halfwidth]."""
    lo = mu - halfwidth
    hi = mu + halfwidth
    lower = (np.maximum(-1 - lo, 0)**2 - np.maximum(-1 - hi, 0)**2) / (4 * halfwidth)
    upper = (np.maximum(hi - 1, 0)**2 - np.maximum(lo - 1, 0)**2) / (4 * halfwidth)
    return mu + lower - upper


class World:
    def __init__(self, family, root):
        self.family = family
        self.m, self.v, self.x = tuple(map(int, family)) if family in CELLS else (0, 0, 0)
        self.n = DEV["n"]
        self.change = DEV["change"]
        self.rng = np.random.default_rng(seed("mdi-world-v1", root))
        self.base = self.rng.uniform(-.064, .064, (3, 5, 3))
        self.base[0, :, 0] += .10
        self.base[1, :, 0] -= .19
        self.base[2, :, 0] += .18 * np.array([1, -1, -1, 1, -1])
        self.selected = int(self.rng.integers(4))
        self.direction = float(self.rng.choice([-1, 1]))
        self.draw = self.rng.uniform(size=(self.n, 3))
        self.errors = self.rng.uniform(-1, 1, size=(self.n, 5))
        self.panel_errors = self.rng.uniform(-1, 1, size=(self.n, len(PANEL)))
        self.placebo_seed = seed("mdi-structural-controls", root)

    def law(self, t, panel):
        action = panel[:, 0].astype(int)
        s1, s2 = panel[:, 1:].T
        active = t >= self.change
        index = 1 if t < 96 else 2 if t < 192 else 0
        if active and self.family in ("return", "partialReturn"):
            index = 1
        coef = self.base[index, action]
        mu = coef[:, 0] + coef[:, 1]*s1 + coef[:, 2]*s2
        magnitude = .32 if self.family == "partialReturn" else .43
        local = self.direction * magnitude * (action == self.selected)
        if self.family == "misspecified":
            mu += .16 * s1 * s2 * (1 if not active else -1)
        if self.family == "clipped" and t >= 192:
            mu += .75
        if active:
            if self.m or self.family in ("partial", "partialReturn"):
                mu += local
            if self.family == "gradual":
                mu += local * min((t - self.change + 1)/96, 1.)
            if self.family == "dense":
                mu += self.direction * .27 * (1 - .60*(action % 2)) * s2
            if self.family == "noSupport":
                mu += self.direction * .45 * (s1 < 0)
            if self.family == "actionAlias":
                mu += self.direction * .45 * (action == 4)
            if self.family == "relapse" and t < self.change + 128:
                mu += local
        return mu

    def scale(self, t):
        if t >= self.change and (self.v or self.family in ("return", "partialReturn", "clipped")):
            return .29
        return .09

    def expected(self, t, panel):
        mu = self.law(t, panel)
        return bounded_mean(mu, self.scale(t)) if self.family == "clipped" else mu

    def row(self, t, action=None):
        draw = self.draw[t]
        after = t >= self.change
        if action is None:
            count = 4 if self.family == "actionAlias" and after else 5
            action = min(int(draw[0]*count), count-1)
        p1 = .83 if after and self.x else .50
        if after and self.family == "noSupport":
            p1 = 1.
        s1 = 1. if draw[1] < p1 else -1.
        s2 = 1. if draw[2] < .50 else -1.
        panel = np.array([[action, s1, s2]])
        y = float(self.law(t, panel)[0] + self.scale(t)*self.errors[t, action])
        if self.family == "clipped":
            y = float(np.clip(y, -1, 1))
        return panel[0], y

    def transcript(self):
        return zip(*(self.row(t) for t in range(self.n)))

    def check(self):
        times = (0, 96, 192, self.change-1, self.change, self.change+127, self.n-1)
        maximum = max(np.max(abs(self.law(t, PANEL))) + self.scale(t) for t in times)
        if self.family != "clipped":
            assert maximum < 1., (self.family, maximum)
        before, after = self.expected(self.change-1, PANEL), self.expected(self.change, PANEL)
        if self.family in CELLS:
            assert bool(np.any(before != after)) == bool(self.m)
            assert (self.scale(self.change) != self.scale(self.change-1)) == bool(self.v)
        return {"max_absolute_bound": float(maximum), "changed_cells": int(sum(abs(before-after) > 1e-12)),
                "variance_before": self.scale(self.change-1)**2/3,
                "variance_after_unclipped": self.scale(self.change)**2/3}


def as_aci(rows, y):
    """Encode the new sensor/action transcript in the unchanged ACI raw interface."""
    raw = np.zeros((len(y), 11))
    raw[:, :2] = rows[:, 1:]
    raw[:, 4] = ACTIONS[rows[:, 0].astype(int)]
    raw[1:, 5:7] = raw[:-1, :2]
    raw[1:, 9] = raw[:-1, 4]
    raw[1:, 10] = y[:-1]
    return raw
