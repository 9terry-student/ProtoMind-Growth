"""Evaluator-side worlds. Neither a World nor its hidden metadata is passed to a Core."""
from common_aci import np, seed
from active_sri import ACTIONS, ActiveWorld
from world_csi import design

REAL = ("activeClean", "activeNoisy", "activeBothWrong", "activeNoInfo")
NEGATIVE = ("stationary", "covariate", "noise", "alias", "iid")


class SwitchingWorld:
    def __init__(self, family, root):
        self.family = family
        rng = np.random.default_rng(seed("aci-world-v1", family, root))
        n = 1000
        self.ranges = np.array([0, 192, 312, 496, 632, 808, n])
        if family == "rapid":
            self.ranges = np.array([0, 168, 216, 264, 332, 428, 504, 560, 668, 720, 808, 892, n])
        self.ids = np.resize([0, 1, 0, 2, 1, 0], len(self.ranges) - 1)
        if family in ("stationary", "covariate", "noise", "iid"):
            self.ids[:] = 0
        self.phase = np.searchsorted(self.ranges[1:], np.arange(n), side="right")
        self.labels = self.ids[self.phase]
        self.changes = self.ranges[1:-1] if family not in (*NEGATIVE, "drift") else np.array([], dtype=int)
        self.coeff = rng.normal(0, .21, (3, 7))
        self.coeff[:, 0] = [-.25, .2, .05]
        if family == "partial":
            self.coeff[1, :5] = self.coeff[0, :5]
        elif family == "actionAlias":
            self.coeff[1:, :5] = self.coeff[0, :5]
            self.coeff[:, 5:] = [[-.65,.4],[.65,-.4],[-.65,-.4]]
        elif family == "alias":
            self.coeff[1:] = self.coeff[0]
        elif family == "iid":
            self.coeff[:] = 0
        self.noise = rng.normal(size=(n, len(ACTIONS)))
        self.uniform = rng.random((n, 2))
        self.s = rng.normal(0, .45, (n, 4))
        for t in range(1, n):
            shift = .45 * (-1)**self.phase[t] if family == "covariate" else 0
            self.s[t] = np.clip(.60 * self.s[t-1] + self.s[t] + shift, -1, 1)
        self.panel_base = rng.uniform(-1., 1., (40, 11))
        self.panel_base[:, 4] = np.resize(ACTIONS, 40)
        self.panel_base[:, 9] = np.resize(ACTIONS[::-1], 40)

    def raw(self, t, a, previous_a, previous_y):
        s = self.s[t]
        if self.family == "actionAlias":
            s = s.copy()
            s[0] = np.clip(s[0] + .55 * previous_a, -1, 1)
        return np.r_[s, a, self.s[max(0, t-1)], previous_a, previous_y]

    def mean(self, t, x):
        a = x[..., 4]
        extreme = np.sign(a) * np.maximum(np.abs(a) - .5, 0) * 2
        z = np.stack([np.ones_like(a), x[..., 0], x[..., 1], x[..., 5],
                      x[..., 2] * x[..., 3], extreme, extreme * x[..., 0]], axis=-1)
        w = self.coeff[self.labels[t]]
        if self.family == "drift":
            p = self.phase[t]
            frac = (t - self.ranges[p]) / (self.ranges[p + 1] - self.ranges[p])
            other = self.ids[p+1] if p+1 < len(self.ids) else self.ids[p]
            w = (1-frac) * w + frac * self.coeff[other]
        elif self.family == "partial" and self.phase[t] >= 2:
            w = w.copy()
            w[6] += .1
        return np.clip(z @ w, -1, 1)

    def outcome(self, t, a, raw):
        scale = .09
        if self.family == "noise" and self.phase[t] % 2:
            scale = .36
        elif self.family == "actionAlias" and abs(a) > .75:
            scale = .18
        elif self.family == "iid":
            scale = .35
        return float(np.clip(self.mean(t, raw) + scale*self.noise[t, np.argmin(abs(ACTIONS-a))], -1, 1))

    def panel(self, t):
        return self.panel_base, self.mean(t, self.panel_base)


class SRIWorld:
    def __init__(self, family, root):
        self.family = family
        self.source = ActiveWorld(family, root)
        self.ranges = self.source.edges
        self.changes = self.ranges[1:-1]
        self.labels = np.repeat([k for _, k in self.source.schedule], np.diff(self.ranges))
        self.uniform = self.source.uniform
        self.raw = self.source.raw
        self.outcome = self.source.outcome
        panel, _ = self.source.panel("aci-common-intervention", 0, 40)
        self.panels = {int(k): (panel, np.clip(self.source.mean(panel, int(k)), -1, 1))
                       for k in np.unique(self.labels)}

    def panel(self, t):
        return self.panels[self.labels[t]]


def world(family, root):
    return SRIWorld(family, root) if family in REAL else SwitchingWorld(family, root)


def dictionary(raw):
    return design(np.atleast_2d(raw), "nonlinear")
