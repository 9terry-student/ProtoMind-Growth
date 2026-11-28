"""v3.5 hidden worlds. v3.4 families are delegated unchanged to world_csi.World; new families add
several shared structures, overlapping structures, time-varying sharing, and hidden nonlinear
features that are not members of the fixed dictionary. Everything hidden is evaluator-only."""
from common_sri import seed
import numpy as np

from world_csi import World, design, dims, ORDINARY, ACTIONS, KINDS

V34 = ("linear", "nonlinear", "dynamic", "partial", "independent", "alias", "null")
NEW = ("multi", "overlap", "drift", "latent", "combo")
COMBO_SOURCE = ((0, 1), (2, 3), (0, 2), (1, 3))
COMBO_NOVEL = {13: ((0, 3), "novel_pair"), 14: ((1, 2), "novel_pair"), 15: ((0, 1), "seen_pair"),
               16: ((2, 3), "seen_pair"), 17: ((0, 3), "novel_pair")}


def u_features(z, mix):
    a = z[..., 4]
    x = z[..., :4] @ mix
    return np.stack((np.sin(1.9 * x[..., 0]) * (.4 + a), np.tanh(1.35 * x[..., 1] * x[..., 2]),
                     np.cos(2 * x[..., 3]) * (.6 - a)), axis=-1)


class SRIWorld(World):
    def __init__(self, family, root, variant=0):
        super().__init__(family, root, variant)
        h = np.random.default_rng(seed("sri-hidden-law", root, family))
        self.mixB = h.normal(size=(4, 4)) * .52
        self.C = h.normal(size=(4, 5)) / np.sqrt(2.5)   # hidden directions for latent features
        self.cbias = h.uniform(-.5, .5, 4)

    # evaluator-only bookkeeping
    def group(self, k):
        f = self.family
        if f in ("multi", "overlap"):
            return k % 2
        if f == "drift":
            return 1 if (7 <= k <= 12 or k in (14, 15, 17)) else 0
        if f == "partial":
            return -1 if k % 3 == 2 else 0
        if f in ("independent",):
            return -1
        if f == "combo":
            return COMBO_NOVEL[k][1] if k in COMBO_NOVEL else "source"
        return 0

    def latent(self, z):
        x = np.concatenate((z[..., :4], z[..., 4:5]), axis=-1) @ self.C.T + self.cbias
        return np.stack((np.sin(1.7 * x[..., 0]), np.exp(-np.square(x[..., 1])) - .6,
                         x[..., 2] * np.abs(x[..., 3]) * .8, np.tanh(2.2 * x[..., 3] * x[..., 0])), axis=-1)

    def mechanism(self, z, k):
        f = self.family
        if f in V34:
            return super().mechanism(z, k)
        v = self.states[k]
        if f == "multi" or f == "drift":
            mix = self.mix if self.group(k) == 0 else self.mixB
            return .36 * (u_features(z, mix) @ v)
        if f == "overlap":
            ua = u_features(z, self.mix)
            if k % 2 == 0:
                return .36 * (ua @ v)
            ub = u_features(z, self.mixB)
            return .36 * (np.stack((ua[..., 0], ub[..., 1], ub[..., 2]), axis=-1) @ v)
        g = self.latent(z)
        if f == "latent":
            return .30 * (g[..., :3] @ v)
        if f == "combo":
            pair = COMBO_NOVEL[k][0] if k in COMBO_NOVEL else COMBO_SOURCE[k % 4]
            return .42 * (g[..., list(pair)] @ v[:2])
        raise ValueError(f)


def make(family, root, variant=0):
    return SRIWorld(family, root, variant)
