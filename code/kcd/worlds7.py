"""R007 evaluator-side worlds (Core modules never import this file). EVALUATOR_ONLY internals.

ChainWorld  observations (x, y, z, u); hidden accumulators h1, h2 (start at 0). Downstream terms use the CURRENT x
            (time t), so every generating structure is a function of the observation history up to t.
              h1+ = 0.9 h1 + 0.1 x^2                             (memory of x^2: depth 2)
              x' = lam_a x + off_a + xi,  xi ~ N(0, 0.3^2)       (actions move x; lam in ~{0.5, 0.8, 0.95})
              z' = 0.5 z + k1 (h1+ - 1)                          -> needs mem(prod(x,x))
              y' = 0.5 y + k2 h1+ x                              -> needs prod(mem(prod(x,x)), x)          (depth 3)
              h2+ = 0.8 h2 + 0.2 h1+ x
              u' = 0.5 u + k3 h2+                                -> needs mem(prod(mem(prod(x,x)), x))     (depth 4)
            P1 history (registry_r007/R007_DESIGN_LOG.json): v1 (x' fed the memories, slow x) and v2 (h1 used x')
            made the depth-3/4 structures non-identifiable (EVALUATOR-side R^2 gain of h1*x over x^3 <= 0.004).
            The structures form a lineage: z's coordinate is a part of y's, which is a part of u's.
            `perm` relabels observation indices (variable roles change across lives, R7-E5).
Lin4World   4-d linear action-dependent dynamics (probe life with no nonlinear structure).
TRUE_STRUCTURES: EVALUATOR_ONLY signatures used only to score whether the Core formed the generating structure.
Provenance: EXTERNAL_RESEARCH_AGENT (HUMAN_SPECIFIED test beds)."""
import numpy as np
from loom0.envs import World, rand_rot


class ChainWorld(World):
    name = "chain"; d_o = 4; m = 3; sig_p = 0.02; sig_o = 0.02; sig_x = 0.3

    def __init__(self, rng, perm=None):
        self.lam = np.array([0.5, 0.8, 0.95]) + rng.uniform(-0.03, 0.03, 3)
        self.off = np.array([-0.6, 0.0, 0.6]) * rng.uniform(0.8, 1.2)
        self.k = rng.uniform(0.5, 0.9, 3) * rng.choice([-1, 1], 3)
        self.perm = np.arange(4) if perm is None else np.asarray(perm)

    def init_state(self, rng):
        x = rng.normal(0, 1.0)
        return np.array([x, rng.normal(0, 0.3), rng.normal(0, 0.3), rng.normal(0, 0.3), 0.0, 0.0])

    def f(self, s, a, rng, noise=True):
        x, y, z, u, h1, h2 = s
        h1n = 0.9 * h1 + 0.1 * x * x
        h2n = 0.8 * h2 + 0.2 * h1n * x
        x2 = self.lam[a] * x + self.off[a] + (rng.normal(0, self.sig_x) + rng.normal(0, self.sig_p) if noise else 0.0)
        z2 = 0.5 * z + self.k[0] * (h1n - 1.0)
        y2 = 0.5 * y + self.k[1] * h1n * x
        u2 = 0.5 * u + self.k[2] * h2n
        if noise:
            y2 += rng.normal(0, self.sig_p); z2 += rng.normal(0, self.sig_p); u2 += rng.normal(0, self.sig_p)
        return np.array([x2, y2, z2, u2, h1n, h2n])

    def h(self, s):
        o = np.array(s[:4], float)
        out = np.empty(4); out[self.perm] = o          # observation slot perm[i] carries latent variable i
        return out


class Lin4World(World):
    name = "lin4"; d_o = 4; m = 3; sig_p = 0.02; sig_o = 0.02

    def __init__(self, rng):
        self.R = [0.9 * rand_rot(rng, 4) for _ in range(3)]; self.b = rng.uniform(-0.2, 0.2, (3, 4))

    def init_state(self, rng):
        return rng.normal(0, 1, 4)

    def f(self, s, a, rng, noise=True):
        return self.R[a] @ s + self.b[a] + (rng.normal(0, self.sig_p, 4) if noise else 0.0)


def true_structures(perm=(0, 1, 2, 3)):
    """EVALUATOR_ONLY: signatures (kcd.trees.sig) of the generating structures under observation permutation."""
    from kcd import trees as T
    px = int(np.asarray(perm)[0])
    x = ("x", px)
    g1 = ("mem", 0.91, ("prod", x, x))              # pole 0.9 -> nearest POLES_T 0.91; structure_match ignores poles
    return dict(gen1=g1, gen2=("prod", g1, x), gen3=("mem", 0.78, ("prod", g1, x)))


def structure_match(expr, target):
    """Same operation skeleton and leaves as the target; memory poles may differ (any pole in POLES_T)."""
    def strip(e):
        if e[0] == "x":
            return e
        if e[0] == "mem":
            return ("mem", strip(e[2]))
        if e[0] == "prod":
            return ("prod",) + tuple(sorted((strip(e[1]), strip(e[2])), key=str))
        return ("gate", strip(e[1]), e[2])
    return strip(expr) == strip(target)


WORLDS7 = dict(chain=ChainWorld, lin4=Lin4World)
