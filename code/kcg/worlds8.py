"""R008 evaluator-side worlds (Core modules never import this file). EVALUATOR_ONLY internals.

CompWorld8 (R8-E2/E3/E8) - 8 observation channels, 4 actions, a compositional hierarchy whose leaves, poles and gains
are drawn per root (the Core is never told the structure):
  drivers  x_i' = lam_i[a] x_i + off_i[a] + N(0, 0.15^2)       i = 0..3 (actions move the operating points)
  h1+ = p1 h1 + (1 - p1) x_a x_b          gen1 = mem(prod(x_a, x_b))                       depth 2
  h2+ = p2 h2 + (1 - p2) h1+ x_c          gen3 = mem(prod(gen1, x_c))  (UNOBSERVED)         depth 4
  h3+ = p3 h3 + (1 - p3) x_c x_d          side = mem(prod(x_c, x_d))   (side branch)        depth 2
  y0' = 0.3 y0 + k0 (h1+ - c0)            target of gen1
  y1' = 0.3 y1 + k1 h1+ x_c               target of gen2 = prod(gen1, x_c)                  depth 3
  y2' = 0.3 y2 + k2 h3+                   target of side (predictive, but nothing deeper is built on it)
  y3' = 0.3 y3 + k3 h2+ x_d               target of gen4 = prod(gen3, x_d)                  depth 5
  Observation slots: 0-3 drivers, 4-7 outputs y0..y3.
  P1 (D8-01): a first draft observed h2 directly through y2, so y3 = h2 x_d had a depth-1 shortcut prod(y2, x_d);
  h2 is now unobserved and gen3 is an intermediate with no target of its own.
  hidden=True (comp8h): y0 is replaced by an independent AR(1) channel, so gen1 is also an intermediate.
  `side` and gen1 have similar predictive value; only gen1 is generative (the side branch has no descendants):
  the world separates C_pred from C_gen by construction (EVALUATOR_ONLY knowledge).
  The candidate space with 8 channels and depth <= 5 is far larger than any screening budget.
TRUE_STRUCTURES: EVALUATOR_ONLY.
Provenance: EXTERNAL_RESEARCH_AGENT (HUMAN_SPECIFIED test bed)."""
import numpy as np
from loom0.envs import World


class CompWorld8(World):
    name = "comp8"; d_o = 8; m = 4; sig_p = 0.02; sig_o = 0.02; sig_x = 0.15

    def __init__(self, rng, hidden=False, perm=None):
        self.hidden = hidden
        if hidden:
            self.name = "comp8h"
        self.lam = rng.uniform(0.45, 0.95, (4, 4))                   # [driver, action]
        self.off = rng.uniform(-0.7, 0.7, (4, 4))
        lv = rng.permutation(4)
        self.a_, self.b_, self.c_, self.d_ = int(lv[0]), int(lv[1]), int(lv[2]), int(lv[3])
        self.p1, self.p2, self.p3 = rng.uniform(0.86, 0.94), rng.uniform(0.76, 0.84), rng.uniform(0.86, 0.94)
        self.k = rng.uniform(0.9, 1.4, 4) * rng.choice([-1, 1], 4)
        self.c0 = 0.5
        self.perm = np.arange(8) if perm is None else np.asarray(perm)

    def init_state(self, rng):
        return np.r_[rng.normal(0, 1.0, 4), rng.normal(0, 0.3, 4), 0.0, 0.0, 0.0]

    def f(self, s, a, rng, noise=True):
        x = s[:4]; y = s[4:8]; h1, h2, h3 = s[8], s[9], s[10]
        h1n = self.p1 * h1 + (1 - self.p1) * x[self.a_] * x[self.b_]
        h2n = self.p2 * h2 + (1 - self.p2) * h1n * x[self.c_]
        h3n = self.p3 * h3 + (1 - self.p3) * x[self.c_] * x[self.d_]
        xn = self.lam[:, a] * x + self.off[:, a] + (rng.normal(0, self.sig_x, 4) + rng.normal(0, self.sig_p, 4) if noise else 0.0)
        yn = np.empty(4)
        yn[0] = 0.3 * y[0] + self.k[0] * (h1n - self.c0) if not self.hidden else 0.7 * y[0]
        yn[1] = 0.3 * y[1] + self.k[1] * h1n * x[self.c_]
        yn[2] = 0.3 * y[2] + self.k[2] * (h3n - self.c0) * 3.0
        yn[3] = 0.3 * y[3] + self.k[3] * h2n * x[self.d_] * 4.0
        if noise:
            yn += rng.normal(0, self.sig_p, 4)
            if self.hidden:
                yn[0] += rng.normal(0, 0.3)
        return np.r_[xn, yn, h1n, h2n, h3n]

    def h(self, s):
        o = np.array(s[:8], float); out = np.empty(8); out[self.perm] = o
        return out

    def true_structures(self):
        """EVALUATOR_ONLY generating structures (signature skeletons; poles ignored by structure_match)."""
        P = self.perm
        xa, xb, xc, xd = (("x", int(P[i])) for i in (self.a_, self.b_, self.c_, self.d_))
        g1 = ("mem", 0.91, ("prod", xa, xb)); g2 = ("prod", g1, xc); g3 = ("mem", 0.78, ("prod", g1, xc)); g4 = ("prod", g3, xd)
        return dict(gen1=g1, gen2=g2, gen3=g3, gen4=g4, side=("mem", 0.91, ("prod", xc, xd)))


WORLDS8 = dict(comp8=lambda rng: CompWorld8(rng), comp8h=lambda rng: CompWorld8(rng, hidden=True))


from kcd.worlds7 import ChainWorld as _CW


class ChainLife(_CW):
    """R8-E6 lifeline world: ChainWorld v3 with (i) observation permutation, (ii) action renaming (aperm[a] = the
    dynamics index used when the Core sends a), (iii) memory pole of h1 (timescale change: pole 0.7 instead of 0.9),
    (iv) partial sharing: y is driven by h1 * z instead of h1 * x (gen1 shared, gen2 changes one leaf)."""

    def __init__(self, rng, perm=None, aperm=None, pole=0.9, ylead="x"):
        super().__init__(rng, perm=perm)
        self.aperm = np.arange(3) if aperm is None else np.asarray(aperm); self.pole = pole; self.ylead = ylead

    def f(self, s, a, rng, noise=True):
        a = int(self.aperm[int(a)])
        x, y, z, u, h1, h2 = s
        h1n = self.pole * h1 + (1 - self.pole) * x * x
        h2n = 0.8 * h2 + 0.2 * h1n * x
        x2 = self.lam[a] * x + self.off[a] + (rng.normal(0, self.sig_x) + rng.normal(0, self.sig_p) if noise else 0.0)
        z2 = 0.5 * z + self.k[0] * (h1n - 1.0)
        y2 = 0.5 * y + self.k[1] * h1n * (x if self.ylead == "x" else z)
        u2 = 0.5 * u + self.k[2] * h2n
        if noise:
            y2 += rng.normal(0, self.sig_p); z2 += rng.normal(0, self.sig_p); u2 += rng.normal(0, self.sig_p)
        return np.array([x2, y2, z2, u2, h1n, h2n])

    def true_structures(self):
        px = int(self.perm[0]); pz = int(self.perm[2]); x = ("x", px)
        g1 = ("mem", 0.91, ("prod", x, x))
        return dict(gen1=g1, gen2=("prod", g1, x if self.ylead == "x" else ("x", pz)), gen3=("mem", 0.78, ("prod", g1, x)))
