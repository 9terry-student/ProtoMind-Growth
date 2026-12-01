"""Study C open-phi worlds (EVALUATOR_ONLY; code/lcn1 never imports this file).
A FAMILY is a resonance mechanism chi_f = (rho_f, omega_f, z_f): H(L) = (1 - z L) / (1 - 2 rho cos(omega) L + rho^2 L^2)
(normalised to unit DC gain). Every era brings 3 NEW families (parents learn them from 4 episodes) and 3 NEW probe
families (never stored; learned from n = 1, 2, 4 episodes for evaluation). Hidden generative structure (phi):
  fixed      one law for all families:  rho = exp(-c omega) (constant damping per radian), z = kappa rho cos(omega) + N(0, .02)
  recurring  groups of families, a NEW group (its own c_g, kappa_g) appears at eras 0, 2, 4, 6; families of era e come
             from all groups born so far, the newest group with probability 1/2
  none       rho, z independent of omega (matched marginals: rho ~ the fixed-law marginal, z ~ U(-.6, .8))
omega ~ U(0.3, 1.2) everywhere; c ~ U(0.08, 0.16) (rho in ~(0.83, 0.98)); kappa ~ U(0.3, 0.9). Task difficulty is
held fixed by construction (same input process, noise, length; same marginals of chi across eras and regimes).
Task: y(t+1) = 0.3 y(t) + k M_f(x)(t) + 1.0 e, T = 32 (noise and length set so that one episode does not saturate a fresh learner),  x AR(0.8) input, k ~ +-U(0.8, 1.3).
Provenance: EXTERNAL_RESEARCH_AGENT test bed."""
import numpy as np
from scipy.signal import lfilter

T_C = 32


class CWorld:
    def __init__(self, root, regime):
        r = np.random.default_rng([root, 601, 0]); self.root, self.regime = root, regime; self.r = r
        self.groups = []
        n_groups = 1 if regime == "fixed" else 4
        for g in range(n_groups):
            self.groups.append(dict(c=float(r.uniform(0.08, 0.16)), kappa=float(r.uniform(0.3, 0.9)), born=0 if regime == "fixed" else 2 * g))
        self._marg = [float(np.exp(-r.uniform(0.08, 0.16) * r.uniform(0.3, 1.2))) for _ in range(2000)]

    def family(self, era, kind, i):
        r = np.random.default_rng([self.root, 602, era, {"parent": 0, "probe": 1}[kind], i])
        om = float(r.uniform(0.3, 1.2))
        if self.regime == "none":
            rho = float(r.choice(self._marg)); z = float(r.uniform(-0.6, 0.8)); g = -1
        else:
            alive = [k for k, gg in enumerate(self.groups) if gg["born"] <= era]
            g = alive[-1] if (self.regime == "recurring" and r.random() < 0.5) else int(r.choice(alive))
            gg = self.groups[g]; rho = float(np.exp(-gg["c"] * om)); z = float(gg["kappa"] * rho * np.cos(om) + r.normal(0, 0.02))
        return dict(rho=rho, omega=om, z=z, group=g, k=float(r.uniform(0.8, 1.3) * r.choice([-1, 1])))

    def data(self, fam, E, stream, tag):
        r = np.random.default_rng([self.root, 603, stream, tag]); T = T_C
        x = np.zeros((E, T + 1)); x[:, 0] = r.normal(0, 1, E)
        for t in range(T):
            x[:, t + 1] = 0.8 * x[:, t] + r.normal(0, 0.6, E)
        M = mech(x, fam["rho"], fam["omega"], fam["z"]); y = np.zeros((E, T + 1)); y[:, 0] = r.normal(0, 0.3, E)
        for t in range(T):
            y[:, t + 1] = 0.3 * y[:, t] + fam["k"] * M[:, t] + 1.0 * r.normal(0, 1, E)
        return x, y

    def law_prior(self, fam_group):
        """EVALUATOR oracle: the true law of the family's group (for the oracle-phi upper bound)."""
        return None if fam_group < 0 else self.groups[fam_group]


def mech(x, rho, om, z):
    a1, a2 = 2 * rho * np.cos(om), -rho ** 2; g = (1 - a1 - a2) / max(1 - z, 1e-3)
    return lfilter(g * np.array([1.0, -z]), [1.0, -a1, -a2], x, axis=-1)
