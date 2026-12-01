"""Study B evaluator world: two functional mechanisms a, b whose principles (AR poles) relate by a hidden relation
(EVALUATOR_ONLY; code/lcn1 never imports this file). Base values coincide (mu_b = mu_a: the hard 'same value' case).
  same     one mechanism; own-control interventions and drifts move both
  coinc    two mechanisms, independent context responses (al_a != al_b) and idiosyncratic deviations
  common   two mechanisms driven identically by the context variable (al_b = al_a), no idiosyncratic deviation
  partial  b = a's mechanism + b's own component
An experience = 4 episodes x 64 steps of each mechanism's AR(1) signal at the experience's poles; the Core sees only
its own AR fits (theta_hat, Laplace variance). Future contexts (consequence of the Core's decision): natural contexts
with independent own-control drift (N(0, 0.05^2)) of every distinct mechanism.
World parameters deliberately differ from the Core's prior (al ~ +-U(0.02, 0.05), psi = 0.025)."""
import numpy as np
from lcn0.kcjepa import ar1


class BWorld:
    def __init__(self, root, truth, salt=0, stream=0):
        r = np.random.default_rng([root, 401, salt]); self.truth = truth; self.root = root
        self.mu = float(r.uniform(0.6, 0.85)); s = r.choice([-1, 1], 2)
        self.al_a = float(s[0] * r.uniform(0.02, 0.05)); self.al_b = self.al_a if truth == "common" else float(s[1] * r.uniform(0.02, 0.05))
        self.psi = 0.025; self.r = np.random.default_rng([root, 402, salt, stream])

    def thetas(self, act, delta=0.08, du=1.5, drift=0.0):
        r = self.r; u = r.normal() + (du if act == "do_u" else 0.0)
        sa = delta if act == "do_a" else 0.0; sb = delta if act == "do_b" else 0.0
        ea, eb = r.normal(0, self.psi), r.normal(0, self.psi); da, db = r.normal(0, drift), r.normal(0, drift)
        h = self.truth
        if h == "same":
            ta = self.mu + self.al_a * u + ea + sa + sb + da; tb = ta
        elif h == "coinc":
            ta = self.mu + self.al_a * u + ea + sa + da; tb = self.mu + self.al_b * u + eb + sb + db
        elif h == "common":
            ta = self.mu + self.al_a * u + sa + da; tb = self.mu + self.al_a * u + sb + db
        else:
            ta = self.mu + self.al_a * u + ea + sa + da; tb = ta + eb + sb + db
        return float(np.clip(ta, 0.2, 0.97)), float(np.clip(tb, 0.2, 0.97))

    def series(self, th, E=4, T=64):
        x = np.zeros((E, T)); x[:, 0] = self.r.normal(0, 1, E)
        for t in range(1, T):
            x[:, t] = th * x[:, t - 1] + self.r.normal(0, np.sqrt(1 - th ** 2), E)
        return x

    def experience(self, act, E=4):
        ta, tb = self.thetas(act); pa, Ja = ar1(self.series(ta, E)); pb, Jb = ar1(self.series(tb, E))
        return np.array([pa, pb]), np.array([1 / Ja, 1 / Jb]), (ta, tb)

    def future_error(self, decision, n=5):
        """mean squared error of predicting theta_b in future contexts from one experience of a (tie / partial) or of b
        alone with ONE episode (untie / abstain: b learned on its own)."""
        err = []
        for _ in range(n):
            ta, tb = self.thetas("obs", drift=0.05)
            pa, _ = ar1(self.series(ta, 4)); pb, _ = ar1(self.series(tb, 1))
            pred = pa if decision in ("tie", "partial") else pb
            err.append((pred - tb) ** 2)
        return float(np.mean(err))
