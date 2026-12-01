"""G-PR3-2 evaluator world (EVALUATOR_ONLY; code/lcn1 never imports this file).
Three action-driven sources x0..x2 (AR(0.8) + sticky action offsets), functions y(t+1) = 0.3 y(t) + sum_m k_m M_m(x)(t) + 0.1 e.
Mechanisms:
  K   leak pole pk on a source            R   resonance (rho, theta) with zero rho cos theta
  DK  delay d then leak                    EV  BILINEAR EVENT: x1(t) * 1[x2(t-3) > th]  (no LTI / latch cell can express it;
                                               the gate is a source threshold, not an action)
Variants used as controls: EV' (threshold 0.8 instead of 0.4: specialisation), EV_lag6 (lag 6: contaminated sender),
PROD (x1(t) * x2(t-3), no threshold: different content, 'shuffled-content' control).
Eras: 0: f1 = K(x0), f2 = R(x1), f3 = DK(x2) | 1: f4 = K(x0) + EV, f4c = R(x1) + K(x2) (no event) |
      2: f5 = EV + R(x0), f6 = EV'(x1, x2) | 3 (few-shot, n = 1): f7 = 1.5 EV + K(x1), f8 = -EV + DK(x0)
Provenance: EXTERNAL_RESEARCH_AGENT test bed."""
import zlib
import numpy as np
from scipy.signal import lfilter

T_G2 = 64


class G2World:
    def __init__(self, root):
        r = np.random.default_rng([root, 921, 0]); self.root = root
        self.pk = float(r.uniform(0.6, 0.85)); self.rho = float(r.uniform(0.85, 0.92)); self.th = float(r.uniform(0.35, 0.7)); self.d = int(r.integers(3, 7))
        self.off = r.uniform(-0.8, 0.8, (3, 3)); self.k = {f: float(r.uniform(0.8, 1.3) * r.choice([-1, 1])) for f in ("f1", "f2", "f3", "f4", "f4c", "f5", "f6", "f7", "f8")}

    def sources(self, E, r):
        T = T_G2; A = np.zeros((E, T), int); A[:, 0] = r.integers(3, size=E)
        for t in range(1, T):
            A[:, t] = np.where(r.random(E) < 0.6, A[:, t - 1], r.integers(3, size=E))
        X = np.zeros((E, T + 1, 3)); X[:, 0] = r.normal(0, 1, (E, 3))
        for t in range(T):
            X[:, t + 1] = 0.8 * X[:, t] + 0.3 * self.off[:, A[:, t]].T + r.normal(0, 0.6, (E, 3))
        return X, A

    def mech(self, name, X):
        x = lambda i: X[:, :, i]
        if name.startswith("K"):
            s = int(name[1]); return lfilter([1 - self.pk], [1, -self.pk], x(s), axis=1)
        if name.startswith("R"):
            s = int(name[1]); c = np.cos(self.th)
            return lfilter(3 * (1 - self.rho) * np.array([1.0, -self.rho * c]), [1.0, -2 * self.rho * c, self.rho ** 2], x(s), axis=1)
        if name.startswith("DK"):
            s = int(name[2]); z = np.zeros_like(x(s)); z[:, self.d:] = x(s)[:, :-self.d]; return lfilter([1 - self.pk], [1, -self.pk], z, axis=1)
        lag, th, prod = {"EV": (3, 0.4, False), "EVp": (3, 0.8, False), "EV6": (6, 0.4, False), "PROD": (3, None, True)}[name]
        g = np.zeros_like(x(2)); g[:, lag:] = x(2)[:, :-lag]
        return x(1) * (g if prod else (g > th).astype(float))

    FUNCS = {"f1": [("K0", 1)], "f2": [("R1", 1)], "f3": [("DK2", 1)], "f4": [("K0", 1), ("EV", 1)], "f4c": [("R1", 1), ("K2", 1)],
             "f5": [("EV", 1), ("R0", 1)], "f6": [("EVp", 1)], "f7": [("EV", 1.5), ("K1", 1)], "f8": [("EV", -1), ("DK0", 1)],
             "sender_contam": [("EV6", 1)], "sender_prod": [("PROD", 1)]}

    def data(self, fname, E, stream):
        r = np.random.default_rng([self.root, 922, zlib.crc32(fname.encode()) % 10007, stream]); X, A = self.sources(E, r)
        M = sum(w * self.mech(m, X) for m, w in self.FUNCS[fname]); k = self.k.get(fname, 1.0); y = np.zeros((E, T_G2 + 1)); y[:, 0] = r.normal(0, 0.3, E)
        for t in range(T_G2):
            y[:, t + 1] = 0.3 * y[:, t] + k * M[:, t] + 0.1 * r.normal(0, 1, E)
        return X, A, y
