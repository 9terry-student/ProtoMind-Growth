"""S4 evaluator worlds. EVALUATOR_ONLY (code/lcn0 never imports this file).
S4a: R013-style plumbing (worlds12.Life) with TWO leak mechanisms Ka, Kb (pb = pa + Delta), one resonance R, one delay D:
     f1 = Ka(R(x0)), f2 = Kb(x1), f3 = R(D(x2)), f4 = Kb(D(x0)).
     A wrong common principle = tying Ka and Kb into one cell; f3 never uses a leak (an innocent function that shares R
     with f1, so contamination can only reach it through the resonance cell).
S4c/S4e: AR(1) / filter simulators for lineage and message-accuracy checks.
Provenance: EXTERNAL_RESEARCH_AGENT test bed."""
import os, sys
import numpy as np
from scipy.signal import lfilter
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "scripts_r012"))
from worlds12 import Life, _delay  # noqa: E402


class S4aUniverse:
    def __init__(self, root, delta):
        r = np.random.default_rng([root, 61, 0]); self.root = root
        self.pa = float(r.uniform(0.72, 0.82)); self.pb = self.pa + delta; self.rho = float(r.uniform(0.86, 0.92))
        self.theta = float(r.uniform(0.35, 0.7)); self.d = int(r.integers(9, 15))

    def ev(self, tree, X, A):
        t = tree[0]
        if t == "x":
            return X[:, :, tree[1]]
        x = self.ev(tree[1], X, A)
        if t in ("Ka", "Kb"):
            p = self.pa if t == "Ka" else self.pb; return lfilter([2 * (1 - p)], [1.0, -p], x, axis=1)
        if t == "R":
            c = np.cos(self.theta); return lfilter(3 * (1 - self.rho) * np.array([1.0, -self.rho * c]), [1.0, -2 * self.rho * c, self.rho ** 2], x, axis=1)
        if t == "D":
            return _delay(x, self.d)
        raise ValueError(t)


S4A_TASKS = [("Ka", ("R", ("x", 0))), ("Kb", ("x", 1)), ("R", ("D", ("x", 2))), ("Kb", ("D", ("x", 0)))]


def ar_series(r, E, T, p, sc=1.0):
    x = np.zeros((E, T)); x[:, 0] = r.normal(0, 1, E)
    for t in range(1, T):
        x[:, t] = p * x[:, t - 1] + r.normal(0, np.sqrt(1 - p ** 2), E)
    return x * sc
