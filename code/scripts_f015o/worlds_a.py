"""Study A evaluator worlds. EVALUATOR_ONLY (code/lcn1 and code/lcn0 never import this file).
R013-style plumbing (worlds12.Life: 3 action-driven sources x0..x2, targets y3..y6) with mechanisms
  Ka, Kb   leak cells (pb = pa + delta)          gain 2(1-p)/(1-pL)
  Ra, Rb   resonances (pair rho e^{+-i theta} with zero rho cos theta; Rb = Ra unless scenario 'twotie')
  D        delay d in [9, 15)
  X        extra pole px (only scenario 'local': a structural element of f3 that the Core's graph lacks)
Functions: f1 = Ka(Ra(x0)), f2 = Kb(x1), f3 = [X](Rb(D(x2))), f4 = Kb(D(x0)).
Scenarios (the Core's starting graph is given by the experiment script; truths for scoring are below):
  s1  wrong common principle K = {f1, f2, f4} (delta in 0, .02, .05, .10; delta 0 = tie correct)
  s2  wrong K tie + missing local factor X in f3                      (two simultaneous causes)
  s3  wrong K tie + wrong R tie (Rb theta = Ra theta + 0.2)             (two wrong common principles)
  s4  correct ties, R carries a contaminated borrowed prior            (wrong prior)
  s5  correct graph, no error                                          (false-alarm control)
  s6  wrong K tie AND contaminated prior on R                          (tie + prior)
Provenance: EXTERNAL_RESEARCH_AGENT test bed."""
import os, sys
import numpy as np
from scipy.signal import lfilter
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "scripts_r012"))
from worlds12 import Life, _delay  # noqa: E402,F401


class AUniverse:
    def __init__(self, root, scen, delta):
        r = np.random.default_rng([root, 201, 0]); self.root, self.scen = root, scen
        self.pa = float(r.uniform(0.72, 0.82)); self.pb = self.pa + delta
        self.rho = float(r.uniform(0.86, 0.92)); self.theta = float(r.uniform(0.35, 0.7)); self.d = int(r.integers(9, 15))
        self.theta_b = self.theta + (0.2 if scen == "s3" else 0.0); self.px = float(r.uniform(0.5, 0.7))

    def _res(self, x, rho, th):
        c = np.cos(th); return lfilter(3 * (1 - rho) * np.array([1.0, -rho * c]), [1.0, -2 * rho * c, rho ** 2], x, axis=1)

    def ev(self, tree, X, A):
        t = tree[0]
        if t == "x":
            return X[:, :, tree[1]]
        x = self.ev(tree[1], X, A)
        if t in ("Ka", "Kb", "X"):
            p = {"Ka": self.pa, "Kb": self.pb, "X": self.px}[t]; return lfilter([2 * (1 - p)], [1.0, -p], x, axis=1)
        if t == "Ra":
            return self._res(x, self.rho, self.theta)
        if t == "Rb":
            return self._res(x, self.rho, self.theta_b)
        if t == "D":
            return _delay(x, self.d)
        raise ValueError(t)

    def tasks(self):
        f3 = ("Rb", ("D", ("x", 2)))
        if self.scen == "s2":
            f3 = ("X", f3)
        return [("Ka", ("Ra", ("x", 0))), ("Kb", ("x", 1)), f3, ("Kb", ("D", ("x", 0)))]


TRUTH = {"s1": "untie K {f1}", "s2": "untie K {f1} + local f3", "s3": "untie K {f1} + untie R {f1}", "s4": "drop prior R", "s5": "keep",
         "s6": "untie K {f1} + drop prior R"}
