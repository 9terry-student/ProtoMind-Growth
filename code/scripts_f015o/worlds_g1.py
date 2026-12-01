"""G-PR3-1 evaluator world: the registered S3 sensor world (worlds_s3.S3World, nonlinear mixing) plus a NEW downstream
function y2 of the same passive cause (EVALUATOR_ONLY; code/lcn1 never imports this file).
  y  (known function; the Core forms its function cell F1 from it in the instrumented context)
  y2 (new function, never seen before round 1; few-shot downstream task):
      y2(t+1) = 0.2 y2(t) + k2 * leak_{pk2}(s1)(t - 2) + 0.05 noise,  pk2 ~ U(0.3, 0.5), |k2| ~ U(0.8, 1.3)
Provenance: EXTERNAL_RESEARCH_AGENT test bed (design log D-09)."""
import os, sys
import numpy as np
from scipy.signal import lfilter
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "scripts_f014o"))
from worlds_s3 import S3World, M_S  # noqa: E402,F401


class G1World(S3World):
    def __init__(self, root):
        super().__init__(root); r = np.random.default_rng([root, 154, 0])
        self.pk2 = float(r.uniform(0.3, 0.5)); self.k2 = float(r.uniform(0.8, 1.3) * r.choice([-1, 1]))

    def collect2(self, E, ctx_seed, stream, instrumented=False, nonlinear=True):
        O, A, S, Y = self.collect(E, ctx_seed, stream, instrumented=instrumented, nonlinear=nonlinear)
        r = np.random.default_rng([self.root, 155, ctx_seed, stream]); T = O.shape[1] - 1
        z = lfilter([1 - self.pk2], [1, -self.pk2], S[:, :, 1], axis=1); Y2 = np.zeros((E, T + 1)); Y2[:, 0] = r.normal(0, 0.3, E)
        for t in range(T):
            Y2[:, t + 1] = 0.2 * Y2[:, t] + self.k2 * (z[:, t - 2] if t >= 2 else 0.0) + r.normal(0, 0.05, E)
        return O, A, S, Y, Y2
