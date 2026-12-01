"""S3 evaluator worlds: mixed sensors with passive causes. EVALUATOR_ONLY (code/lcn0 never imports this file).
Latent sources (unit stationary variance):
  s0 action-driven AR(1) (pole 0.7, action offsets), s1 PASSIVE cause of interest (pole p1 ~ U(0.5, 0.7)),
  s2 passive competitor (pole p2 ~ U(0.82, 0.9)), s3 slow nuisance (pole 0.985), s4 fast noise source (pole 0.2).
Sensors o = Q s + 0.1 noise (8 sensors, Q ~ N(0, 1/5) drawn per CONTEXT), or nonlinear o = tanh(Q s) + 0.25 (Q s)^2 / 2.
Instrumented context: an extra channel o_extra = s1 + 0.1 noise (the Core forms its state cell from it).
Downstream target: y(t+1) = 0.3 y(t) + k * leak_{pk}(s1)(t) + 0.05 noise (depends only on the passive cause).
Provenance: EXTERNAL_RESEARCH_AGENT test bed."""
import numpy as np
from scipy.signal import lfilter

D_S, K_S, M_S, T_S = 8, 5, 3, 64


class S3World:
    def __init__(self, root):
        r = np.random.default_rng([root, 51, 0]); self.root = root
        self.poles = np.array([0.7, r.uniform(0.5, 0.7), r.uniform(0.82, 0.9), 0.985, 0.2])
        self.off = r.uniform(-1.0, 1.0, M_S); self.k = float(r.uniform(0.8, 1.3) * r.choice([-1, 1])); self.pk = float(r.uniform(0.6, 0.8))

    def mixing(self, ctx_seed):
        return np.random.default_rng([self.root, 52, ctx_seed]).normal(0, 1 / np.sqrt(K_S), (D_S, K_S))

    def collect(self, E, ctx_seed, stream, instrumented=False, nonlinear=False):
        r = np.random.default_rng([self.root, 53, ctx_seed, stream]); Q = self.mixing(ctx_seed); T = T_S
        A = np.zeros((E, T), int); A[:, 0] = r.integers(M_S, size=E)
        for t in range(1, T):
            keep = r.random(E) < 0.6; A[:, t] = np.where(keep, A[:, t - 1], r.integers(M_S, size=E))
        S = np.zeros((E, T + 1, K_S)); sc = np.sqrt(1 - self.poles ** 2)
        S[:, 0] = r.normal(0, 1, (E, K_S))
        for t in range(T):
            inn = r.normal(0, 1, (E, K_S)) * sc
            S[:, t + 1] = self.poles * S[:, t] + inn
            S[:, t + 1, 0] += 0.6 * self.off[A[:, t]] * sc[0]
        lin = S @ Q.T
        O = (np.tanh(lin) + 0.125 * lin ** 2) if nonlinear else lin
        O = O + r.normal(0, 0.1, O.shape)
        if instrumented:
            O = np.concatenate([S[:, :, 1:2] + r.normal(0, 0.1, (E, T + 1, 1)), O], 2)
        z = lfilter([1 - self.pk], [1, -self.pk], S[:, :, 1], axis=1)
        Y = np.zeros((E, T + 1)); Y[:, 0] = r.normal(0, 0.3, E)
        for t in range(T):
            Y[:, t + 1] = 0.3 * Y[:, t] + self.k * z[:, t] + r.normal(0, 0.05, E)
        return O, A, S, Y
