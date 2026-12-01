"""R10-F evaluator-side world (EVALUATOR_ONLY; Core never imports this file).
RareWorld10 ('rw'): 6 channels [x0, x1, x2, y0, y1, y2], 3 actions, T = 50.
  drivers x' = lam[:, a] x + off[:, a] + N(0, 0.15^2)                         (as CompWorld8)
  h'  = p h + (1 - p) x_a x_b ;            y0' = 0.3 y0 + 3 k0 (h' - 0.5)         common mechanism
  c'  = 0.9 c + 0.1 [a_t = a_{t-1} = a_{t-2} = b*]                              hidden CHARGE: only sustained action b*
  y1' = 0.3 y1 + 4 k1 c' x_c                                                    rare under a uniform policy (1/27 per step)
  y2' = 0.3 y2 + k2 x_c x_a                                                     common mechanism
The test distributions are the uniform policy and a persistent policy (blocked, persistence 0.9).
Hidden quantities for functional formation: charge = c', charge_x = c' x_c, h = h'.  Provenance: EXTERNAL_RESEARCH_AGENT."""
import numpy as np
from loom0.envs import World, behavior_action


class RareWorld10(World):
    name = "rw"; d_o = 6; m = 3; T = 50; sig_p = 0.02; sig_o = 0.02; sig_x = 0.15

    def __init__(self, rng):
        self.lam = rng.uniform(0.45, 0.95, (3, 3)); self.off = rng.uniform(-0.7, 0.7, (3, 3))
        r = rng.permutation(3); self.a_, self.b_, self.c_ = int(r[0]), int(r[1]), int(r[2])
        self.bstar = int(rng.integers(3)); self.p = rng.uniform(0.86, 0.94)
        self.k = rng.uniform(0.9, 1.4, 3) * rng.choice([-1, 1], 3)

    def init_state(self, rng):
        return np.r_[rng.normal(0, 1.0, 3), rng.normal(0, 0.3, 3), 0.0, 0.0, -1.0, -1.0]     # h, c, a_{t-1}, a_{t-2}

    def f(self, s, a, rng, noise=True):
        x = s[:3]; y = s[3:6]; h, c, a1, a2 = s[6], s[7], s[8], s[9]
        hn = self.p * h + (1 - self.p) * x[self.a_] * x[self.b_]
        cn = 0.9 * c + 0.1 * float(a == self.bstar and a1 == self.bstar and a2 == self.bstar)
        xn = self.lam[:, a] * x + self.off[:, a] + (rng.normal(0, self.sig_x, 3) + rng.normal(0, self.sig_p, 3) if noise else 0.0)
        yn = np.array([0.3 * y[0] + 3.0 * self.k[0] * (hn - 0.5), 0.3 * y[1] + 4.0 * self.k[1] * cn * x[self.c_],
                       0.3 * y[2] + self.k[2] * x[self.c_] * x[self.a_]])
        if noise:
            yn += rng.normal(0, self.sig_p, 3)
        return np.r_[xn, yn, hn, cn, float(a), a1]

    def h(self, s):
        return np.array(s[:6], float)

    def hidden(self, S, O):
        T = S.shape[1] - 1
        return dict(charge=S[:, 1:, 7], charge_x=S[:, 1:, 7] * S[:, :T, self.c_], h=S[:, 1:, 6])


def rollout(world, rng, policy_fn, T=None):
    """one episode under policy_fn(t, actions_so_far, obs_so_far) -> (action, propensity). Records states (EVALUATOR)."""
    T = world.T if T is None else T
    s = world.init_state(rng); O = [world.obs(s, rng)]; A, P, S = [], [], [s]
    for t in range(T):
        a, p = policy_fn(t, A, O, rng)
        s = world.f(s, a, rng); O.append(world.obs(s, rng)); A.append(a); P.append(p); S.append(s)
    return np.array(O), np.array(A, int), np.array(P), np.array(S)


def test_sets(world, rng, n):
    out = {}
    for pol in ("uniform", "blocked"):
        Os, As, Ss = [], [], []
        for _ in range(n):
            st = {"a": None}
            def fn(t, A, O, r, st=st, pol=pol):
                a, p = behavior_action(r, world.m, st["a"], pol); st["a"] = a; return a, p
            O, A, P, S = rollout(world, rng, fn)
            Os.append(O); As.append(A); Ss.append(S)
        out[pol] = (np.array(Os), np.array(As), np.array(Ss))
    return out
