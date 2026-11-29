"""Law-seeking representations (R004, B-4).

R003 found that prediction-grown lifts carry no conservation law (0/32) and that laws need a separate
objective (LAW-LIFT degree-2 analysis lift, TLX on learned operators). Both are restricted to quadratic
forms in the grammar coordinates. R004 adds two law-seeking mechanisms that work on ANY coordinate set,
including coordinates learned by gradient:

LAW-SFA (closed form, on a given lift Psi):
    minimise  w' D w  subject to  w' C w = 1,
    D = E[(Psi_{t+1}-Psi_t)(Psi_{t+1}-Psi_t)'] pooled over all actions,  C = Cov(Psi)
    -> generalized eigenproblem D w = lambda C w; the smallest lambda is the slowest feature. A conserved
       quantity under every action has lambda ~ 0 (only noise). (Slow Feature Analysis restricted to the
       Core's coordinates; the law is the eigenvector, never a supplied formula.)

LawSeeker (learned, "law branch"):
    q_phi(x) = MLP(x) scalar,  L = mean (q(x_{t+1}) - q(x_t))^2 / Var(q)   (scale invariant neural SFA)
    trained on the Core's own transitions only; accepted only by a prospective test on episodes that
    arrive after training (R003 rule: within-episode / across-episode variance ratio < 0.05).

Provenance: objectives HUMAN_SPECIFIED_PRIOR (designed by EXTERNAL_RESEARCH_AGENT). Which function is found is
CORE_GENERATED in this prototype. Comparison with a true invariant is EVALUATOR_ONLY.
"""
import numpy as np
from scipy.linalg import eigh
from . import ad
from .ad import V, P, tanh, mean, square, sg

TAU_LAW = 0.05          # R003 frozen law-support threshold (exp_tlx: ratio < 0.05)


def law_ratio(vals):
    """vals: (n_eps, T) law values on prospective episodes -> within/across variance ratio (R003 test_law)."""
    vals = np.asarray(vals)
    return float(vals.var(axis=1).mean() / (vals.mean(axis=1).var() + 1e-12))


def sfa_law(Psi_eps, ridge=1e-6):
    """Psi_eps: list of (T+1, d) coordinate arrays WITHOUT the constant column. Returns w, eigenvalues (sorted)."""
    Pall = np.vstack(Psi_eps)
    mu = Pall.mean(0)
    Cm = np.cov((Pall - mu).T).reshape(Pall.shape[1], Pall.shape[1])
    Dd = np.vstack([np.diff(P, axis=0) for P in Psi_eps])
    Dm = (Dd.T @ Dd) / len(Dd)
    Cm = Cm + ridge * np.trace(Cm) / len(Cm) * np.eye(len(Cm))
    lam, W = eigh(Dm, Cm)
    return W[:, 0], lam, mu


def deg2_lift(O):
    d = O.shape[1]
    cols = [O[:, i] for i in range(d)] + [O[:, i] * O[:, j] for i in range(d) for j in range(i, d)]
    return np.stack(cols, 1)


class LawSeeker:
    def __init__(self, d_o, seed, hid=32):
        r = np.random.default_rng(seed)
        self.d_o = d_o
        self.p = dict(W1=P(r.normal(0, 1 / np.sqrt(d_o), (d_o, hid))), b1=P(r.uniform(-1, 1, hid)),
                      W2=P(r.normal(0, 1 / np.sqrt(hid), (hid, 1))), wl=P(r.normal(0, 0.1, (d_o, 1))))
        self.mu = np.zeros(d_o); self.sd = np.ones(d_o)
        self.rng = np.random.default_rng(r.integers(1 << 31)); self.hist = []

    def set_norm(self, eps):
        O = np.vstack([e["O"] for e in eps]); self.mu, self.sd = O.mean(0), O.std(0) + 1e-6

    def q(self, X):
        p = self.p
        return tanh(X @ p["W1"] + p["b1"]) @ p["W2"] + X @ p["wl"]

    def q_np(self, O):
        X = (O - self.mu) / self.sd; p = {k: v.v for k, v in self.p.items()}
        return (np.tanh(X @ p["W1"] + p["b1"]) @ p["W2"] + X @ p["wl"])[:, 0]

    def pairs(self, eps, n):
        X0, X1, G = [], [], []
        for i, e in enumerate(eps):
            X = (e["O"] - self.mu) / self.sd
            X0.append(X[:-1]); X1.append(X[1:]); G.append(np.full(len(X) - 1, i))
        X0, X1, G = np.vstack(X0), np.vstack(X1), np.concatenate(G)
        if len(X0) > n:
            s = self.rng.choice(len(X0), n, replace=False); X0, X1, G = X0[s], X1[s], G[s]
        return X0, X1, G

    def loss(self, X0, X1, G=None):
        q0 = self.q(V(X0)); q1 = self.q(V(X1))
        num = mean(square(q1 - q0))
        mq = mean(q0, axis=0)
        var = mean(square(q0 - mq))
        return ad.div(num, var + 1e-6)

    def train(self, eps, steps=1500, B=256, lr=3e-3):
        self.set_norm(eps)
        nv = max(1, len(eps) // 5); tr, va = eps[:-nv], eps[-nv:]
        opt = ad.Adam(self.p, lr=lr)
        best = (np.inf, None)
        for it in range(steps):
            X0, X1, G = self.pairs(tr, B)
            opt.zero(); L = self.loss(X0, X1, G); ad.backward(L)
            opt.step(lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * it / steps))))
            if (it + 1) % 100 == 0:
                vr = law_ratio_slow(self, va)
                self.hist.append(dict(it=it + 1, train=float(L.v), val_slowness=vr))
                if vr < best[0]:
                    best = (vr, {k: v.v.copy() for k, v in self.p.items()})
        for k, v in best[1].items():
            self.p[k].v = v
        return best[0]


def law_ratio_slow(ls, eps):
    """Slowness on held-out own episodes: mean squared one-step change / variance of q (Core-side selection)."""
    q = [ls.q_np(e["O"]) for e in eps]
    d = np.concatenate([np.diff(v) for v in q]); allq = np.concatenate(q)
    return float(np.mean(d ** 2) / (allq.var() + 1e-12))
