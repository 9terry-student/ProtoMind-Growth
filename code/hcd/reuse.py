"""Functional knowledge reuse across lives (R006 §8).

Knowledge of a previous life is decomposed into functional units instead of being copied as a whole model:
  (1) coordinate functions: the previous life's LIVE grammar coordinates are re-proposed to the new life's ledger
      as SHADOW items (they must earn post-birth credit again in the new world)                 -> 'template'
  (2) operator function: the previous closed-form system's predictions of the increments in the NEW life's own
      states form a pseudo-data prior for the new operators (prior centre = projection of the old function onto the
      new coordinates; prior precision lambda * G): K_lambda = (G (1 + lambda) + R)^-1 (B + lambda B_old),
      B_old = sum_t psi_t yhat_old(t)'. This is a partial modification of the old operator by the new residual
      evidence; coordinates and normalisation may differ between lives (the projection handles it).
  (3) variable abstraction: an action correspondence pi (new action a <-> old action pi(a)) is estimated from the
      new life's first episodes (minimum one-step error of the old operator; all m! permutations, kept only if it
      beats identity by a margin). The relation is reused, the action labels are not.
  (4) empirical Bayes: lambda is chosen per episode from a grid by PREQUENTIAL one-step error on the new life's own
      episodes (follow-the-leader over the grid). Wrong old knowledge drives lambda to 0 -> negative transfer is
      bounded by design; useful old knowledge keeps lambda high early and fades as new data accumulate.
Compared with: fresh (nothing reused), replay (old episodes added to the new sufficient statistics = warm start of
the statistics), template (1 only), functional (1+2+3+4), functional_noperm (1+2+4).
Provenance: EXTERNAL_RESEARCH_AGENT (R006)."""
import itertools
import numpy as np
from .experts import LinStats

LAMBDAS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)


class OldFunction:
    """Frozen closed-form system of a previous life (LinStats with its own lift and normalisation)."""

    def __init__(self, expert):
        self.e = expert

    def predict_increments(self, ep, perm):
        """Teacher-forced predicted raw increments for each transition of ep, using old action perm[a]."""
        e = self.e; O, A = np.asarray(ep["O"]), np.asarray(ep["A"], int)
        st = e.start(O[None, :1], A[None, :0]); x = O[:1].astype(float); out = []
        for t in range(len(A)):
            a = np.array([perm[A[t]]]); dx, aux = e.incr(st, x, a); out.append(dx[0])
            st = e.advance(st, aux, x, O[t + 1:t + 2], a); x = O[t + 1:t + 2]
        return np.array(out)


def estimate_perm(old, eps, m, margin=0.1):
    """Action correspondence from the new life's own episodes (Core-side)."""
    O = np.vstack([e["O"][1:] - e["O"][:-1] for e in eps]); sd = O.std(0) + 1e-9
    err = {}
    for perm in itertools.permutations(range(m)):
        e2 = 0.0
        for ep in eps:
            yh = old.predict_increments(ep, perm); y = ep["O"][1:] - ep["O"][:-1]
            e2 += float((((yh - y) / sd) ** 2).sum())
        err[perm] = e2
    ident = tuple(range(m)); best = min(err, key=err.get)
    if err[best] < (1 - margin) * err[ident]:
        return list(best), {str(k): v for k, v in err.items()}
    return list(ident), {str(k): v for k, v in err.items()}


class FunctionalPrior(LinStats):
    """Closed-form expert on the new life's coordinates with an old-function pseudo-data prior and EB lambda."""
    kind = "functional_reuse"

    def __init__(self, name, d_o, m, mu, sd, lift, Lnorm, old, perm, rho=1e-3, lambdas=LAMBDAS):
        super().__init__(name, d_o, m, mu, sd, lift=lift, rho=rho, Lnorm=Lnorm)
        self.old, self.perm, self.lambdas = old, list(perm), lambdas
        self.Bold = np.zeros((m, self.d, d_o)); self.cum = {l: 0.0 for l in lambdas}; self.lam = lambdas[-1]
        self.lam_hist = []

    def _K_lam(self, lam):
        st = self.st; Ks = []
        for b in range(self.m):
            Dg = np.ones(self.d); Dg[0] = 0.0
            A = st.G[b] * (1 + lam) + np.diag(self.rho * max(st.n[b], 1.0) * Dg + 1e-8)
            Ks.append(np.linalg.solve(A, st.B[b] + lam * self.Bold[b]))
        return np.stack(Ks)

    def K(self):
        import torch
        if self._K is None:
            self._K = torch.as_tensor(self._K_lam(self.lam))
        return self._K

    def ready(self):
        return True

    def update(self, O, A):
        P, Y, A_ = self.psi_episode(O, A)
        yh = self.old.predict_increments(dict(O=O, A=A), self.perm) / self.sd           # old function, new std units
        # prequential one-step error of every lambda BEFORE this episode enters the statistics
        if self.st.n.sum() > 0 or self.lam > 0:
            for l in self.lambdas:
                K = self._K_lam(l); r = Y - np.einsum("nd,ndq->nq", P, K[A_])
                self.cum[l] += float(np.log((r ** 2).sum(1).mean() + 1e-12))
        for b in np.unique(A_):
            k = A_ == b; self.Bold[b] += P[k].T @ yh[k]
        self.st.update(P, Y, A_); self._K = None; self.n_eps += 1
        self.lam = min(self.cum, key=self.cum.get) if self.n_eps > 1 else self.lambdas[-1]
        self.lam_hist.append(dict(n=self.n_eps, lam=self.lam))

    def rebuild(self, eps):
        self.st = type(self.st)(self.d, self.d_o, self.m, prior_prec=self.rho)
        self.Bold = np.zeros((self.m, self.d, self.d_o)); self.cum = {l: 0.0 for l in self.lambdas}; self.n_eps = 0
        for e in eps:
            self.update(e["O"], e["A"])

    def to_json(self):
        d = super().to_json(); d.update(perm=self.perm, lam=self.lam, lam_hist=self.lam_hist, cum={str(k): v for k, v in self.cum.items()})
        return d
