"""OperatorStats: per-action sufficient statistics and posterior for closed-form action operators.

Inherits the algebra of ASTRA A-2 (FWL / online RLS, Sherman-Morrison) and A-3 (NIG posterior) and the
per-action ridge of LOOM fit_ops / NousH cf head (R003/R004).

  G_a = sum_t psi_t psi_t^T,  B_a = sum_t psi_t y_t^T,  S_a = sum_t y_t * y_t (per output), n_a
  posterior mean   K_a = (G_a + R)^{-1} (B_a + R K0_a)          R = prior precision, K0 = prior centre
  posterior cov    Cov(vec K_a[:, j]) = s2_aj (G_a + R)^{-1}
  info question    I_a(psi) = psi^T (G_a + R)^{-1} psi           (OMEGA O-13, Delta-V proxy)

Two ridge conventions:
  * fixed prior precision R (online-exact: rank-1 RLS reproduces the batch solution to rounding);
  * R004 data-scaled ridge rho * n_a * D (batch only; it changes with n_a, so a rank-1 update of the
    inverse is NOT exact -> `K_scaled` recomputes from (G, B)).
Coordinates may change (representation learning). Statistics carry a `version`; statistics computed under
another coordinate version are never reused silently: `rebuild` (bounded replay) or `transform` (exact for a
known invertible linear map psi' = psi T, with the prior transformed consistently).
Provenance: EXTERNAL_RESEARCH_AGENT; algebra HUMAN_SPECIFIED_PRIOR (ridge/NIG)."""
import numpy as np


class OperatorStats:
    def __init__(self, d, q, m, prior_prec=1e-3, bias_prec=1e-8, K0=None, version=0, nu0=1.0, s0=1e-2):
        self.d, self.q, self.m = d, q, m
        r = np.full(d, float(prior_prec)); r[0] = bias_prec
        self.R = np.diag(r)
        self.K0 = np.zeros((m, d, q)) if K0 is None else np.array(K0, float)
        self.G = np.zeros((m, d, d)); self.B = np.zeros((m, d, q)); self.S = np.zeros((m, q)); self.n = np.zeros(m)
        self.P = np.stack([np.linalg.inv(self.R) for _ in range(m)])         # online inverse (G+R)^-1
        self.Kon = self.K0.copy()                                              # online posterior mean
        self.version = version; self.nu0, self.s0 = nu0, s0

    # ---------------------------------------------------------------- accumulation
    def update(self, psi, y, a):
        """Batch accumulation (exact sums). psi (N,d), y (N,q), a (N,)."""
        psi, y, a = np.atleast_2d(psi), np.atleast_2d(y), np.atleast_1d(a)
        for b in np.unique(a):
            k = a == b
            X, Y = psi[k], y[k]
            self.G[b] += X.T @ X; self.B[b] += X.T @ Y; self.S[b] += (Y * Y).sum(0); self.n[b] += k.sum()
        self._online_dirty = True

    def update_rank1(self, psi, y, a):
        """Online RLS step (Sherman-Morrison) for one transition; also updates the exact sums."""
        psi = np.asarray(psi, float); y = np.asarray(y, float); a = int(a)
        P = self.P[a]
        Pp = P @ psi
        den = 1.0 + psi @ Pp
        self.P[a] = P - np.outer(Pp, Pp) / den
        g = self.P[a] @ psi                                   # gain
        self.Kon[a] = self.Kon[a] + np.outer(g, y - psi @ self.Kon[a])
        self.G[a] += np.outer(psi, psi); self.B[a] += np.outer(psi, y); self.S[a] += y * y; self.n[a] += 1

    # ---------------------------------------------------------------- posterior
    def K(self, a=None):
        if a is None:
            return np.stack([self.K(b) for b in range(self.m)])
        A = self.G[a] + self.R
        return np.linalg.solve(A, self.B[a] + self.R @ self.K0[a])

    def K_scaled(self, rho, a=None):
        """R004 convention: (G + rho n_a D + 1e-8 I)^-1 B (no prior centre)."""
        if a is None:
            return np.stack([self.K_scaled(rho, b) for b in range(self.m)])
        Dg = np.ones(self.d); Dg[0] = 0.0
        A = self.G[a] + np.diag(rho * max(self.n[a], 1.0) * Dg + 1e-8)
        return np.linalg.solve(A, self.B[a])

    def Pinv(self, a):
        return np.linalg.inv(self.G[a] + self.R)

    def s2(self, a):
        """NIG-style residual variance per output: (SSE + prior term + nu0 s0) / (n + nu0)."""
        K = self.K(a)
        sse = self.S[a] - 2 * np.einsum("dq,dq->q", K, self.B[a]) + np.einsum("dq,de,eq->q", K, self.G[a], K)
        dk = K - self.K0[a]
        pen = np.einsum("dq,de,eq->q", dk, self.R, dk)
        return np.maximum(sse + pen + self.nu0 * self.s0, 1e-12) / (self.n[a] + self.nu0)

    def info(self, psi, a):
        """psi^T (G_a+R)^-1 psi for psi (N,d) -> (N,)"""
        P = self.Pinv(a)
        return np.einsum("nd,de,ne->n", psi, P, psi)

    def pred_var(self, psi, a):
        """Predictive variance per output (N,q): s2 (1 + psi^T P psi)."""
        return self.s2(a)[None, :] * (1.0 + self.info(psi, a))[:, None]

    def log_evidence(self, a):
        """Gaussian marginal likelihood (known-s2 approximation) of the data of action a under prior (K0, R)."""
        s2 = self.s2(a)
        A = self.G[a] + self.R
        sign, ld_A = np.linalg.slogdet(A); _, ld_R = np.linalg.slogdet(self.R)
        K = self.K(a)
        sse = self.S[a] - 2 * np.einsum("dq,dq->q", K, self.B[a]) + np.einsum("dq,de,eq->q", K, self.G[a], K)
        dk = K - self.K0[a]
        pen = np.einsum("dq,de,eq->q", dk, self.R, dk)
        n = self.n[a]
        return float(np.sum(-0.5 * (sse + pen) / s2 - 0.5 * n * np.log(2 * np.pi * s2) - 0.5 * (ld_A - ld_R)))

    # ---------------------------------------------------------------- coordinate changes
    def rebuild(self, psi, y, a, version):
        """Statistics under new coordinates from a bounded replay of the Core's own transitions."""
        new = OperatorStats(self.d if psi.shape[1] == self.d else psi.shape[1], self.q, self.m, version=version)
        new.R = np.diag(np.r_[self.R[0, 0], np.full(psi.shape[1] - 1, self.R[1, 1])])
        new.K0 = np.zeros((self.m, psi.shape[1], self.q))
        new.P = np.stack([np.linalg.inv(new.R) for _ in range(self.m)]); new.Kon = new.K0.copy()
        new.update(psi, y, a)
        return new

    def transform(self, T, version):
        """Exact re-expression for psi' = psi @ T (T invertible, d x d). Posterior mean maps K' = T^-1 K."""
        Ti = np.linalg.inv(T)
        new = OperatorStats(self.d, self.q, self.m, version=version)
        new.G = np.einsum("ji,ajk,kl->ail", T, self.G, T)
        new.B = np.einsum("ji,ajq->aiq", T, self.B)
        new.S, new.n = self.S.copy(), self.n.copy()
        new.R = T.T @ self.R @ T
        new.K0 = np.einsum("ij,ajq->aiq", Ti, self.K0)
        new.P = np.stack([np.linalg.inv(new.G[b] + new.R) for b in range(self.m)])
        new.Kon = np.einsum("ij,ajq->aiq", Ti, self.Kon)
        return new

    def state(self):
        return dict(d=self.d, q=self.q, m=self.m, G=self.G, B=self.B, S=self.S, n=self.n, R=self.R, K0=self.K0,
                    version=self.version)


def cf_solve_torch(Psi, Y, a, m, rho, bias_free=True):
    """Differentiable per-action ridge (R004 cf head): K_b = (X_b'X_b + rho n_b D + 1e-8 I)^-1 X_b'Y_b.
    Psi (N,d), Y (N,q), a (N,) long tensor -> K (m, d, q)."""
    import torch
    d = Psi.shape[1]
    Dg = torch.ones(d, dtype=Psi.dtype)
    if bias_free:
        Dg[0] = 0.0
    Ks = []
    for b in range(m):
        mk = (a == b).to(Psi.dtype)[:, None]
        nb = torch.clamp(mk.sum(), min=1.0)
        Xm = Psi * mk
        G = Xm.T @ Psi + torch.diag(rho * nb * Dg + 1e-8)
        Ks.append(torch.linalg.solve(G, Xm.T @ Y))
    return torch.stack(Ks)
