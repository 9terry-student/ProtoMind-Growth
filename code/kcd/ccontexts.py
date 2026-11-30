"""Continuous and partially shared contexts (R007 §E2b). Same interface as hcd.contexts.ContextSystem
(score(ep) before the episode is used -> dict(mse, sys); observe(ep, sc, now, truth); predict(ev, how); to_json()).
All structures share the KnowledgeCore lift (coordinates), the closed-form readout and the update times.

  forget        one operator on exponentially forgotten statistics; forgetting factor gamma chosen by FTL on the
                cumulative prequential H-step log loss over the grid (1, 0.9, 0.75, 0.5)            (drift baseline)
  shared_resid  R006 library contexts whose operators shrink to the operator of ALL experience:
                K_c = (G_c + w G_all + R)^-1 (B_c + w B_all),  w = n0 / n_all  (n0 = 50 transitions): a context
                is a residual on shared knowledge (partially shared worlds keep the shared part)
  branch        R006 library; a newborn context INHERITS the best old context's statistics at weight 0.3
                (modify instead of starting from nothing); its own evidence then pulls it away
  embed         parameterized operator K(theta) = Kbar + sum_k theta_k D_k (r = 2). Kbar = operator of all
                experience; D_k = top principal directions of per-episode operator deviations (each episode's
                ridge operator with prior centre Kbar, tau = 5). Per item, a Gaussian belief over theta
                (prior N(0, I)) from the item's own context transitions (one-step residuals, linear in theta);
                the posterior mean drives the rollout. Continuous drift = movement of theta; revisits need no
                library.
Provenance: EXTERNAL_RESEARCH_AGENT (R007); constants HUMAN_SPECIFIED_PRIOR."""
import copy
import numpy as np
import torch
from hcd.contexts import ContextSystem
from hcd.experts import LinStats, rollout, windows, DT
from hcd.pool import mse_std
from kcloom.opstats import OperatorStats

GAMMAS = (1.0, 0.9, 0.75, 0.5)


def _new(kc, d_o, m, name):
    return LinStats(name, d_o, m, kc.mu, kc.sd, lift=kc.lift, rho=kc.rho, Lnorm=(kc.Lmu, kc.Lsd))


class _Base:
    """Shared plumbing: episode cache per coordinate version."""

    def __init__(self, mode, d_o, m, kc, H=10):
        self.mode, self.d_o, self.m, self.kc, self.H = mode, d_o, m, kc, H
        self.eps = []; self.version = None; self.cache = []; self.log = []; self.losses = []

    def _sync(self):
        if self.version != self.kc.version:
            self.version = self.kc.version; e = _new(self.kc, self.d_o, self.m, "tmp")
            self.cache = [e.psi_episode(ep["O"], ep["A"]) for ep in self.eps]; self._tmpl = e
            self._refit()

    def _add(self, ep):
        self.eps.append(ep)
        if self.version == self.kc.version:
            self.cache.append(self._tmpl.psi_episode(ep["O"], ep["A"]))
        self._sync() if self.version != self.kc.version else self._refit()


class ForgetSystem(_Base):
    def __init__(self, d_o, m, kc, H=10, gammas=GAMMAS):
        super().__init__("forget", d_o, m, kc, H)
        self.gammas = gammas; self.cum = {g: 0.0 for g in gammas}; self.ex = {}; self.gam = gammas[0]; self.hist = []

    def _refit(self):
        n = len(self.cache); self.ex = {}
        if n == 0:
            return
        for g in self.gammas:
            e = copy.copy(self._tmpl); e.st = OperatorStats(e.d, self.d_o, self.m, prior_prec=e.rho)
            for i, (P, Y, A) in enumerate(self.cache):
                w = np.sqrt(g ** (n - 1 - i)); e.st.update(P * w, Y * w, A)
            e._K = None; e.n_eps = n; self.ex[g] = e

    def ready(self):
        return {g: e for g, e in self.ex.items() if e.ready()}

    def score(self, ep):
        self._sync(); R = self.ready()
        if not R:
            return None
        items = windows(ep, H=self.H); sd = self.kc.sd
        mse = {g: float(np.mean([mse_std(rollout(e, it["ctxO"], it["ctxA"], it["futA"]), it["futO"], sd) for it in items])) for g, e in R.items()}
        return dict(mse=mse, sys=mse.get(self.gam, next(iter(mse.values()))))

    def observe(self, ep, sc, now, truth=None):
        if sc is not None:
            for g, v in sc["mse"].items():
                self.cum[g] += np.log(v + 1e-12)
            self.gam = min(self.cum, key=self.cum.get)
        self._add(ep); self.hist.append(dict(t=now, gamma=self.gam))
        self.losses.append(dict(t=now, sys=None if sc is None else sc["sys"], truth=truth))

    def predict(self, ev, how="active"):
        self._sync(); R = self.ready()
        if not R:
            return None
        e = R.get(self.gam) or next(iter(R.values()))
        return rollout(e, ev["ctxO"], ev["ctxA"], ev["futA"])

    def to_json(self):
        return dict(mode=self.mode, gamma_hist=self.hist, cum={str(k): v for k, v in self.cum.items()})


class SRExpert(LinStats):
    """Context operator shrunk to the operator of all experience (pseudo-data weight w = n0 / n_all)."""

    def __init__(self, *a, shared=None, n0=50.0, **k):
        super().__init__(*a, **k); self.shared, self.n0 = shared, n0; self._key = None

    def K(self):
        sh = self.shared.st; key = (tuple(self.st.n), tuple(sh.n))
        if self._K is None or self._key != key:
            Ks = []
            for b in range(self.m):
                w = self.n0 / max(sh.n[b], 1.0)
                Dg = np.ones(self.d); Dg[0] = 0.0
                A = self.st.G[b] + w * sh.G[b] + np.diag(self.rho * max(self.st.n[b] + w * sh.n[b], 1.0) * Dg + 1e-8)
                Ks.append(np.linalg.solve(A, self.st.B[b] + w * sh.B[b]))
            self._K = torch.as_tensor(np.stack(Ks)); self._key = key
        return self._K

    def ready(self):
        return self.st.n.min() >= 1 and self.shared.st.n.min() >= 3


class SharedResidSystem(ContextSystem):
    def __init__(self, d_o, m, kc, **k):
        super().__init__("library", d_o, m, kc, **k); self.mode = "shared_resid"; self.all = None

    def _shared(self):
        if self.all is None or self.all.lift.sigs() != self.kc.lift.sigs() or self._allv != self.kc.version:
            self.all = _new(self.kc, self.d_o, self.m, "ALL"); self.all.rebuild(self.eps); self._allv = self.kc.version
        return self.all

    def _new_expert(self, cid):
        kc = self.kc
        return SRExpert(cid, self.d_o, self.m, kc.mu, kc.sd, lift=kc.lift, rho=kc.rho, Lnorm=(kc.Lmu, kc.Lsd), shared=self._shared())

    def sync(self):
        if self.kc.mu is None or self.version == self.kc.version:
            return
        self.all = None; sh = self._shared(); super().sync()
        for c in self.ctx.values():
            c["expert"].shared = sh

    def observe(self, ep, sc, now, truth=None):
        sh = self._shared()                       # built before the episode is appended -> updated once below
        mode = self.mode; self.mode = "library"
        try:
            super().observe(ep, sc, now, truth)
        finally:
            self.mode = mode
        sh.update(ep["O"], ep["A"]); self.all = sh
        for c in self.ctx.values():
            c["expert"].shared = self.all

    def score(self, ep):
        mode = self.mode; self.mode = "library"
        try:
            return super().score(ep)
        finally:
            self.mode = mode

    def predict(self, ev, how="mix"):
        mode = self.mode; self.mode = "library"
        try:
            return super().predict(ev, how)
        finally:
            self.mode = mode


class BranchSystem(ContextSystem):
    """Library whose newborn context inherits the best old context's statistics (weight w0)."""

    def __init__(self, d_o, m, kc, w0=0.3, **k):
        super().__init__("library", d_o, m, kc, **k); self.w0 = w0; self.inherit = {}

    def _birth(self, now, why):
        src = self.active
        cid = super()._birth(now, why)
        if src is not None and src in self.ctx:
            self.inherit[cid] = src; self._apply(cid)
            self.log.append(dict(ev="INHERIT", ctx=cid, frm=src, w=self.w0, t=now))
        return cid

    def _apply(self, cid):
        src = self.inherit.get(cid)
        if src is None or src not in self.ctx:
            return
        so = self.ctx[src]["expert"].st; st = self.ctx[cid]["expert"].st
        st.G += self.w0 * so.G; st.B += self.w0 * so.B; st.S += self.w0 * so.S; st.n += self.w0 * so.n
        self.ctx[cid]["expert"]._K = None

    def sync(self):
        v = self.version; super().sync()
        if v != self.version:
            for cid in self.order:
                self._apply(cid)

    def to_json(self):
        d = super().to_json(); d.update(mode="branch", inherit=self.inherit)
        return d


class EmbedExpert(LinStats):
    """K(theta) = Kbar + sum_k theta_k D_k; theta per item = posterior mean of a Gaussian belief: prior = empirical
    distribution of the per-episode thetas (mean m0, covariance C0), likelihood = the item's own context transitions
    (one-step residuals linear in theta, noise variance s2 from the fit)."""
    kind = "embedded_operator"

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.D = None; self.Kbar = None; self.m0 = None; self.C0 = None; self.s2 = 1.0

    def K(self):
        if self.Kbar is not None:
            return torch.as_tensor(self.Kbar)
        return super().K()

    def theta_post(self, P_rows, R_rows, A_rows):
        """P (T, d), residual R (T, q), A (T,) of one context -> posterior mean theta (r,)."""
        r = len(self.D); g = np.stack([np.einsum("td,tdq->tq", P_rows, self.D[k][A_rows]) for k in range(r)], 1)
        GG = np.einsum("trq,tsq->rs", g, g) / self.s2; GR = np.einsum("trq,tq->r", g, R_rows) / self.s2
        Pi = np.linalg.inv(self.C0)
        return np.linalg.solve(GG + Pi, GR + Pi @ self.m0)

    def start(self, ctxO, ctxA):
        with torch.no_grad():
            X = torch.as_tensor((np.asarray(ctxO) - self.mu) / self.sd, dtype=DT); A = np.asarray(ctxA)
            S = self.lift.init_state(X.shape[0]); B = X.shape[0]; Ps, Rs = [], []
            Kb = self.K().numpy()
            for t in range(A.shape[1]):
                P = self._psi(X[:, t], S).numpy(); a = A[:, t]
                Ps.append(P); Rs.append((X[:, t + 1] - X[:, t]).numpy() - np.einsum("bd,bdq->bq", P, Kb[a]))
                S = self.lift.advance(S, X[:, t + 1], torch.as_tensor(A[:, t]))
            if self.D is None or A.shape[1] == 0:
                return dict(S=S, theta=np.zeros((B, 0)))
            Ps = np.stack(Ps, 1); Rs = np.stack(Rs, 1)
            theta = np.stack([self.theta_post(Ps[i], Rs[i], A[i]) for i in range(B)])
            return dict(S=S, theta=theta)

    def incr(self, state, x, a):
        dx, P = super().incr(state, x, a)
        if self.D is not None and state["theta"].shape[1]:
            a = np.asarray(a); th = state["theta"]
            corr = sum(th[:, k:k + 1] * np.einsum("bd,bdq->bq", P, self.D[k][a]) for k in range(len(self.D)))
            dx = dx + corr * self.sd
        return dx, P

    def advance(self, state, aux, x, xn, a):
        s = super().advance(state, aux, x, xn, a); s["theta"] = state["theta"]
        return s


class EmbedSystem(_Base):
    def __init__(self, d_o, m, kc, H=10, r=2, tau=5.0):
        super().__init__("embed", d_o, m, kc, H); self.r, self.tau = r, tau; self.ex = None; self.sv = []; self.theta_ep = []

    def _refit(self, iters=4, lam=1e-2):
        """Bilinear fit by alternating least squares: [Kbar, D_1..D_r] per action from augmented features
        [psi, theta_e1 psi, ..., theta_er psi] (ridge lam on D), then theta_e per episode by least squares;
        thetas standardized across episodes each iteration. Initial thetas: principal components of per-episode
        ridge operators (prior centre = pooled operator, tau)."""
        if not self.cache:
            self.ex = None; return
        e = EmbedExpert("EMB", self.d_o, self.m, self.kc.mu, self.kc.sd, lift=self.kc.lift, rho=self.kc.rho, Lnorm=(self.kc.Lmu, self.kc.Lsd))
        for P, Y, A in self.cache:
            e.st.update(P, Y, A)
        e.n_eps = len(self.cache); self.ex = e
        nE = len(self.cache)
        if nE < 4:
            return
        Kb = e.st.K_scaled(e.rho); d = e.d; r = self.r
        dev = []
        for P, Y, A in self.cache:
            Ke = Kb.copy()
            for b in np.unique(A):
                k = A == b; Ke[b] = np.linalg.solve(P[k].T @ P[k] + self.tau * np.eye(d), P[k].T @ Y[k] + self.tau * Kb[b])
            dev.append((Ke - Kb).ravel())
        U, sv, Vt = np.linalg.svd(np.array(dev), full_matrices=False)
        th = U[:, :r] * np.sqrt(nE)
        for _ in range(iters):
            th = (th - th.mean(0)) / (th.std(0) + 1e-9)
            Ks = []
            for b in range(self.m):
                F, T = [], []
                for (P, Y, A), t in zip(self.cache, th):
                    k = A == b
                    F.append(np.hstack([P[k]] + [t[j] * P[k] for j in range(r)])); T.append(Y[k])
                F = np.vstack(F); T = np.vstack(T)
                reg = np.diag(np.concatenate([np.full(d, e.rho * len(F)), np.full(r * d, lam * len(F))])); reg[0, 0] = 1e-8
                Ks.append(np.linalg.solve(F.T @ F + reg, F.T @ T))
            Ks = np.stack(Ks)                                           # (m, d (1 + r), q)
            Kbar = Ks[:, :d]; D = [Ks[:, d * (j + 1): d * (j + 2)] for j in range(r)]
            new = []
            for P, Y, A in self.cache:
                R = Y - np.einsum("td,tdq->tq", P, Kbar[A])
                g = np.stack([np.einsum("td,tdq->tq", P, D[j][A]) for j in range(r)], 1)
                GG = np.einsum("trq,tsq->rs", g, g); GR = np.einsum("trq,tq->r", g, R)
                new.append(np.linalg.solve(GG + 1e-6 * np.eye(r), GR))
            th = np.array(new)
        res = []
        for (P, Y, A), t in zip(self.cache, th):
            Kt = Kbar + sum(t[j] * D[j] for j in range(r)); res.append(Y - np.einsum("td,tdq->tq", P, Kt[A]))
        e.Kbar, e.D = Kbar, D
        e.m0 = th.mean(0); e.C0 = np.cov(th.T).reshape(r, r) + 1e-3 * np.eye(r); e.s2 = float(np.mean(np.vstack(res) ** 2))
        self.sv = (sv[:r] / np.sqrt(nE)).tolist(); self.theta_ep = th.round(3).tolist()

    def ready(self):
        return {"EMB": self.ex} if self.ex is not None and self.ex.ready() else {}

    def score(self, ep):
        self._sync(); R = self.ready()
        if not R:
            return None
        items = windows(ep, H=self.H); sd = self.kc.sd
        v = float(np.mean([mse_std(rollout(self.ex, it["ctxO"], it["ctxA"], it["futA"]), it["futO"], sd) for it in items]))
        return dict(mse=dict(EMB=v), sys=v)

    def observe(self, ep, sc, now, truth=None):
        self._add(ep); self.losses.append(dict(t=now, sys=None if sc is None else sc["sys"], truth=truth))

    def predict(self, ev, how="active"):
        self._sync()
        if not self.ready():
            return None
        return rollout(self.ex, ev["ctxO"], ev["ctxA"], ev["futA"])

    def to_json(self):
        return dict(mode=self.mode, r=self.r, tau=self.tau, singular_values=self.sv, n_eps=len(self.eps), theta_ep=self.theta_ep)
