"""Latent-mode hypotheses formed from the Core's own experience (R006 §9).

SwitchingLinear: K hidden modes with sticky Markov dynamics; in mode k under action a the increment is linear in
phi_t = [1, x_t] (standardised):  dx_{t+1} = phi_t W[k, a] + e,  e ~ N(0, diag s2[k]).
Fitted by EM (forward-backward on the Core's episodes, closed-form M-step with ridge). Several restarts; the best
log-likelihood wins. The number of modes K is not given: candidates K in {1, 2, 3} are compared on the Core's own
held-out episodes by FILTERED one-step predictive log-likelihood (no evaluator data). A K > 1 model is a
CORE_GENERATED hypothesis 'there is an unobserved state that changes what actions do'.

Uses
  * expert in the prequential pool (step interface: state = belief over modes; rollouts propagate the belief by
    the transition matrix only — predicted observations are not evidence)
  * HCD state questions: per-mode predicted trajectories of a plan and the current belief give the information a
    plan would reveal about the mode (hcd.inquiry).
Not ASTRA K2 (its code was not available; independent implementation, provenance EXTERNAL_RESEARCH_AGENT)."""
import numpy as np


def _phi(X):
    return np.concatenate([np.ones(X.shape[:-1] + (1,)), X], -1)


class SwitchingLinear:
    kind = "latent_mode"

    def __init__(self, name, d_o, m, K, mu, sd, seed=0, ridge=1e-2, p_stay=0.95):
        self.name, self.d_o, self.m, self.K, self.mu, self.sd = name, d_o, m, K, np.asarray(mu), np.asarray(sd)
        self.ridge = ridge; self.rng = np.random.default_rng(seed)
        self.W = np.zeros((K, m, 1 + d_o, d_o)); self.s2 = np.ones((K, d_o)) * 0.1
        self.Tm = np.full((K, K), (1 - p_stay) / max(K - 1, 1)); np.fill_diagonal(self.Tm, p_stay if K > 1 else 1.0)
        self.pi0 = np.full(K, 1.0 / K); self.loglik = -np.inf; self.n_eps = 0; self.fit_log = []

    # ------------------------------------------------------------ data
    def _xy(self, ep):
        X = (np.asarray(ep["O"]) - self.mu) / self.sd
        return _phi(X[:-1]), X[1:] - X[:-1], np.asarray(ep["A"], int)

    def _emis(self, P, Y, A):
        """log N(y_t | phi_t W[k, a_t], s2[k]) for all k -> (T, K)"""
        L = np.zeros((len(A), self.K))
        for k in range(self.K):
            mu = np.einsum("td,tdq->tq", P, self.W[k][A])
            L[:, k] = -0.5 * (((Y - mu) ** 2) / self.s2[k] + np.log(2 * np.pi * self.s2[k])).sum(1)
        return L

    def _fb(self, L):
        T = len(L); K = self.K; lT = np.log(self.Tm + 1e-300)
        la = np.zeros((T, K)); lb = np.zeros((T, K))
        la[0] = np.log(self.pi0) + L[0]
        for t in range(1, T):
            la[t] = L[t] + _lse(la[t - 1][:, None] + lT, 0)
        for t in range(T - 2, -1, -1):
            lb[t] = _lse(lT + (L[t + 1] + lb[t + 1])[None, :], 1)
        ll = _lse(la[-1], 0)
        g = la + lb; g = np.exp(g - g.max(1, keepdims=True)); g /= g.sum(1, keepdims=True)
        xi = np.zeros((K, K))
        for t in range(T - 1):
            z = la[t][:, None] + lT + (L[t + 1] + lb[t + 1])[None, :]
            z = np.exp(z - z.max()); xi += z / z.sum()
        return g, xi, ll

    # ------------------------------------------------------------ fitting
    def fit(self, eps, iters=40, restarts=3):
        data = [self._xy(e) for e in eps]
        best = None
        for r in range(restarts):
            self._init_params(data, r)
            prev = -np.inf
            for it in range(iters):
                G, XI, LL = [], np.zeros((self.K, self.K)), 0.0
                for P, Y, A in data:
                    g, xi, ll = self._fb(self._emis(P, Y, A)); G.append(g); XI += xi; LL += ll
                self._mstep(data, G, XI)
                if LL - prev < 1e-4 * abs(LL):
                    break
                prev = LL
            if best is None or LL > best[0]:
                best = (LL, self.W.copy(), self.s2.copy(), self.Tm.copy(), self.pi0.copy())
        self.loglik, self.W, self.s2, self.Tm, self.pi0 = best
        self.n_eps = len(eps); self.fit_log.append(dict(n_eps=len(eps), loglik=float(self.loglik)))
        return self

    def _init_params(self, data, r):
        P = np.vstack([d[0] for d in data]); Y = np.vstack([d[1] for d in data]); A = np.concatenate([d[2] for d in data])
        # responsibilities from a random split of single-model residual sign/magnitude (restart-dependent)
        W1 = self._wls(P, Y, A, np.ones(len(A)))
        R = Y - np.einsum("td,tdq->tq", P, W1[A])
        proj = R @ self.rng.normal(size=self.d_o) + 0.1 * r * self.rng.normal(size=len(R))
        qs = np.quantile(proj, np.linspace(0, 1, self.K + 1)[1:-1]) if self.K > 1 else []
        lab = np.searchsorted(qs, proj)
        for k in range(self.K):
            wk = (lab == k).astype(float) + 1e-3
            self.W[k] = self._wls(P, Y, A, wk)
            res = Y - np.einsum("td,tdq->tq", P, self.W[k][A])
            self.s2[k] = np.maximum((wk[:, None] * res ** 2).sum(0) / wk.sum(), 1e-4)

    def _wls(self, P, Y, A, w):
        W = np.zeros((self.m, P.shape[1], self.d_o))
        for b in range(self.m):
            k = A == b
            Pw = P[k] * w[k][:, None]
            G = Pw.T @ P[k] + self.ridge * np.eye(P.shape[1]); W[b] = np.linalg.solve(G, Pw.T @ Y[k])
        return W

    def _mstep(self, data, G, XI):
        P = np.vstack([d[0] for d in data]); Y = np.vstack([d[1] for d in data]); A = np.concatenate([d[2] for d in data])
        Gm = np.vstack(G)
        for k in range(self.K):
            self.W[k] = self._wls(P, Y, A, Gm[:, k] + 1e-6)
            res = Y - np.einsum("td,tdq->tq", P, self.W[k][A])
            self.s2[k] = np.maximum((Gm[:, k:k + 1] * res ** 2).sum(0) / (Gm[:, k].sum() + 1e-9), 1e-5)
        if self.K > 1:
            T = XI + 1.0 * np.eye(self.K) + 0.1; self.Tm = T / T.sum(1, keepdims=True)
        self.pi0 = np.vstack([g[0] for g in G]).mean(0) + 1e-3; self.pi0 /= self.pi0.sum()

    # ------------------------------------------------------------ filtering
    def filter(self, ep):
        """Filtered beliefs b_t (T+1, K) and one-step predictive log-likelihoods (T,)."""
        P, Y, A = self._xy(ep)
        b = self.pi0.copy(); B = [b]; lls = []
        L = self._emis(P, Y, A)
        for t in range(len(A)):
            pr = b @ self.Tm
            z = np.log(pr + 1e-300) + L[t]; ll = _lse(z, 0); lls.append(ll)
            b = np.exp(z - ll); B.append(b)
        return np.array(B), np.array(lls)

    def heldout_ll(self, eps):
        return float(np.mean(np.concatenate([self.filter(e)[1] for e in eps])))

    # ------------------------------------------------------------ step interface (hcd.experts)
    def ready(self):
        return np.isfinite(self.loglik)

    def update(self, O, A):
        pass

    def rebuild(self, eps):
        pass

    def start(self, ctxO, ctxA):
        B = []
        for O, A in zip(np.asarray(ctxO), np.asarray(ctxA)):
            B.append(self.filter(dict(O=O, A=A))[0][-1])
        return dict(b=np.array(B))

    def incr(self, state, x, a):
        xs = (x - self.mu) / self.sd; ph = _phi(xs); b = state["b"] @ self.Tm
        mu = np.einsum("nd,nkdq->nkq", ph, self.W[:, a].transpose(1, 0, 2, 3))      # (N, K, d_o)
        return np.einsum("nk,nkq->nq", b, mu) * self.sd, dict(b=b, mu=mu)

    def advance(self, state, aux, x, xn, a):
        return dict(b=aux["b"])

    def pred_var(self, state, x, a, aux=None):
        b = state["b"] @ self.Tm
        return (b @ self.s2).sum(1) * (self.sd ** 2).mean()

    def filter_step(self, state, x, xn, a):
        """Teacher-forced belief update with an OBSERVED transition x -> xn under action a; returns (state, loglik)."""
        xs = (np.asarray(x) - self.mu) / self.sd; xns = (np.asarray(xn) - self.mu) / self.sd
        P = _phi(xs); Y = xns - xs; out_b, lls = [], []
        for i in range(len(P)):
            L = self._emis(P[i:i + 1], Y[i:i + 1], np.asarray(a)[i:i + 1])[0]
            pr = state["b"][i] @ self.Tm; z = np.log(pr + 1e-300) + L; ll = _lse(z, 0)
            out_b.append(np.exp(z - ll)); lls.append(ll)
        return dict(b=np.array(out_b)), np.array(lls)

    def mode_traj(self, x0, b0, plan):
        """Per-mode predicted raw trajectories for one start (x0 (d_o,), plan list) assuming the mode persists."""
        out = np.zeros((self.K, len(plan), self.d_o)); x = np.tile((x0 - self.mu) / self.sd, (self.K, 1))
        for j, a in enumerate(plan):
            x = x + np.einsum("kd,kdq->kq", _phi(x), self.W[:, a]); out[:, j] = x * self.sd + self.mu
        return out

    def to_json(self):
        return dict(name=self.name, kind=self.kind, K=self.K, loglik=float(self.loglik), Tm=self.Tm.tolist(), s2=self.s2.tolist(),
                    fit_log=self.fit_log)


def _lse(z, ax):
    mx = np.max(z, ax, keepdims=True)
    return np.squeeze(mx, ax) + np.log(np.exp(z - mx).sum(ax))


def select_modes(eps, d_o, m, mu, sd, seed, Ks=(1, 2, 3), frac=0.25, min_gain=0.02):
    """Fit K = 1..3 on the Core's earlier episodes, compare filtered predictive log-likelihood on its latest
    episodes; the winner is refitted on all episodes. Returns (model, report). CORE_GENERATED decision."""
    nv = max(1, int(round(frac * len(eps)))); tr, va = eps[:-nv], eps[-nv:]
    rep = {}
    for K in Ks:
        sm = SwitchingLinear(f"MODE{K}", d_o, m, K, mu, sd, seed=seed + K).fit(tr)
        rep[K] = sm.heldout_ll(va)
    Kbest = max(rep, key=rep.get)
    if Kbest > 1 and rep[Kbest] - rep[1] < min_gain:
        Kbest = 1
    sm = SwitchingLinear(f"MODE{Kbest}", d_o, m, Kbest, mu, sd, seed=seed + Kbest).fit(eps)
    return sm, dict(heldout_ll={int(k): float(v) for k, v in rep.items()}, K=int(Kbest), n_eps=len(eps))
