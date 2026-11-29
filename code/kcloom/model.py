"""KC-LOOM predictor: one lifted state, one set of per-action closed-form operators, selective knowledge use.

  Psi_t = [1, x_t, L_t, z_t, h_t]
     x_t  standardised observation (Core statistics)
     L_t  LIVE grammar knowledge coordinates (kcloom.grammar; fixed, not gradient parameters)  -- F1 conditioning
     z_t  learned Markov encoder MLP(x_t)                                                       -- R004 z
     h_t  action-factored recurrence  h_{t+1} = tanh(h_t A_{a_t} + x_{t+1} U + c_{a_t})        -- R005 new ('af')
          or GRU(h_t, [x_{t+1}, e(a_t)]) ('gru', R004 J competitor)
  readouts (closed form, per action, differentiable inside the loss; OperatorStats after training)
     full  Delta x_{t+1} = Psi_t K^full_{a_t}
     ind   Delta x_{t+1} = Psi_t[no L] K^ind_{a_t}             (independent learner inside the same model)
  loss  mean_H ||x_hat - x||^2 (relift rollout, full)  +  lam_ind * same for ind  [+ beta JEPA latent term]
  scope gate (prediction time): per rollout step, precision weighting of the two readouts by their OperatorStats
     predictive variances  w = sigmoid(alpha * log(v_ind / v_full) + beta0),   (alpha, beta0) fit by logistic
     regression on the Core's own held-out one-step errors. Outside the data support of the knowledge
     coordinates the posterior variance of K^full explodes and the gate turns knowledge off.
Provenance: EXTERNAL_RESEARCH_AGENT (architecture), HUMAN_SPECIFIED_PRIOR (objective family).
Learned weights are CORE_GENERATED within this independent prototype."""
import math, time
import numpy as np
import torch
from .grammar import Lift
from .opstats import OperatorStats, cf_solve_torch

DT = torch.float64


def _split(eps, frac=0.2):
    n = len(eps); nv = max(1, int(round(frac * n)))
    return eps[: n - nv], eps[n - nv:]


def stack_eps(eps):
    T = min(len(e["A"]) for e in eps)
    return np.stack([e["O"][:T + 1] for e in eps]), np.stack([e["A"][:T] for e in eps])


class KCModel:
    def __init__(self, d_o, m, seed, kz=8, kh=16, rec="af", hid=32, lift=None, H=10, rho=1e-3, lam_ind=None,
                 beta=0.0, warm=10):
        self.d_o, self.m, self.kz, self.kh, self.rec, self.hid, self.H, self.rho = d_o, m, kz, kh, rec, hid, H, rho
        self.lift = lift.copy() if lift is not None else Lift()
        self.lam_ind = (0.5 if self.lift.k else 0.0) if lam_ind is None else lam_ind
        self.beta, self.warm = beta, warm
        self.max_fit_eps = 24
        self.seed = seed
        g = torch.Generator().manual_seed(int(seed) % (2 ** 62))
        rn = lambda *s, sc=1.0: (torch.randn(*s, generator=g, dtype=DT) * sc).requires_grad_(True)
        self.p = {}
        if kz:
            self.p.update(W1=rn(d_o, hid, sc=1 / math.sqrt(d_o)), b1=(torch.rand(hid, generator=g, dtype=DT) * 2 - 1).requires_grad_(True),
                          W2=rn(hid, kz, sc=1 / math.sqrt(hid)), b2=torch.zeros(kz, dtype=DT, requires_grad=True))
        if kh and rec == "af":
            A0 = 0.5 * torch.eye(kh, dtype=DT)[None].repeat(m, 1, 1) + torch.randn(m, kh, kh, generator=g, dtype=DT) * (0.3 / math.sqrt(kh))
            self.p.update(A=A0.requires_grad_(True), U=rn(d_o, kh, sc=1 / math.sqrt(d_o)), c=rn(m, kh, sc=0.1))
        elif kh and rec == "afl":
            # R005 v2: leaky action-factored recurrence h' = h + alpha (tanh(h A_a + x U + c_a) - h); alpha per unit
            # spans OMEGA-RPI-like time scales (init 0.05..0.9) and is learned
            A0 = torch.randn(m, kh, kh, generator=g, dtype=DT) * (0.5 / math.sqrt(kh))
            al = torch.linspace(0.05, 0.9, kh, dtype=DT)
            self.p.update(A=A0.requires_grad_(True), U=rn(d_o, kh, sc=1 / math.sqrt(d_o)), c=rn(m, kh, sc=0.1),
                          lk=torch.log(al / (1 - al)).requires_grad_(True))
        elif kh and rec == "gru":
            s = 1 / math.sqrt(kh)
            for k, shp in dict(Wz=(d_o + m, kh), Uz=(kh, kh), Wr=(d_o + m, kh), Ur=(kh, kh), Wn=(d_o + m, kh), Un=(kh, kh)).items():
                self.p["g" + k] = ((torch.rand(*shp, generator=g, dtype=DT) * 2 - 1) * s).requires_grad_(True)
            for k in ("bz", "br", "bn"):
                self.p["g" + k] = torch.zeros(kh, dtype=DT, requires_grad=True)
        self.mu = np.zeros(d_o); self.sd = np.ones(d_o)
        self.Lmu = np.zeros(self.lift.k); self.Lsd = np.ones(self.lift.k)
        self.d = 1 + d_o + self.lift.k + kz + kh
        self.cols_ind = [i for i in range(self.d) if not (1 + d_o <= i < 1 + d_o + self.lift.k)]
        self.q = d_o + (kz if beta > 0 else 0)
        self.stats = {}; self.gate = None
        self.rng = np.random.default_rng(int(seed) % (2 ** 32))
        self.steps_done = 0; self.hist = []; self.events = []

    # ------------------------------------------------------------ pieces
    def set_norm(self, eps, keep_x=False):
        if not keep_x:
            O = np.vstack([e["O"] for e in eps]); self.mu, self.sd = O.mean(0), O.std(0) + 1e-6
        if self.lift.k:
            Xs, As = stack_eps(eps)
            Lv = self.lift.episodes((Xs - self.mu) / self.sd, As).reshape(-1, self.lift.k)
            self.Lmu, self.Lsd = Lv.mean(0), Lv.std(0) + 1e-3

    def enc(self, x):
        p = self.p
        return torch.tanh(x @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]

    def step_h(self, h, x_new, a):
        p = self.p
        if self.rec == "af":
            return torch.tanh(torch.einsum("bi,bij->bj", h, p["A"][a]) + x_new @ p["U"] + p["c"][a])
        if self.rec == "afl":
            n = torch.tanh(torch.einsum("bi,bij->bj", h, p["A"][a]) + x_new @ p["U"] + p["c"][a])
            return h + torch.sigmoid(p["lk"]) * (n - h)
        oh = torch.nn.functional.one_hot(a, self.m).to(DT)
        u = torch.cat([x_new, oh], 1)
        z = torch.sigmoid(u @ p["gWz"] + h @ p["gUz"] + p["gbz"])
        r = torch.sigmoid(u @ p["gWr"] + h @ p["gUr"] + p["gbr"])
        n = torch.tanh(u @ p["gWn"] + (r * h) @ p["gUn"] + p["gbn"])
        return h + z * (n - h)

    def psi(self, x, S, h):
        B = x.shape[0]
        parts = [torch.ones(B, 1, dtype=DT), x]
        if self.lift.k:
            parts.append((self.lift.values(x, S) - torch.as_tensor(self.Lmu)) / torch.as_tensor(self.Lsd))
        if self.kz:
            parts.append(self.enc(x))
        if self.kh:
            parts.append(h)
        return torch.cat(parts, 1)

    def teacher(self, X, A):
        """X (N,T+1,d_o) tensor standardised, A (N,T) long -> Psi (N,T+1,d), h (N,T+1,kh), S (N,T+1,nS)."""
        N, T1, _ = X.shape
        h = torch.zeros(N, self.kh, dtype=DT); S = self.lift.init_state(N)
        Ps, Hs, Ss = [self.psi(X[:, 0], S, h)], [h], [S]
        for t in range(T1 - 1):
            if self.kh:
                h = self.step_h(h, X[:, t + 1], A[:, t])
            S = self.lift.advance(S, X[:, t + 1], A[:, t])
            Ps.append(self.psi(X[:, t + 1], S, h)); Hs.append(h); Ss.append(S)
        return torch.stack(Ps, 1), torch.stack(Hs, 1), torch.stack(Ss, 1)

    def targets(self, X, T):
        Y = X[:, 1:T + 1] - X[:, :T]
        if self.beta > 0:
            with torch.no_grad():
                Z1 = self.enc(X[:, 1:T + 1].reshape(-1, self.d_o)).reshape(X.shape[0], T, self.kz)
            Y = torch.cat([Y, Z1], -1)
        return Y

    def rollout(self, x, S, h, futA, K, cols, gate=None, Kind=None):
        """Relift rollout. futA (B,Hh) long. K (m,len(cols),q). Returns x_hat (B,Hh,d_o), latent preds list."""
        xs, zs, ws = [], [], []
        for j in range(futA.shape[1]):
            a = futA[:, j]
            P = self.psi(x, S, h)
            if gate == "bma":
                dx, w = self._bma_step(P, a); ws.append(w); out = dx
            else:
                out = torch.einsum("bd,bdq->bq", P[:, cols], K[a])
                dx = out[:, :self.d_o]
            if gate is not None and gate != "bma":
                oi = torch.einsum("bd,bdq->bq", P[:, self.cols_ind], Kind[a])[:, :self.d_o]
                w = gate(P.detach().numpy(), a.numpy())
                ws.append(w)
                w = torch.as_tensor(w)[:, None]
                dx = w * dx + (1 - w) * oi
            xn = torch.clamp(x + dx, -50, 50)
            if self.beta > 0:
                zs.append(out[:, self.d_o:])
            if self.kh:
                h = self.step_h(h, xn, a)
            S = self.lift.advance(S, xn, a)
            xs.append(xn); x = xn
        return torch.stack(xs, 1), zs, ws

    # ------------------------------------------------------------ loss
    def loss(self, X, A, idx_i, idx_s, fit_T=None):
        T = A.shape[1]
        if X.shape[0] > self.max_fit_eps:          # bounded closed-form fit batch (cost independent of data size)
            sel = torch.as_tensor(self.rng.choice(X.shape[0], self.max_fit_eps, replace=False))
            X, A = X[sel], A[sel]
            idx_i = torch.as_tensor(self.rng.integers(self.max_fit_eps, size=len(idx_i)))
        Ps, Hs, Ss = self.teacher(X, A)
        Y = self.targets(X, T)
        Pf = Ps[:, :T].reshape(-1, self.d); Yf = Y.reshape(-1, self.q); Af = A.reshape(-1)
        Kf = cf_solve_torch(Pf, Yf, Af, self.m, self.rho)
        x0 = X[idx_i, idx_s]; S0 = Ss[idx_i, idx_s]; h0 = Hs[idx_i, idx_s]
        fut = torch.stack([A[idx_i, idx_s + j] for j in range(self.H)], 1)
        tgt = torch.stack([X[idx_i, idx_s + 1 + j] for j in range(self.H)], 1)
        xh, zs, _ = self.rollout(x0, S0, h0, fut, Kf, list(range(self.d)))
        L = ((xh - tgt) ** 2).mean(); parts = dict(obs=float(L.detach()))
        if self.beta > 0:
            with torch.no_grad():
                Zt = self.enc(tgt.reshape(-1, self.d_o)).reshape(len(idx_i), self.H, self.kz)
            je = sum(((z - Zt[:, j]) ** 2).mean() for j, z in enumerate(zs)) / self.H
            L = L + self.beta * je; parts["jepa"] = float(je.detach())
        if self.lam_ind > 0:
            Ki = cf_solve_torch(Pf[:, self.cols_ind], Yf, Af, self.m, self.rho)
            xi, _, _ = self.rollout(x0, S0, h0, fut, Ki, self.cols_ind)
            Li = ((xi - tgt) ** 2).mean()
            L = L + self.lam_ind * Li; parts["obs_ind"] = float(Li.detach())
        if self.kz:
            with torch.no_grad():
                zsd = self.enc(X[:, :T].reshape(-1, self.d_o)).std(0)
            parts["min_z_sd"] = float(zsd.min())
        return L, parts

    def _windows(self, n_eps, T, B):
        lo = self.warm; hi = T - self.H
        i = self.rng.integers(n_eps, size=B); s = self.rng.integers(lo, hi + 1, size=B)
        return torch.as_tensor(i), torch.as_tensor(s)

    # ------------------------------------------------------------ training
    def train(self, eps, steps=1500, B=64, lr=3e-3, val_every=100, patience=600, lr_min_frac=0.1):
        tr, va = _split(eps)
        if self.steps_done == 0:
            self.set_norm(tr)
        params = [v for v in self.p.values()]
        info = dict(steps_requested=steps, events=[])
        if not params:
            self.finalize(eps); info.update(steps_used=0); return info
        Xtr, Atr = stack_eps(tr); Xva, Ava = stack_eps(va)
        Xt = torch.as_tensor((Xtr - self.mu) / self.sd, dtype=DT); At = torch.as_tensor(Atr)
        Xv = torch.as_tensor((Xva - self.mu) / self.sd, dtype=DT); Av = torch.as_tensor(Ava)
        T = At.shape[1]
        opt = torch.optim.Adam(params, lr=lr)
        best = (self.val_error(Xt, At, Xv, Av), {k: v.detach().clone() for k, v in self.p.items()}, 0)
        last_imp = 0; it = 0
        for it in range(steps):
            lrt = lr * (lr_min_frac + (1 - lr_min_frac) * 0.5 * (1 + math.cos(math.pi * it / steps)))
            for gp in opt.param_groups:
                gp["lr"] = lrt
            ii, ss = self._windows(len(tr), T, B)
            opt.zero_grad()
            L, parts = self.loss(Xt, At, ii, ss)
            if not torch.isfinite(L):
                info["events"].append(dict(it=it, event="NONFINITE")); break
            L.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            if (it + 1) % val_every == 0 or it == steps - 1:
                ve = self.val_error(Xt, At, Xv, Av)
                rec = dict(it=self.steps_done + it + 1, train=float(L.detach()), val=ve, **parts)
                self.hist.append(rec)
                if parts.get("min_z_sd", 1.0) < 0.05:
                    info["events"].append(dict(it=it, event="LATENT_COLLAPSE", min_z_sd=parts["min_z_sd"]))
                if ve < best[0] - 1e-9:
                    best = (ve, {k: v.detach().clone() for k, v in self.p.items()}, it + 1); last_imp = it
                elif it - last_imp >= patience:
                    info["events"].append(dict(it=it, event="EARLY_STOP")); break
        with torch.no_grad():
            for k, v in best[1].items():
                self.p[k].copy_(v)
        used = it + 1
        self.steps_done += used
        info.update(steps_used=used, best_val=best[0], best_it=best[2])
        self.finalize(eps)
        return info

    def val_error(self, Xt, At, Xv, Av):
        with torch.no_grad():
            T = At.shape[1]
            Ps, _, _ = self.teacher(Xt, At)
            Y = self.targets(Xt, T)
            K = cf_solve_torch(Ps[:, :T].reshape(-1, self.d), Y.reshape(-1, self.q), At.reshape(-1), self.m, self.rho)
            Pv, Hv, Sv = self.teacher(Xv, Av)
            Tv = Av.shape[1]
            s = torch.arange(self.warm, Tv - self.H + 1, 3)
            i = torch.arange(Xv.shape[0])
            ii = i.repeat_interleave(len(s)); ss = s.repeat(len(i))
            fut = torch.stack([Av[ii, ss + j] for j in range(self.H)], 1)
            tgt = torch.stack([Xv[ii, ss + 1 + j] for j in range(self.H)], 1)
            xh, _, _ = self.rollout(Xv[ii, ss], Sv[ii, ss], Hv[ii, ss], fut, K, list(range(self.d)))
            return float(((xh - tgt) ** 2).mean())

    # ------------------------------------------------------------ closed-form finalisation and scope
    def _psi_y_a(self, eps):
        with torch.no_grad():
            Xs, As = stack_eps(eps)
            X = torch.as_tensor((Xs - self.mu) / self.sd, dtype=DT); A = torch.as_tensor(As)
            T = A.shape[1]
            Ps, _, _ = self.teacher(X, A)
            Y = self.targets(X, T)
            return Ps[:, :T].reshape(-1, self.d).numpy(), Y.reshape(-1, self.q).numpy(), A.reshape(-1).numpy()

    def finalize(self, eps):
        """OperatorStats on all own data for both readouts; scope gate fitted on held-out own data."""
        P, Y, A = self._psi_y_a(eps)
        self.stats = {}
        for name, cols in (("full", list(range(self.d))), ("ind", self.cols_ind)):
            st = OperatorStats(len(cols), self.q, self.m, prior_prec=self.rho)
            st.update(P[:, cols], Y, A)
            self.stats[name] = st
        self.K = {k: torch.as_tensor(v.K_scaled(self.rho)) for k, v in self.stats.items()}
        self.gate = None
        if self.lift.k:
            self.fit_gate(eps)
        self._fit_experts(P, Y, A)
        self._select_expert(eps)

    def _select_expert(self, eps):
        """R005 v2 'sel': ledger choice among closed-form experts at the USE horizon. Experts are refit on the
        Core's training split; per held-out episode H-step relift errors give paired credits
        d_e = log(err_full / err_k); an alternative replaces the incumbent 'full' only when the ledger makes it
        LIVE (CI lower bound > delta). No per-step switching (P1: per-step mixing diverged on pend@80)."""
        from .ledger import Ledger, Item, LIVE, CERTIFIED
        self.selected = "full"; self.sel_log = {}
        names = [n for n in self.expert_cols() if n != "full"]
        if not names:
            return
        tr, va = _split(eps)
        Pt, Yt, At = self._psi_y_a(tr)
        with torch.no_grad():
            Xs, As = stack_eps(va)
            X = torch.as_tensor((Xs - self.mu) / self.sd, dtype=DT); A_ = torch.as_tensor(As)
            Ps, Hs, Ss = self.teacher(X, A_)
            Tv = A_.shape[1]; s = torch.arange(self.warm, Tv - self.H + 1, 3)
            errs = {}
            for nm, cols in self.expert_cols().items():
                st = OperatorStats(len(cols), self.q, self.m, prior_prec=self.rho); st.update(Pt[:, cols], Yt, At)
                K = torch.as_tensor(st.K_scaled(self.rho))
                e = []
                for i in range(X.shape[0]):
                    ii = torch.full((len(s),), i)
                    fut = torch.stack([A_[ii, s + j] for j in range(self.H)], 1)
                    tgt = torch.stack([X[ii, s + 1 + j] for j in range(self.H)], 1)
                    xh, _, _ = self.rollout(X[ii, s], Ss[ii, s], Hs[ii, s], fut, K, cols)
                    e.append(float(torch.clamp((xh - tgt) ** 2, max=1e6).mean()))
                errs[nm] = np.array(e)
        led = Ledger(n_min=3); best = None
        for nm in names:
            it = Item("expert", nm, None, len(tr))
            st_ = led.judge(it, np.log((errs["full"] + 1e-12) / (errs[nm] + 1e-12)), len(eps))
            self.sel_log[nm] = dict(state=st_, credit=it.evals[-1])
            if st_ in (LIVE, CERTIFIED) and (best is None or it.evals[-1]["mean"] > self.sel_log[best]["credit"]["mean"]):
                best = nm
        if best is not None:
            self.selected = best

    # ------------------------------------------------------------ R005 v2: evidence-weighted experts
    def expert_cols(self):
        E = {"full": list(range(self.d))}
        if self.lift.k:
            E["ind"] = self.cols_ind
            if self.kz or self.kh:
                E["cf"] = list(range(1 + self.d_o + self.lift.k))       # knowledge-only closed-form system
        elif self.kz or self.kh:
            E["lin"] = list(range(1 + self.d_o))                         # no-knowledge, no-learned baseline
        return E

    def _fit_experts(self, P, Y, A):
        """Per expert and action: posterior (prior precision rho*n_a, i.e. the ridge used for K), noise s2,
        log evidence (Gaussian, known s2). Model weights pi_k(a) ~ exp(logZ_k(a)) (ASTRA A-3 NIG BMA)."""
        self.experts = {}
        for name, cols in self.expert_cols().items():
            X = P[:, cols]; Yd = Y[:, :self.d_o]
            per = []
            for b in range(self.m):
                k = A == b; n = max(k.sum(), 1)
                Xb, Yb = X[k], Yd[k]
                r = np.full(len(cols), self.rho * n); r[0] = 1e-8
                G = Xb.T @ Xb + np.diag(r); Ginv = np.linalg.inv(G)
                Kb = Ginv @ (Xb.T @ Yb)
                res = Yb - Xb @ Kb
                s2 = (res ** 2).sum(0) + (Kb * (r[:, None] * Kb)).sum(0)
                s2 = np.maximum(s2 / n, 1e-10)
                _, ldG = np.linalg.slogdet(G); ldR = np.log(r).sum()
                logZ = float(np.sum(-0.5 * n * np.log(2 * np.pi * s2) - 0.5 * n - 0.5 * (ldG - ldR)))
                per.append(dict(K=Kb, Ginv=Ginv, s2=s2, logZ=logZ, n=int(k.sum())))
            self.experts[name] = per
        names = list(self.experts)
        self.pi = np.zeros((self.m, len(names)))
        for b in range(self.m):
            z = np.array([self.experts[nm][b]["logZ"] for nm in names]); z = z - z.max()
            self.pi[b] = np.exp(z) / np.exp(z).sum()
        self.expert_names = names

    def _bma_step(self, P, a):
        """Per-sample weights w_k = pi_k(a) / v_k(psi, a) (normalised) and combined increment."""
        Pn = P.numpy(); an = a.numpy(); B = len(Pn)
        dxs, ws = [], []
        for j, nm in enumerate(self.expert_names):
            cols = self.expert_cols()[nm]
            dx = np.zeros((B, self.d_o)); v = np.zeros(B)
            for b in np.unique(an):
                k = an == b; e = self.experts[nm][b]; X = Pn[k][:, cols]
                dx[k] = X @ e["K"]
                v[k] = e["s2"].sum() * (1 + np.einsum("nd,de,ne->n", X, e["Ginv"], X))
            dxs.append(dx); ws.append(self.pi[an, j] / np.maximum(v, 1e-12))
        W = np.stack(ws, 1); W = W / W.sum(1, keepdims=True)
        dx = sum(W[:, [j]] * dxs[j] for j in range(len(dxs)))
        return torch.as_tensor(dx), W

    def fit_gate(self, eps):
        """Scope learning from the Core's own held-out experience (no evaluator data)."""
        tr, va = _split(eps)
        Pt, Yt, At = self._psi_y_a(tr)
        Pv, Yv, Av = self._psi_y_a(va)
        sf = OperatorStats(self.d, self.q, self.m, prior_prec=self.rho); sf.update(Pt, Yt, At)
        si = OperatorStats(len(self.cols_ind), self.q, self.m, prior_prec=self.rho); si.update(Pt[:, self.cols_ind], Yt, At)
        Kf, Ki = sf.K_scaled(self.rho), si.K_scaled(self.rho)
        ef = ((np.einsum("nd,ndq->nq", Pv, Kf[Av]) - Yv)[:, :self.d_o] ** 2).sum(1)
        ei = ((np.einsum("nd,ndq->nq", Pv[:, self.cols_ind], Ki[Av]) - Yv)[:, :self.d_o] ** 2).sum(1)
        f = self._gate_feature(Pv, Av, sf, si)
        y = (ef < ei).astype(float)
        # weighted logistic (weights = |error difference|): the gate is judged by consequence, not by counts
        wts = np.abs(ef - ei) + 1e-12; wts = wts / wts.mean()
        X = np.c_[np.ones_like(f), f]
        theta = np.zeros(2)
        for _ in range(50):
            pr = 1 / (1 + np.exp(-X @ theta))
            g = X.T @ (wts * (pr - y)) + 1e-3 * theta
            Hm = (X * (wts * pr * (1 - pr))[:, None]).T @ X + 1e-3 * np.eye(2)
            theta = theta - np.linalg.solve(Hm, g)
        theta[1] = max(theta[1], 0.0)        # monotone: more relative knowledge uncertainty never raises trust
        self.gate = dict(theta=theta.tolist(), n=int(len(y)), frac_full_better=float(y.mean()),
                         gain_val=float(np.log(ei.mean() / ef.mean())))
        self._gate_stats = (self.stats["full"], self.stats["ind"])

    def _gate_feature(self, P, A, sf, si):
        """log(v_ind / v_full): relative predictive variance of the two readouts (OperatorStats posterior)."""
        vf = np.zeros(len(P)); vi = np.zeros(len(P))
        for b in range(self.m):
            k = A == b
            if k.any():
                vf[k] = sf.pred_var(P[k], b)[:, :self.d_o].sum(1)
                vi[k] = si.pred_var(P[k][:, self.cols_ind], b)[:, :self.d_o].sum(1)
        return np.log(vi + 1e-12) - np.log(vf + 1e-12)

    def gate_fn(self, P, a):
        sf, si = self._gate_stats
        f = self._gate_feature(P, a, sf, si)
        th = self.gate["theta"]
        return 1 / (1 + np.exp(-(th[0] + th[1] * f)))

    # ------------------------------------------------------------ prediction
    def predict(self, ev, mode="gated", return_w=False):
        with torch.no_grad():
            X = torch.as_tensor((ev["ctxO"] - self.mu) / self.sd, dtype=DT); A = torch.as_tensor(ev["ctxA"])
            Ps, Hs, Ss = self.teacher(X, A)
            fut = torch.as_tensor(ev["futA"])
            x0, h0, S0 = X[:, -1], Hs[:, -1], Ss[:, -1]
            if mode == "sel":
                nm = getattr(self, "selected", "full")
                if nm == "full":
                    xh, _, ws = self.rollout(x0, S0, h0, fut, self.K["full"], list(range(self.d)))
                else:
                    cols = self.expert_cols()[nm]
                    Ks = torch.as_tensor(np.stack([e["K"] for e in self.experts[nm]]))
                    xh, _, ws = self.rollout(x0, S0, h0, fut, Ks, cols)
            elif mode == "bma":
                xh, _, ws = self.rollout(x0, S0, h0, fut, None, None, gate="bma")
            elif mode == "cf":
                cols = self.expert_cols().get("cf") or list(range(1 + self.d_o + self.lift.k))
                Kc = torch.as_tensor(np.stack([e["K"] for e in self.experts["cf"]])) if "cf" in self.experts else None
                xh, _, ws = self.rollout(x0, S0, h0, fut, Kc, cols)
            elif mode == "ind" or (mode == "gated" and self.gate is None and self.lift.k):
                xh, _, ws = self.rollout(x0, S0, h0, fut, self.K["ind"], self.cols_ind)
            elif mode == "gated" and self.gate is not None:
                xh, _, ws = self.rollout(x0, S0, h0, fut, self.K["full"], list(range(self.d)), gate=self.gate_fn, Kind=self.K["ind"])
            else:
                xh, _, ws = self.rollout(x0, S0, h0, fut, self.K["full"], list(range(self.d)))
            out = xh.numpy() * self.sd + self.mu
            if return_w:
                return out, (np.stack(ws, 1) if ws else None)
            return out

    def one_step_errors(self, eps, mode="full"):
        """Core-side per-episode one-step squared errors (for ledger credit / deficit detection)."""
        P, Y, A = self._psi_y_a(eps)
        K = self.K["full"].numpy() if mode == "full" else self.K["ind"].numpy()
        Pc = P if mode == "full" else P[:, self.cols_ind]
        return ((np.einsum("nd,ndq->nq", Pc, K[A]) - Y)[:, :self.d_o] ** 2).sum(1)

    def n_params(self):
        return int(sum(v.numel() for v in self.p.values()) + self.m * self.d * self.q)

    def state(self):
        return dict(cfg=dict(d_o=self.d_o, m=self.m, kz=self.kz, kh=self.kh, rec=self.rec, hid=self.hid, H=self.H,
                             rho=self.rho, lam_ind=self.lam_ind, beta=self.beta, lift=self.lift.to_json()),
                    mu=self.mu, sd=self.sd, Lmu=self.Lmu, Lsd=self.Lsd,
                    params={k: v.detach().numpy() for k, v in self.p.items()}, gate=self.gate, steps_done=self.steps_done)

    def load_params(self, params, strict_shapes=True):
        """Weight reuse (warm start) from another model's params with matching shapes."""
        n = 0
        with torch.no_grad():
            for k, v in params.items():
                if k in self.p and tuple(self.p[k].shape) == tuple(np.shape(v)):
                    self.p[k].copy_(torch.as_tensor(np.asarray(v))); n += 1
        return n
