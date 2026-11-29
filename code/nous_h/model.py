"""NOUS-JEPA-H learned-coordinate models (R004) and the GRU world-model baseline.

NousH  (Koopman-JEPA with action-factored operators; Candidates A, B, C, D share this class)
  lifted state     Psi_t = [1, x_t, z_t, h_t]
                   x_t = standardised observation, z_t = E_theta(x_t) (Markov encoder, kz dims),
                   h_{t+1} = GRU(h_t, [x_t, e(a_t)]) (learned recurrent coordinates, kh dims; Candidate B)
  operators        Y_{t+1} = [x_{t+1}, z_{t+1}]_hat = Psi_t K_{a_t}                (Candidate A, action-factored)
                     head="param": K_a are trained parameters (Koopman-JEPA predictor)
                     head="cf"   : K_a = per-action ridge solution on a fit batch, differentiated through
                                   (LOOM's closed-form operator inside the gradient loop)
                   + R_phi([Psi_t, e(a_t)])            (resid=True, Candidate D: structural + nonlinear residual)
                   sum_j softmax(G Psi_t)_j Psi_t K_{a,j}  (local=J>1, Candidate C: gated local operators)
  rollouts         relift : z_{t+1} = E(x_hat_{t+1})        linear : z_{t+1} = (Psi_t K_a)_z  (Koopman)
  loss             L_obs(relift) + w_lin L_obs(linear) + beta ||z_hat_lin - sg(E(x))||^2 (JEPA)
                   + lam SIGReg-moment(z) + mu ||R||^2 + eta ||[1,z] D - q||^2 (law targets, optional)
                   per-window weights omega (LOOM closure defects, optional)

GRUWM  action-conditioned GRU world model: h_{t+1} = GRU(h_t,[x_t,e(a_t)]), x_hat_{t+1} = x_t + W h_{t+1} + b.

All learners see only Core episodes dict(O, A, prop). Provenance: EXTERNAL_RESEARCH_AGENT (architecture),
HUMAN_SPECIFIED_PRIOR (objective family). Learned weights are CORE_GENERATED within this independent prototype.
"""
import numpy as np
from . import ad
from .ad import V, P, concat, tanh, sigmoid, mean, square, sum_, reshape, matmul, sg


def _split(eps, frac=0.2):
    n = len(eps)
    nv = max(1, int(round(frac * n)))
    return eps[: n - nv], eps[n - nv:]


def sample_windows(eps, B, L, rng):
    """B windows of L transitions (L+1 observations) from Core episodes."""
    O, A, idx = [], [], []
    for _ in range(B):
        i = int(rng.integers(len(eps))); e = eps[i]
        T = len(e["A"]); s = int(rng.integers(0, T - L + 1))
        O.append(e["O"][s:s + L + 1]); A.append(e["A"][s:s + L]); idx.append((i, s))
    return np.array(O), np.array(A, int), idx


def all_windows(eps, L, stride, with_idx=False):
    O, A, idx = [], [], []
    for i, e in enumerate(eps):
        T = len(e["A"])
        for s in range(0, T - L + 1, stride):
            O.append(e["O"][s:s + L + 1]); A.append(e["A"][s:s + L]); idx.append((i, s))
    if with_idx:
        return np.array(O), np.array(A, int), idx
    return np.array(O), np.array(A, int)


class GRUCell:
    def __init__(self, n_in, n_h, r, pre=""):
        s = 1 / np.sqrt(n_h)
        self.p = {pre + k: P(r.uniform(-s, s, shp)) for k, shp in
                  dict(Wz=(n_in, n_h), Uz=(n_h, n_h), Wr=(n_in, n_h), Ur=(n_h, n_h), Wn=(n_in, n_h), Un=(n_h, n_h)).items()}
        self.p[pre + "bz"] = P(np.zeros(n_h)); self.p[pre + "br"] = P(np.zeros(n_h)); self.p[pre + "bn"] = P(np.zeros(n_h))
        self.pre = pre; self.n_h = n_h

    def __call__(self, h, u):
        p, q = self.p, self.pre
        z = sigmoid(u @ p[q + "Wz"] + h @ p[q + "Uz"] + p[q + "bz"])
        r = sigmoid(u @ p[q + "Wr"] + h @ p[q + "Ur"] + p[q + "br"])
        n = tanh(u @ p[q + "Wn"] + (r * h) @ p[q + "Un"] + p[q + "bn"])
        return h + z * (n - h)          # (1-z) h + z n

    def np_step(self, h, u):
        p, q = {k: v.v for k, v in self.p.items()}, self.pre
        sgm = lambda a: 0.5 * (1 + np.tanh(0.5 * a))
        z = sgm(u @ p[q + "Wz"] + h @ p[q + "Uz"] + p[q + "bz"])
        r = sgm(u @ p[q + "Wr"] + h @ p[q + "Ur"] + p[q + "br"])
        n = np.tanh(u @ p[q + "Wn"] + (r * h) @ p[q + "Un"] + p[q + "bn"])
        return h + z * (n - h)


class NousH:
    def __init__(self, d_o, m, seed, kz=8, kh=0, hid=32, head="param", resid=False, local=1, H=10, ctx=None,
                 w_lin=0.5, beta=0.5, lam=0.2, mu_res=1e-2, eta=0.0, n_proj=16, ridge=1e-3, train_modes=("relift", "linear"),
                 fixed=None, resx=True, eta_sfa=0.0):
        r = np.random.default_rng(seed)
        self.d_o, self.m, self.kz, self.kh, self.hid = d_o, m, kz, kh, hid
        self.head, self.resid, self.J, self.H = head, resid, int(local), H
        self.ctx = (10 if kh else 0) if ctx is None else ctx
        self.w_lin, self.beta, self.lam, self.mu_res, self.eta, self.ridge = w_lin, beta, lam, mu_res, eta, ridge
        self.train_modes = train_modes
        self.eta_sfa = eta_sfa                # law branch inside the shared encoder: slowness of q = [x, z] w_q
        self.resx = resx                      # x-part predicts the change x_{t+1}-x_t (ridge shrinks toward 'no change')
        self.fx = fixed                       # LiftAD of the Core's LIVE lift (F1 knowledge conditioning) or None
        self.ne = fixed.ne if fixed is not None else 0
        self.fx_scale = np.ones(self.ne)
        self.d = 1 + d_o + self.ne + kz + kh; self.q = d_o + kz
        self.zo = 1 + d_o + self.ne           # offset of z in Psi
        self.p = {}
        if kz:
            self.p.update(W1=P(r.normal(0, 1 / np.sqrt(d_o), (d_o, hid))), b1=P(r.uniform(-1, 1, hid)),
                          W2=P(r.normal(0, 1 / np.sqrt(hid), (hid, kz))), b2=P(np.zeros(kz)))
        self.gru = None
        if kh:
            self.gru = GRUCell(d_o + m, kh, r, pre="g_"); self.p.update(self.gru.p)
        if head == "param":
            K0 = np.zeros((self.d, m * self.J * self.q))
            for b in range(m):
                for j in range(self.J):
                    off = (b * self.J + j) * self.q
                    K0[1:1 + d_o, off:off + d_o] = 0.0 if resx else np.eye(d_o)
                    if kz:
                        K0[self.zo:self.zo + kz, off + d_o:off + d_o + kz] = 0.9 * np.eye(kz)
            K0 += r.normal(0, 0.01, K0.shape)
            self.p["K"] = P(K0)
        if self.J > 1:
            self.p["G"] = P(r.normal(0, 0.5, (self.d, self.J)))
        if resid:
            rh = 32
            self.p.update(R1=P(r.normal(0, 1 / np.sqrt(self.d + m), (self.d + m, rh))), rb1=P(np.zeros(rh)),
                          R2=P(np.zeros((rh, self.q))))
        if eta > 0:
            self.p["D"] = P(np.zeros((1 + kz, 1)))
        if eta_sfa > 0:
            self.p["wq"] = P(r.normal(0, 0.3, (d_o + kz, 1)))
        self.U = r.normal(0, 1 / np.sqrt(max(kz, 1)), (max(kz, 1), n_proj))
        self.mu = np.zeros(d_o); self.sd = np.ones(d_o)
        self.Kcf = None          # closed-form operators (np) after fitting, head="cf"
        self.mode = "relift"
        self.rng = np.random.default_rng(r.integers(1 << 31))
        self.hist = []
        self.steps_done = 0
        self.sg_frozen = None    # finite-difference checks: hold stop-gradient targets fixed (R003 lesson F6/M5)

    def _sgt(self, key, fn):
        if self.sg_frozen is None:
            return fn()
        if key not in self.sg_frozen:
            self.sg_frozen[key] = fn()
        return self.sg_frozen[key]

    # ------------------------------------------------------------ pieces
    def set_norm(self, eps):
        O = np.vstack([e["O"] for e in eps])
        self.mu, self.sd = O.mean(0), O.std(0) + 1e-6

    def nx(self, O):
        return (O - self.mu) / self.sd

    def enc(self, x):
        p = self.p
        return tanh(x @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]

    def lift(self, x, h, E=None):
        B = x.shape[0]
        parts = [V(np.ones((B, 1))), x]
        if self.ne:
            parts.append(E)
        z = None
        if self.kz:
            z = self.enc(x); parts.append(z)
        if self.kh:
            parts.append(h)
        return concat(parts, -1), z

    def onehot(self, a):
        return V(np.eye(self.m)[a])

    def apply_op(self, Psi, a, K):
        B = Psi.shape[0]
        oh = np.eye(self.m)[a]
        PK = reshape(Psi @ K, (B, self.m, self.J, self.q))
        Y = sum_(PK * V(oh[:, :, None, None]), axis=1)            # (B, J, q)
        if self.J > 1:
            g = ad.softmax(Psi @ self.p["G"], -1)
            Y = sum_(Y * reshape(g, (B, self.J, 1)), axis=1)
        else:
            Y = reshape(Y, (B, self.q))
        Rn = None
        if self.resid:
            u = concat([Psi, V(oh)], -1)
            Rn = tanh(u @ self.p["R1"] + self.p["rb1"]) @ self.p["R2"]
            Y = Y + Rn
        return Y, Rn

    def cf_operators(self, Psi, Yt, a):
        """Closed-form per-action ridge operators (differentiable): K_b = (X_b'X_b + rho n_b D)^-1 X_b'Y_b."""
        Dg = np.ones(self.d); Dg[0] = 0.0
        Ks = []
        for b in range(self.m):
            mk = (a == b).astype(float)[:, None]
            nb = max(mk.sum(), 1.0)
            Xm = Psi * V(mk)
            G = Xm.T @ Psi + V(np.diag(self.ridge * nb * Dg + 1e-8))
            Ks.append(ad.solve(G, Xm.T @ Yt))
        return concat(Ks, axis=1)                                   # (d, m*q)  (J = 1 for cf)

    # ------------------------------------------------------------ rollout (graph)
    def _E(self, PL):
        return ad.mul(PL[:, self.fx.extra], V(self.fx_scale)) if self.ne else None

    def rollout(self, x0, h0, A, K, mode, PL0=None):
        """From x0 (B,d_o) [V], h0, LOOM coordinates PL0 (fixed lift), roll len(A[0]) steps with actions A (B,H)."""
        B, H = A.shape
        h = h0
        PL = PL0
        Psi, _ = self.lift(x0, h, self._E(PL) if self.ne else None)
        xs, zs, Rs = [], [], []
        x_in = x0
        for j in range(H):
            a = A[:, j]
            Y, Rn = self.apply_op(Psi, a, K)
            xh = ad.add(Y[:, :self.d_o], x_in) if self.resx else Y[:, :self.d_o]
            xs.append(xh); Rs.append(Rn)
            if self.kz:
                zs.append(Y[:, self.d_o:])
            if self.kh:
                h = self.gru(h, concat([x_in, self.onehot(a)], -1))
            E = None
            if self.ne:
                PL = self.fx.step(PL, ad.add(ad.mul(xh, V(self.sd)), V(self.mu)), a)
                E = self._E(PL)
            if mode == "linear":
                parts = [V(np.ones((B, 1))), xh] + ([E] if self.ne else []) + ([Y[:, self.d_o:]] if self.kz else [])
                if self.kh:
                    parts.append(h)
                Psi = concat(parts, -1)
            else:
                Psi, _ = self.lift(xh, h, E)
            x_in = xh
        return xs, zs, Rs

    def warmup(self, X, A):
        """Teacher-forced recurrent warm-up over the context. X: (B, ctx+1, d_o) standardized (np), A: (B, ctx)."""
        B = X.shape[0]
        h = V(np.zeros((B, self.kh))) if self.kh else None
        for t in range(A.shape[1]):
            h = self.gru(h, concat([V(X[:, t]), self.onehot(A[:, t])], -1))
        return h

    def loss(self, Ow, Aw, w=None, q=None, fitb=None, PL0=None):
        """Ow: (B, ctx+H+1, d_o) raw obs windows, Aw: (B, ctx+H)."""
        X = self.nx(Ow); c = self.ctx; Hh = self.H
        B = X.shape[0]
        wv = None if w is None else V(w[:, None])
        h0 = self.warmup(X[:, :c + 1], Aw[:, :c]) if self.kh else None
        if self.head == "cf":
            K = self.cf_fit_graph(fitb)
        else:
            K = self.p["K"]
        L = V(0.0); parts = {}
        Afut = Aw[:, c:c + Hh]
        for mode in self.train_modes:
            xs, zs, Rs = self.rollout(V(X[:, c]), h0, Afut, K, mode, None if PL0 is None else V(PL0))
            err = 0.0
            for j, xh in enumerate(xs):
                d2 = square(xh - V(X[:, c + 1 + j]))
                if wv is not None:
                    d2 = d2 * wv
                err = err + mean(d2)
            err = err * (1.0 / Hh)
            wt = 1.0 if mode == "relift" else self.w_lin
            L = L + err * wt; parts[f"obs_{mode}"] = float(err.v)
            if mode == "linear" and self.kz and self.beta > 0:
                je = 0.0
                Zt = self._sgt("jepa", lambda: self.enc(V(X[:, c + 1:c + 1 + Hh].reshape(-1, self.d_o))).v.reshape(B, Hh, self.kz))
                for j, zh in enumerate(zs):
                    je = je + mean(square(zh - V(Zt[:, j])))
                je = je * (1.0 / Hh)
                L = L + je * self.beta; parts["jepa"] = float(je.v)
            if self.resid and mode == "relift":
                rr = 0.0
                for Rn in Rs:
                    rr = rr + mean(square(Rn))
                L = L + rr * (self.mu_res / Hh); parts["resid"] = float(rr.v) / Hh
        if self.kz and self.lam > 0:
            Z = self.enc(V(X[:, c:c + Hh + 1].reshape(-1, self.d_o)))
            Pz = Z @ V(self.U)
            mu_r = mean(Pz, axis=0); v_r = mean(square(Pz - mu_r), axis=0)
            sig = sum_(square(mu_r) + square(v_r - 1.0))
            L = L + sig * self.lam; parts["sigreg"] = float(sig.v); parts["min_proj_var"] = float(v_r.v.min())
        if self.eta_sfa > 0 and self.kz:
            Xs = V(X[:, c:c + Hh + 1].reshape(-1, self.d_o))
            Qs = reshape(concat([Xs, self.enc(Xs)], -1) @ self.p["wq"], (B, Hh + 1))
            dq = Qs[:, 1:] - Qs[:, :-1]
            mq = mean(Qs)
            slow = ad.div(mean(square(dq)), mean(square(Qs - mq)) + 1e-6)
            L = L + slow * self.eta_sfa; parts["slowness"] = float(slow.v)
        if self.eta > 0 and q is not None:
            Z0 = self.enc(V(X[:, c]))
            qh = concat([V(np.ones((B, 1))), Z0], -1) @ self.p["D"]
            le = mean(square(qh - V(q[:, None])))
            L = L + le * self.eta; parts["law"] = float(le.v)
        return L, parts

    # ------------------------------------------------------------ closed-form head helpers
    def _psi_np(self, X, h=None, E=None):
        B = X.shape[0]
        parts = [np.ones((B, 1)), X]
        if self.ne:
            parts.append(E)
        if self.kz:
            p = {k: v.v for k, v in self.p.items()}
            parts.append(np.tanh(X @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"])
        if self.kh:
            parts.append(h)
        return np.hstack(parts)

    def cf_fit_graph(self, fitb):
        """fitb: dict(X0, X1, A, H0, H1) standardized one-step transitions (np) from the Core's training episodes."""
        X0 = V(fitb["X0"]); X1 = V(fitb["X1"])
        parts0 = [V(np.ones((len(fitb["A"]), 1))), X0]
        if self.ne:
            parts0.append(V(fitb["E0"] * self.fx_scale))
        tg = [ad.sub(X1, X0) if self.resx else X1]
        if self.kz:
            parts0.append(self.enc(X0)); tg.append(V(self._sgt("cf_tgt", lambda: self.enc(X1).v)))
        if self.kh:
            parts0.append(V(fitb["H0"]))
        Psi = concat(parts0, -1); Yt = concat(tg, -1)
        return self.cf_operators(Psi, Yt, fitb["A"])

    def fit_batch(self, eps, n=1200):
        """One-step transitions for the closed-form head (recurrent coords filled by a numpy pass, held fixed)."""
        X0, X1, A, H0, E0 = [], [], [], [], []
        for e in eps:
            X = self.nx(e["O"])
            X0.append(X[:-1]); X1.append(X[1:]); A.append(e["A"])
            if self.kh:
                H0.append(self.np_hseq(X, e["A"])[:-1])
            if self.ne:
                E0.append(e["PsiL"][:-1][:, self.fx.extra])
        X0, X1, A = np.vstack(X0), np.vstack(X1), np.concatenate(A)
        H0 = np.vstack(H0) if self.kh else None
        E0 = np.vstack(E0) if self.ne else None
        if len(A) > n:
            sel = self.rng.choice(len(A), n, replace=False)
            X0, X1, A = X0[sel], X1[sel], A[sel]
            H0 = H0[sel] if self.kh else None
            E0 = E0[sel] if self.ne else None
        return dict(X0=X0, X1=X1, A=A, H0=H0, E0=E0)

    def np_hseq(self, X, A):
        h = np.zeros(self.kh); out = [h]
        oh = np.eye(self.m)
        for t in range(len(A)):
            h = self.gru.np_step(h[None], np.concatenate([X[t], oh[A[t]]])[None])[0]; out.append(h)
        return np.array(out)

    # ------------------------------------------------------------ training
    def train(self, eps, steps=2000, B=64, lr=3e-3, val_every=100, weights_fn=None, law_fn=None, lr_min_frac=0.1):
        """eps: Core episodes; when a fixed LOOM lift is used each episode carries "PsiL" (LIVE coordinates)."""
        tr, va = _split(eps)
        if self.steps_done == 0:
            self.set_norm(tr)
            if self.ne:
                Eall = np.vstack([e["PsiL"][:, self.fx.extra] for e in tr])
                self.fx_scale = 1.0 / (Eall.std(0) + 1e-3)
        L = self.ctx + self.H
        opt = ad.Adam(self.p, lr=lr)
        Ov, Av, iv = all_windows(va, L, 7, with_idx=True)
        PLv = np.array([va[i]["PsiL"][s0 + self.ctx] for i, s0 in iv]) if self.ne else None
        best = (np.inf, None)
        fitb = None
        for it in range(steps):
            if self.head == "cf" and (it % 25 == 0 or fitb is None):
                fitb = self.fit_batch(tr)
            Ow, Aw, idx = sample_windows(tr, B, L, self.rng)
            w = None if weights_fn is None else np.array([weights_fn(tr[i], s0) for i, s0 in idx])
            q = None if law_fn is None else law_fn(Ow[:, self.ctx])
            PL0 = np.array([tr[i]["PsiL"][s0 + self.ctx] for i, s0 in idx]) if self.ne else None
            lrt = lr * (lr_min_frac + (1 - lr_min_frac) * 0.5 * (1 + np.cos(np.pi * it / steps)))
            opt.zero()
            Lv, parts = self.loss(Ow, Aw, w, q, fitb, PL0)
            if not np.isfinite(Lv.v):
                self.hist.append(dict(it=it, event="NONFINITE")); break
            ad.backward(Lv)
            gn = opt.step(lrt)
            if (it + 1) % val_every == 0 or it == steps - 1:
                ve = self.val_error(Ov, Av, tr, PLv)
                self.hist.append(dict(it=self.steps_done + it + 1, train=float(Lv.v), val=ve, gn=float(gn), **parts))
                if ve < best[0]:
                    best = (ve, {k: v.v.copy() for k, v in self.p.items()})
        if best[1] is not None:
            for k, v in best[1].items():
                self.p[k].v = v
        self.steps_done += steps
        self.best_val = best[0]
        self.finalize(eps)
        return best[0]

    def val_error(self, Ov, Av, tr, PLv=None):
        """Validation: H-step open-loop observation error (relift, standardized), the deployed objective."""
        X = self.nx(Ov)
        Kn = self._K_np(tr)
        pred = self.np_rollout(X[:, :self.ctx + 1], Av[:, :self.ctx], Av[:, self.ctx:self.ctx + self.H], Kn, "relift", PLv)
        return float(np.mean((pred - X[:, self.ctx + 1:self.ctx + 1 + self.H]) ** 2))

    def _K_np(self, tr):
        if self.head == "cf":
            fb = self.fit_batch(tr, n=100000)
            return self.cf_fit_graph(fb).v
        return self.p["K"].v

    def finalize(self, eps):
        """Freeze closed-form operators on all own data (cf head) and choose the rollout mode among the TRAINED
        modes on own validation (P1 finding: an untrained mode can win in-distribution and lose under action shift)."""
        tr, va = _split(eps)
        L = self.ctx + 5
        Ov, Av, iv = all_windows(va, L, 3, with_idx=True)
        PLv = np.array([va[i]["PsiL"][s0 + self.ctx] for i, s0 in iv]) if self.ne else None
        X = self.nx(Ov)
        errs = {}
        Kn = self._K_np(tr)
        for md in ("relift", "linear"):
            pr = self.np_rollout(X[:, :self.ctx + 1], Av[:, :self.ctx], Av[:, self.ctx:self.ctx + 5], Kn, md, PLv)
            errs[md] = float(np.mean((pr - X[:, self.ctx + 1:self.ctx + 6]) ** 2))
        cand = [md for md in errs if md in self.train_modes]
        self.mode = min(cand, key=errs.get); self.mode_errs = errs
        if self.head == "cf":
            self.Kcf = self._K_np(eps)

    def np_op(self, Psi, a, K):
        B = len(Psi)
        p = {k: v.v for k, v in self.p.items()}
        PK = (Psi @ K).reshape(B, self.m, self.J, self.q)
        Y = PK[np.arange(B), a]                                 # (B, J, q)
        if self.J > 1:
            g = Psi @ p["G"]; g = np.exp(g - g.max(1, keepdims=True)); g /= g.sum(1, keepdims=True)
            Y = (Y * g[:, :, None]).sum(1)
        else:
            Y = Y[:, 0]
        if self.resid:
            u = np.hstack([Psi, np.eye(self.m)[a]])
            Y = Y + np.tanh(u @ p["R1"] + p["rb1"]) @ p["R2"]
        return Y

    def np_rollout(self, Xc, Ac, Af, K, mode, PL=None):
        N = len(Xc); oh = np.eye(self.m)
        h = None
        if self.kh:
            h = np.zeros((N, self.kh))
            for t in range(Ac.shape[1]):
                h = self.gru.np_step(h, np.hstack([Xc[:, t], oh[Ac[:, t]]]))
        x = Xc[:, -1]
        PLv = V(PL) if self.ne else None
        E = (PL[:, self.fx.extra] * self.fx_scale) if self.ne else None
        Psi = self._psi_np(x, h, E)
        out = np.zeros((N, Af.shape[1], self.d_o))
        for j in range(Af.shape[1]):
            a = Af[:, j]
            Y = np.clip(np.nan_to_num(self.np_op(Psi, a, K)), -1e3, 1e3)
            xh = Y[:, :self.d_o] + (x if self.resx else 0.0); out[:, j] = xh
            if self.kh:
                h = self.gru.np_step(h, np.hstack([x, oh[a]]))
            if self.ne:
                PLv = self.fx.step(PLv, V(xh * self.sd + self.mu), a)
                PLv.v = np.clip(np.nan_to_num(PLv.v), -1e4, 1e4)
                E = PLv.v[:, self.fx.extra] * self.fx_scale
            if mode == "linear":
                Psi = np.hstack([np.ones((N, 1)), xh] + ([E] if self.ne else []) + ([Y[:, self.d_o:]] if self.kz else []) + ([h] if self.kh else []))
            else:
                Psi = self._psi_np(xh, h, E)
            x = xh
        return out

    def predict(self, ev, mode=None):
        mode = self.mode if mode is None else mode
        K = self.Kcf if self.head == "cf" else self.p["K"].v
        X = self.nx(ev["ctxO"])
        PL = None
        if self.ne:   # LOOM coordinates over the context, exactly as LoomCore.predict does
            PL = np.array([self.fx.lift.eval_episode(O, A)[-1] for O, A in zip(ev["ctxO"], ev["ctxA"])])
        pr = self.np_rollout(X, ev["ctxA"], ev["futA"], K, mode, PL)
        return pr * self.sd + self.mu

    def encode_ad(self, o_raw):
        """Encoder on raw observations as graph nodes with FROZEN parameters (used when this model's block is LIVE
        knowledge inside another model's fixed lift)."""
        p = {k: V(v.v) for k, v in self.p.items()}
        x = ad.mul(ad.add(o_raw, V(-self.mu)), V(1.0 / self.sd))
        return tanh(x @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]

    def encode_np(self, O):
        X = self.nx(O)
        p = {k: v.v for k, v in self.p.items()}
        return np.tanh(X @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]

    def floats(self):
        n = sum(v.v.size for k, v in self.p.items())
        if self.head == "cf":
            n += self.d * self.m * self.q
        return int(n)

    def state(self):
        return dict(cfg=dict(d_o=self.d_o, m=self.m, kz=self.kz, kh=self.kh, hid=self.hid, head=self.head, resid=self.resid,
                             J=self.J, H=self.H, ctx=self.ctx, w_lin=self.w_lin, beta=self.beta, lam=self.lam, eta=self.eta),
                    mu=self.mu, sd=self.sd, mode=self.mode, params={k: v.v for k, v in self.p.items()},
                    Kcf=self.Kcf, steps_done=self.steps_done)


class GRUWM:
    """Action-conditioned GRU world model (B-3 gradient baseline)."""

    def __init__(self, d_o, m, seed, kh=32, H=10, ctx=10):
        r = np.random.default_rng(seed)
        self.d_o, self.m, self.kh, self.H, self.ctx = d_o, m, kh, H, ctx
        self.gru = GRUCell(d_o + m, kh, r, pre="g_")
        self.p = dict(self.gru.p)
        self.p["Wo"] = P(np.zeros((kh, d_o))); self.p["bo"] = P(np.zeros(d_o))
        self.mu = np.zeros(d_o); self.sd = np.ones(d_o)
        self.rng = np.random.default_rng(r.integers(1 << 31)); self.hist = []; self.steps_done = 0

    def set_norm(self, eps):
        O = np.vstack([e["O"] for e in eps]); self.mu, self.sd = O.mean(0), O.std(0) + 1e-6

    def loss(self, Ow, Aw):
        X = (Ow - self.mu) / self.sd; B = len(X); oh = np.eye(self.m)
        h = V(np.zeros((B, self.kh)))
        for t in range(self.ctx):
            h = self.gru(h, V(np.hstack([X[:, t], oh[Aw[:, t]]])))
        x = V(X[:, self.ctx]); err = 0.0
        for j in range(self.H):
            a = Aw[:, self.ctx + j]
            h = self.gru(h, concat([x, V(oh[a])], -1))
            x = x + h @ self.p["Wo"] + self.p["bo"]
            err = err + mean(square(x - V(X[:, self.ctx + 1 + j])))
        return err * (1.0 / self.H), {}

    def train(self, eps, steps=2000, B=64, lr=3e-3, val_every=100, lr_min_frac=0.1):
        tr, va = _split(eps)
        if self.steps_done == 0:
            self.set_norm(tr)
        L = self.ctx + self.H
        opt = ad.Adam(self.p, lr=lr)
        Ov, Av = all_windows(va, L, 7)
        best = (np.inf, None)
        for it in range(steps):
            Ow, Aw, _ = sample_windows(tr, B, L, self.rng)
            lrt = lr * (lr_min_frac + (1 - lr_min_frac) * 0.5 * (1 + np.cos(np.pi * it / steps)))
            opt.zero(); Lv, _ = self.loss(Ow, Aw)
            if not np.isfinite(Lv.v):
                self.hist.append(dict(it=it, event="NONFINITE")); break
            ad.backward(Lv); gn = opt.step(lrt)
            if (it + 1) % val_every == 0 or it == steps - 1:
                X = (Ov - self.mu) / self.sd
                pr = self.np_rollout(X[:, :self.ctx + 1], Av[:, :self.ctx], Av[:, self.ctx:])
                ve = float(np.mean((pr - X[:, self.ctx + 1:]) ** 2))
                self.hist.append(dict(it=self.steps_done + it + 1, train=float(Lv.v), val=ve, gn=float(gn)))
                if ve < best[0]:
                    best = (ve, {k: v.v.copy() for k, v in self.p.items()})
        if best[1] is not None:
            for k, v in best[1].items():
                self.p[k].v = v
        self.steps_done += steps
        return best[0]

    def np_rollout(self, Xc, Ac, Af):
        N = len(Xc); oh = np.eye(self.m); h = np.zeros((N, self.kh))
        for t in range(Ac.shape[1]):
            h = self.gru.np_step(h, np.hstack([Xc[:, t], oh[Ac[:, t]]]))
        x = Xc[:, -1]; out = np.zeros((N, Af.shape[1], self.d_o))
        Wo, bo = self.p["Wo"].v, self.p["bo"].v
        for j in range(Af.shape[1]):
            h = self.gru.np_step(h, np.hstack([x, oh[Af[:, j]]]))
            x = np.clip(x + h @ Wo + bo, -1e3, 1e3); out[:, j] = x
        return out

    def predict(self, ev):
        X = (ev["ctxO"] - self.mu) / self.sd
        return self.np_rollout(X, ev["ctxA"], ev["futA"]) * self.sd + self.mu

    def floats(self):
        return int(sum(v.v.size for v in self.p.values()))
