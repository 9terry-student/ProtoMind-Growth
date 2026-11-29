"""Competing learners for H-L1 (same experience; closed-form training only, per G-A).

- WindowRidge : strong direct linear learner on an observation window, per-action readout
- RFF         : nonlinear direct learner (random Fourier features of the window + linear), per-action readout
- ESN         : recurrent nonlinear world model (echo-state reservoir, action-conditioned input, ridge readout,
                closed-loop rollout). Stands in for the GRU/LSTM competitor named in R002-04 because G-A excludes
                gradient training; a gradient-trained GRU is deferred to G-B.
All hyperparameters are chosen by 5-step validation on the learner's own data (80/20 episode split).
Provenance: EXTERNAL_RESEARCH_AGENT (HUMAN_SPECIFIED competitors).
"""
import numpy as np
from .core import fit_ops


def _windows(O, h):
    T1 = len(O)
    pad = np.vstack([np.repeat(O[:1], h - 1, 0), O])
    return np.hstack([pad[h - 1 - j: h - 1 - j + T1] for j in range(h)])


def _eval_split(eps):
    from .core import split_eps
    return split_eps(eps)


def _as_eval(eps, k=5, stride=3, ctx_min=0):
    """Turn own episodes into (context, future) items like the evaluator's, for validation."""
    cO, cA, fA, fO = [], [], [], []
    for e in eps:
        T = len(e["A"])
        for t in range(max(ctx_min, 1), T - k + 1, stride):
            cO.append(e["O"][: t + 1]); cA.append(e["A"][:t]); fA.append(e["A"][t:t + k]); fO.append(e["O"][t + 1:t + k + 1])
    return cO, cA, np.array(fA, int), np.array(fO)


class WindowRidge:
    name = "WindowRidge"

    def __init__(self, d_o, m, rng, grid=None):
        self.d_o, self.m = d_o, m
        self.grid = grid or [dict(h=h, ridge=r) for h in (1, 2, 4) for r in (1e-6, 1e-3)]

    def _feat(self, W):
        return np.hstack([np.ones((len(W), 1)), W])

    def _fit_cfg(self, eps, cfg):
        X, Y, A = [], [], []
        for e in eps:
            W = _windows(e["O"], cfg["h"])
            X.append(self._feat(W[:-1])); Y.append(e["O"][1:]); A.append(e["A"])
        X, Y, A = np.vstack(X), np.vstack(Y), np.concatenate(A)
        return fit_ops(X, Y, A, self.m, cfg["ridge"])

    def _roll(self, K, cfg, ctxO_list, futA):
        h = cfg["h"]
        N, H = futA.shape
        Wn = np.array([_windows(O, h)[-1] for O in ctxO_list])
        out = np.zeros((N, H, self.d_o))
        for j in range(H):
            F = self._feat(Wn)
            o = np.zeros((N, self.d_o))
            for b in range(self.m):
                idx = futA[:, j] == b
                if idx.any():
                    o[idx] = F[idx] @ K[b]
            o = np.clip(np.nan_to_num(o), -1e4, 1e4)
            out[:, j] = o
            Wn = np.hstack([o, Wn[:, : self.d_o * (h - 1)]]) if h > 1 else o
        return out

    def fit(self, eps):
        tr, va = _eval_split(eps)
        cO, cA, fA, fO = _as_eval(va)
        sd = np.vstack([e["O"] for e in tr]).std(0) + 1e-6
        best = None
        for cfg in self.grid:
            K = self._fit_cfg(tr, cfg)
            err = np.mean(((self._roll(K, cfg, cO, fA) - fO) / sd) ** 2)
            if best is None or err < best[0]:
                best = (err, cfg)
        self.cfg = best[1]
        self.K = self._fit_cfg(eps, self.cfg)
        return self

    def predict(self, ev):
        return self._roll(self.K, self.cfg, list(ev["ctxO"]), ev["futA"])

    def floats(self):
        return self.m * (1 + self.cfg["h"] * self.d_o) * self.d_o


class RFF(WindowRidge):
    name = "RFF"

    def __init__(self, d_o, m, rng, D=300, grid=None):
        super().__init__(d_o, m, rng)
        self.D = D; self.rng = rng
        self.grid = grid or [dict(h=h, ell=l, ridge=r) for h in (1, 3) for l in (0.7, 1.5) for r in (1e-5, 1e-3)]
        self._W = {}

    def _prep(self, eps, cfg):
        h = cfg["h"]
        O = np.vstack([e["O"] for e in eps])
        self.mu, self.sd = O.mean(0), O.std(0) + 1e-6
        key = (h, cfg["ell"])
        if key not in self._W:
            dim = h * self.d_o
            r = np.random.default_rng(self.rng.integers(1 << 31))
            self._W[key] = (r.normal(0, 1.0 / (cfg["ell"] * np.sqrt(dim)), (dim, self.D)), r.uniform(0, 2 * np.pi, self.D))

    def _feat_cfg(self, Wn, cfg):
        Wm, bm = self._W[(cfg["h"], cfg["ell"])]
        Z = (Wn - np.tile(self.mu, cfg["h"])) / np.tile(self.sd, cfg["h"])
        return np.hstack([np.ones((len(Wn), 1)), Z, np.sqrt(2.0 / self.D) * np.cos(Z @ Wm + bm)])

    def _fit_cfg(self, eps, cfg):
        self._prep(eps, cfg)
        X, Y, A = [], [], []
        for e in eps:
            W = _windows(e["O"], cfg["h"])
            X.append(self._feat_cfg(W[:-1], cfg)); Y.append(e["O"][1:]); A.append(e["A"])
        X, Y, A = np.vstack(X), np.vstack(Y), np.concatenate(A)
        return (fit_ops(X, Y, A, self.m, cfg["ridge"]), self.mu.copy(), self.sd.copy())

    def _roll(self, Kp, cfg, ctxO_list, futA):
        K, self.mu, self.sd = Kp
        h = cfg["h"]
        N, H = futA.shape
        Wn = np.array([_windows(O, h)[-1] for O in ctxO_list])
        out = np.zeros((N, H, self.d_o))
        for j in range(H):
            F = self._feat_cfg(Wn, cfg)
            o = np.zeros((N, self.d_o))
            for b in range(self.m):
                idx = futA[:, j] == b
                if idx.any():
                    o[idx] = F[idx] @ K[b]
            o = np.clip(np.nan_to_num(o), -1e4, 1e4)
            out[:, j] = o
            Wn = np.hstack([o, Wn[:, : self.d_o * (h - 1)]]) if h > 1 else o
        return out

    def floats(self):
        dim = self.cfg["h"] * self.d_o
        return self.m * (1 + dim + self.D) * self.d_o + (dim + 1) * self.D


class ESN:
    name = "ESN"

    def __init__(self, d_o, m, rng, N=200, grid=None):
        self.d_o, self.m, self.N, self.rng = d_o, m, N, rng
        self.grid = grid or [dict(rho=r, ins=s, leak=l) for r in (0.6, 0.95) for s in (0.5, 1.5) for l in (0.4, 1.0)]
        self.ridges = (1e-6, 1e-4, 1e-2)
        self._res = {}

    def _reservoir(self, cfg):
        key = (cfg["rho"], cfg["ins"])
        if key not in self._res:
            r = np.random.default_rng(self.rng.integers(1 << 31))
            W = r.normal(0, 1, (self.N, self.N)) * (r.random((self.N, self.N)) < 0.1)
            ev = np.max(np.abs(np.linalg.eigvals(W))) + 1e-9
            W *= cfg["rho"] / ev
            U = r.uniform(-1, 1, (self.N, self.d_o + self.m)) * cfg["ins"]
            bb = r.uniform(-0.2, 0.2, self.N)
            self._res[key] = (W, U, bb)
        return self._res[key]

    def _step(self, R, Oin, a, cfg, res):
        W, U, bb = res
        u = np.hstack([(Oin - self.mu) / self.sd, np.eye(self.m)[a]])
        return (1 - cfg["leak"]) * R + cfg["leak"] * np.tanh(R @ W.T + u @ U.T + bb)

    def _states(self, eps, cfg, res):
        """Teacher-forced reservoir states, batched over episodes of equal length."""
        X, Y = [], []
        groups = {}
        for e in eps:
            groups.setdefault(len(e["A"]), []).append(e)
        for T, grp in groups.items():
            O = np.array([e["O"] for e in grp]); A = np.array([e["A"] for e in grp])
            R = np.zeros((len(grp), self.N))
            for t in range(T):
                R = self._step(R, O[:, t], A[:, t], cfg, res)
                X.append(np.hstack([np.ones((len(grp), 1)), R, (O[:, t] - self.mu) / self.sd]))
                Y.append(O[:, t + 1])
        return np.vstack(X), np.vstack(Y)

    def _readout(self, X, Y, ridge):
        G = X.T @ X + ridge * len(X) * np.eye(X.shape[1]); G[0, 0] -= ridge * len(X)
        return np.linalg.solve(G, X.T @ Y)

    def _roll(self, Wout, cfg, res, ctxO_list, ctxA_list, futA):
        N_, H = futA.shape
        R = np.zeros((N_, self.N))
        # drive with the context (teacher forcing), last context obs feeds the first predictive step
        L = len(ctxA_list[0])
        cO = np.array(ctxO_list); cA = np.array(ctxA_list)
        for t in range(L):
            R = self._step(R, cO[:, t], cA[:, t], cfg, res)
        o_cur = cO[:, L]
        out = np.zeros((N_, H, self.d_o))
        for j in range(H):
            R = self._step(R, o_cur, futA[:, j], cfg, res)
            X = np.hstack([np.ones((N_, 1)), R, (o_cur - self.mu) / self.sd])
            o_cur = np.clip(np.nan_to_num(X @ Wout), -1e4, 1e4)
            out[:, j] = o_cur
        return out

    def fit(self, eps):
        tr, va = _eval_split(eps)
        O = np.vstack([e["O"] for e in tr]); self.mu, self.sd = O.mean(0), O.std(0) + 1e-6
        # validation items with a fixed context length so batches are rectangular
        k = 5
        T_va = min(len(e["A"]) for e in va)
        k = max(1, min(k, T_va - 1)); ctx = max(1, min(10, T_va - k))
        cO, cA, fA, fO = [], [], [], []
        for e in va:
            for t in range(ctx, len(e["A"]) - k + 1, 3):
                cO.append(e["O"][t - ctx:t + 1]); cA.append(e["A"][t - ctx:t]); fA.append(e["A"][t:t + k]); fO.append(e["O"][t + 1:t + k + 1])
        fA, fO = np.array(fA, int), np.array(fO)
        best = None
        for cfg in self.grid:
            res = self._reservoir(cfg)
            X, Y = self._states(tr, cfg, res)
            for rg in self.ridges:
                Wout = self._readout(X, Y, rg)
                err = np.mean(((self._roll(Wout, cfg, res, cO, cA, fA) - fO) / self.sd) ** 2)
                if best is None or err < best[0]:
                    best = (err, cfg, rg)
        _, self.cfg, self.ridge = best
        O = np.vstack([e["O"] for e in eps]); self.mu, self.sd = O.mean(0), O.std(0) + 1e-6
        self.res = self._reservoir(self.cfg)
        X, Y = self._states(eps, self.cfg, self.res)
        self.Wout = self._readout(X, Y, self.ridge)
        return self

    def predict(self, ev):
        return self._roll(self.Wout, self.cfg, self.res, list(ev["ctxO"]), list(ev["ctxA"]), ev["futA"])

    def floats(self):
        nnz = int((self.res[0] != 0).sum())
        return nnz + self.N * (self.d_o + self.m + 1) + (1 + self.N + self.d_o) * self.d_o
