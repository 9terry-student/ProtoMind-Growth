"""NOUS-LCN-1 learner-cell JEPA (registered gradient path G-PR3-1; CORE: never imports world / evaluator code).

Encoder E_phi: MLP (2 hidden layers of 64, GELU) over an observation window of W steps -> z (d = 8).
Target encoder: EMA (0.99) copy, stop-gradient. Batches are whole episodes (4 per step, 4 x 64 transition pairs), so
cells with temporal operators (leak filters) can act on the knowledge fibre.

Knowledge fibre (two parametrisations, design log D-02 / D-07):
  'coord'  registered form: coordinate k of z is reserved for cell k.
  'eig'    inner closed-form solve: the fibre of a state cell C is the direction w_C that minimises the generalised
           Rayleigh quotient  w' R_C w / w' R_free w  on the batch (R_C = Cov of the cell residual, R_free = Cov of the
           free-predictor residual, both with a relative floor 0.05 Cov(zbar)); z_free is the rest of z.
Loss (closed-form inner solves are differentiable least squares on the batch):
  R      = [1, z_t, a_t]  (one action column dropped: collinear with the intercept)
  eps    = zbar_{t+1} - LS(R)                     conditional innovations
  L_pred = sum_i mean(eps_i^2) / var(zbar_i)      JEPA prediction ('coord': free coordinates only)
  L_K    = sum_C log lambda_min(R_C, R_free)      STATE CELLS: cell-conditioned excess residual (>= ~0)
           ('coord': log mean r_C^2 - log mean eps_C^2 on the reserved coordinate)
         [+ shape * ((skew u - skew_C)^2 + (kurt u - kurt_C)^2 / 4)  full-law cell, D-08]
  L_F    = log( MSE_F / var y )                    FUNCTION CELL F (Core-formed y <- leak_q(cause)) acting on the
           fibre u = w_C' z: y(t+1) on [1, y(t), leak_q(u)(t)] (closed form); without a state cell the fibre is the
           LS direction of z whose leak best predicts y (F-only arm)
  V_marg = mean relu(1 - std z_i)^2 + offdiag(cov z)^2 / d
  V_inn  = offdiag(corr eps)^2 / d + mean relu(0.05 - var eps_i / var zbar_i)
  L_act  = - sum_i (mean eps_noact_i^2 - mean eps_i^2) / var zbar_i       (action arm only, QJEPA R1)
  L = L_pred + lam_K L_K + lam_F L_F + lam_V V_marg + lam_I V_inn + 0.35 L_act
Identifiability (D-02): W > 1 lets the encoder manufacture any AR(1) pole; W = 1 inherits world dynamics, but second-
order state cells still admit product / Hermite / slow-modulation features in a nonlinear representation (dev finding
D-07); function cells and marginal-law content add identifying information.
Gradient ownership: every `glog` steps the encoder-parameter gradient norm of every loss component is measured
separately (torch.autograd.grad); k_calls / f_calls count the steps at which knowledge terms entered the loss."""
import copy
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)


class Enc(nn.Module):
    def __init__(self, din, d=8, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, d))

    def forward(self, x):
        return self.net(x)


def windows(O, W):
    """(E, T+1, D) -> (E, T+1, W*D); the first W-1 steps are padded by repeating o_0."""
    if W == 1:
        return O
    E, T1, D = O.shape; P = np.concatenate([np.repeat(O[:, :1], W - 1, 1), O], 1)
    return np.concatenate([P[:, k:k + T1] for k in range(W)], 2)


def _ls(R, Y, ridge=1e-6):
    G = R.T @ R + ridge * torch.eye(R.shape[1], dtype=R.dtype)
    return Y - R @ torch.linalg.solve(G, R.T @ Y)


def _offdiag2(C):
    return (C ** 2).sum() - (torch.diagonal(C) ** 2).sum()


def leak_matrix(q, T1):
    """(T1, T1) lower-triangular matrix of the leak filter (1-q)/(1-qL) with zero initial state."""
    t = np.arange(T1); M = np.where(t[:, None] >= t[None, :], (1 - q) * q ** np.clip(t[:, None] - t[None, :], 0, None), 0.0)
    return torch.tensor(M, dtype=torch.float32)


class Model:
    def __init__(self, O, A, m, cells, W=1, d=8, seed=0, lam_K=1.0, lam_F=1.0, lam_V=1.0, lam_I=1.0, action_excess=False, lr=1e-3,
                 ep_batch=4, fibre="eig", shape=0.0, fcell=None, Y=None):
        """O (E, T+1, D) observations, A (E, T) actions, cells: list of dict(p, action[, skew, kurt]);
        fcell: dict(q) function cell acting on the fibre (needs Y (E, T+1), the observed target)."""
        torch.manual_seed(int(seed)); self.rng = np.random.default_rng(int(seed))
        self.m, self.W, self.d, self.cells, self.fcell = m, W, d, [dict(c) for c in cells], (dict(fcell) if fcell else None)
        self.mu = O.reshape(-1, O.shape[2]).mean(0); self.sd = O.reshape(-1, O.shape[2]).std(0) + 1e-6
        self.enc = Enc(W * O.shape[2], d); self.tgt = copy.deepcopy(self.enc)
        for p in self.tgt.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.enc.parameters(), lr=lr)
        self.lam = dict(K=lam_K, F=lam_F, V=lam_V, I=lam_I); self.act = action_excess; self.ep_batch = ep_batch
        self.steps = 0; self.k_calls = 0; self.f_calls = 0; self.log = []; self.fibre = fibre; self.shape = shape
        self.set_data(O, A, Y)

    def set_data(self, O, A, Y=None):
        X = windows((O - self.mu) / self.sd, self.W).astype(np.float32); self.E, self.T1 = X.shape[:2]
        self.X = torch.tensor(X); self.A = torch.tensor(np.eye(self.m, dtype=np.float32)[A[:, :self.T1 - 1]])
        self.Y = torch.tensor(Y, dtype=torch.float32) if Y is not None else None
        self.Lq = leak_matrix(self.fcell["q"], self.T1) if self.fcell else None

    def set_cells(self, cells, fcell="keep"):
        self.cells = [dict(c) for c in cells]
        if fcell != "keep":
            self.fcell = dict(fcell) if fcell else None
            self.Lq = leak_matrix(self.fcell["q"], self.T1) if self.fcell else None

    # -------------------------------------------------------------------------------------------- losses
    def _state_terms(self, z0, z1, a, one, eps, Sz, n):
        """returns (sum log lambda_min, list of fibre direction vectors v_C in z coordinates)."""
        ec = eps - eps.mean(0); Rf = ec.T @ ec / (n - 1) + 0.05 * Sz + 1e-6 * torch.eye(self.d); Lc = torch.linalg.cholesky(Rf)
        lk = 0.0; vs = []
        for c in self.cells:
            r = z1 - c["p"] * z0
            Rc_ = torch.cat([one, a[:, 1:]], 1) if c.get("action") else one
            r = _ls(Rc_, r); Rc = r.T @ r / (n - 1) + 0.05 * Sz + 1e-6 * torch.eye(self.d)
            Mx = torch.linalg.solve_triangular(Lc, torch.linalg.solve_triangular(Lc, Rc, upper=False).T, upper=False)
            ev, EV = torch.linalg.eigh(0.5 * (Mx + Mx.T))
            lk = lk + torch.log(ev[0] + 1e-8)
            v = torch.linalg.solve_triangular(Lc.T, EV[:, :1], upper=True)[:, 0]; vs.append(v)
            if "kurt" in c and self.shape > 0:
                u = z0 @ v; u = (u - u.mean()) / (u.std() + 1e-8)
                lk = lk + self.shape * ((u ** 3).mean() - c["skew"]) ** 2 + self.shape * 0.25 * ((u ** 4).mean() - c["kurt"]) ** 2
        return lk, vs

    def losses(self, eidx):
        Xb = self.X[eidx]; B, T1, Din = Xb.shape
        Zs = self.enc(Xb.reshape(-1, Din)).reshape(B, T1, self.d)
        with torch.no_grad():
            Zt = self.tgt(Xb.reshape(-1, Din)).reshape(B, T1, self.d)
        z0 = Zs[:, :-1].reshape(-1, self.d); z1 = Zt[:, 1:].reshape(-1, self.d); a = self.A[eidx].reshape(-1, self.m)
        n = len(z0); one = torch.ones(n, 1)
        R = torch.cat([one, z0, a[:, 1:]], 1); eps = _ls(R, z1, ridge=1e-6); vz = z1.var(0) + 1e-4
        zc1 = z1 - z1.mean(0); Sz = zc1.T @ zc1 / (n - 1)
        k = len(self.cells); L = {}; vs = []
        kp = k if self.fibre == "coord" else 0
        L["pred"] = ((eps[:, kp:] ** 2).mean(0) / vz[kp:]).sum()
        if k and self.fibre == "eig":
            L["K"], vs = self._state_terms(z0, z1, a, one, eps, Sz, n)
        elif k:
            lk = 0.0
            for i, c in enumerate(self.cells):
                r = (z1[:, i] - c["p"] * z0[:, i])[:, None]
                Rc = torch.cat([one, a[:, 1:]], 1) if c.get("action") else one
                r = _ls(Rc, r)[:, 0]
                lk = lk + torch.log((r ** 2).mean() + 1e-8) - torch.log((eps[:, i] ** 2).mean() + 1e-8)
                vs.append(torch.nn.functional.one_hot(torch.tensor(i), self.d).float())
            L["K"] = lk
        if self.fcell is not None:
            Yb = self.Y[eidx]; y1 = Yb[:, 1:].reshape(-1); y0 = Yb[:, :-1].reshape(-1)
            if vs:
                u = Zs @ vs[0]; lu = (u @ self.Lq.T)[:, :-1].reshape(-1, 1)          # leak_q of the fibre at t
                Rf_ = torch.cat([one, y0[:, None], lu], 1)
            else:                                                                   # F-only: LS direction inside z
                lz = torch.einsum("ts,bsd->btd", self.Lq, Zs)[:, :-1].reshape(-1, self.d)
                Rf_ = torch.cat([one, y0[:, None], lz], 1)
            rF = _ls(Rf_, y1[:, None])[:, 0]
            L["F"] = torch.log((rF ** 2).mean() / (y1.var() + 1e-8) + 1e-8)
        zc = z0 - z0.mean(0); C = zc.T @ zc / (n - 1)
        L["V"] = (torch.relu(1 - torch.sqrt(torch.diagonal(C) + 1e-6)) ** 2).mean() + _offdiag2(C) / self.d
        ec = eps - eps.mean(0); Ce = ec.T @ ec / (n - 1); s = torch.sqrt(torch.diagonal(Ce) + 1e-8); Cr = Ce / (s[:, None] * s[None, :])
        L["I"] = _offdiag2(Cr) / self.d + torch.relu(0.05 - torch.diagonal(Ce) / vz).mean()
        if self.act:
            e0 = _ls(torch.cat([one, z0], 1), z1); L["act"] = -((e0 ** 2).mean(0) - (eps ** 2).mean(0)).div(vz).sum()
        return L

    def total(self, L):
        w = dict(pred=1.0, K=self.lam["K"], F=self.lam["F"], V=self.lam["V"], I=self.lam["I"], act=0.35)
        return sum(w[k] * v for k, v in L.items()), w

    def train(self, steps, glog=250, check=None):
        for s in range(steps):
            eidx = torch.tensor(self.rng.choice(self.E, size=min(self.ep_batch, self.E), replace=False))
            L = self.losses(eidx); tot, w = self.total(L)
            self.k_calls += int("K" in L); self.f_calls += int("F" in L)
            if s % glog == 0 or s == steps - 1:
                params = list(self.enc.parameters()); rec = dict(step=self.steps, **{k: float(v.detach()) for k, v in L.items()})
                for k, v in L.items():
                    g = torch.autograd.grad(w[k] * v, params, retain_graph=True, allow_unused=True)
                    rec[f"gnorm_{k}"] = float(torch.sqrt(sum((gi ** 2).sum() for gi in g if gi is not None)))
                self.log.append(rec)
                if check:
                    check()
            self.opt.zero_grad(); tot.backward(); self.opt.step(); self.steps += 1
            with torch.no_grad():
                for pt, po in zip(self.tgt.parameters(), self.enc.parameters()):
                    pt.mul_(0.99).add_(0.01 * po)
        return self

    def encode(self, O):
        X = windows((O - self.mu) / self.sd, self.W).astype(np.float32)
        with torch.no_grad():
            z = self.enc(torch.tensor(X.reshape(-1, X.shape[2]))).numpy()
        return z.reshape(O.shape[0], O.shape[1], self.d).astype(float)
