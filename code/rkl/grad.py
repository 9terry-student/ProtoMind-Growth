"""Gradient paths of R010 (registered: registry_r010/GRADIENT_PATH_REGISTRATION_R010.json; approved by the user 2026-12-01).
CORE module (no world / evaluator imports). torch, 1 thread, CPU.

ResidualGRULatent  -- a gradient latent channel inside RKL-0 (knowledge-conditioned residual predictor):
    inputs u_t = [o_t, onehot(a_t), item values v_t (current knowledge)]   (standardised on the fitting rows)
    h_t = GRU(u_t; hidden 8),  z_t = w . h_t                                   (causal; the latent channel)
    loss = mean (z_t - r_t)^2,  r = y - P_D y   (residual of ONE target given the Core's current design D)
  Admission uses the SAME out-of-fold code-length rule as the closed-form latent (2 episode folds; inside each fold the
  GRU is trained on the fold and early-stopped on a 25 % validation split of the fold).  Then distillation: the
  grammar candidate that best explains z (code-length gain on the target) replaces z if it keeps >= DISTILL_KEEP of z's
  gain; otherwise z stays as a continuous knowledge channel ("glat").
GRUWorldModel -- strong direct recurrent baseline: GRU(hidden 32) on [o_t, onehot a_t] -> o_{t+1} with a linear skip.
Optimiser: Adam lr 1e-2, full batch, <= 800 steps, early stop patience 80 on validation episodes; best state restored."""
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
MAX_STEPS, PATIENCE, LR = 800, 80, 1e-2


def onehot(A, m):
    return np.eye(m)[A]


class _GRUHead(nn.Module):
    def __init__(self, p, hdim, out, skip_dim=0):
        super().__init__()
        self.gru = nn.GRU(p, hdim, batch_first=True)
        self.head = nn.Linear(hdim, out)
        self.skip = nn.Linear(skip_dim, out, bias=False) if skip_dim else None

    def forward(self, u, skip=None):
        h, _ = self.gru(u)
        y = self.head(h)
        if self.skip is not None:
            y = y + self.skip(skip)
        return y, h


def _train(model, U, Y, tr_ep, va_ep, seed, skip=None, mask=None):
    """full-batch Adam with early stopping on validation episodes. U (E, T, p), Y (E, T, out). returns info."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Ut, Yt = torch.tensor(U, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    St = None if skip is None else torch.tensor(skip, dtype=torch.float32)
    tr, va = torch.tensor(tr_ep), torch.tensor(va_ep)
    best, best_state, best_step, wait = np.inf, None, 0, 0
    status = "MAX_STEPS"
    for step in range(MAX_STEPS):
        model.train(); opt.zero_grad()
        pred, _ = model(Ut[tr], None if St is None else St[tr])
        loss = ((pred - Yt[tr]) ** 2).mean()
        if not torch.isfinite(loss):
            status = "NONFINITE"; break
        loss.backward(); opt.step()
        with torch.no_grad():
            model.eval(); pv, _ = model(Ut[va], None if St is None else St[va])
            vl = float(((pv - Yt[va]) ** 2).mean())
        if vl < best - 1e-7:
            best, best_step, wait = vl, step, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                status = "EARLY_STOP"; break
    if best_state is not None:
        model.load_state_dict(best_state)
    return dict(status=status, steps=step + 1, best_step=best_step, val_loss=best, opt_state=opt.state_dict())


def _split(eps, seed):
    eps = np.array(eps); r = np.random.default_rng(seed).permutation(len(eps))
    nv = max(1, len(eps) // 4)
    return eps[r[nv:]], eps[r[:nv]]


# ---------------------------------------------------------------------------- gradient latent channel
class GLatent:
    """a trained residual GRU latent: evaluates z on any evaluator (needs the item expressions)."""
    def __init__(self, model, items, mu, sd, d, m):
        self.model, self.items, self.mu, self.sd, self.d, self.m = model, items, mu, sd, d, m

    def inputs(self, ev):
        parts = [ev.O[:, :ev.T, :self.d], onehot(ev.A, self.m)]
        if self.items:
            parts.append(np.stack([ev(e) for e in self.items], -1))
        U = np.concatenate(parts, -1)
        return (U - self.mu) / self.sd

    def values(self, ev):
        with torch.no_grad():
            self.model.eval()
            z, _ = self.model(torch.tensor(self.inputs(ev), dtype=torch.float32))
        return z[..., 0].numpy().astype(float)


def fit_glatent(ev, r, items, d, m, ep_idx, seed):
    """train a residual GRU on episodes ep_idx (residual r (E, T) given)."""
    parts = [ev.O[:, :ev.T, :d], onehot(ev.A, m)]
    if items:
        parts.append(np.stack([ev(e) for e in items], -1))
    U = np.concatenate(parts, -1)
    mu = U[ep_idx].reshape(-1, U.shape[-1]).mean(0); sd = U[ep_idx].reshape(-1, U.shape[-1]).std(0) + 1e-6
    Us = (U - mu) / sd
    tr, va = _split(ep_idx, seed)
    model = _GRUHead(U.shape[-1], 8, 1)
    rs = r.std() + 1e-9
    info = _train(model, Us, (r / rs)[..., None], tr, va, seed)
    with torch.no_grad():
        model.head.weight.mul_(rs); model.head.bias.mul_(rs)
    return GLatent(model, list(items), mu, sd, d, m), info


def grow_glatent(ev, y, design, items, d, m, seed, check=None):
    """out-of-fold code-length gain of a residual GRU latent for target y (flattened (E*T,)) given design columns."""
    E, T = ev.E, ev.T; n = E * T
    D = np.stack(design, 1)
    folds = [np.arange(0, E, 2), np.arange(1, E, 2)]
    rss_b = rss_n = 0.0; infos = []
    for f in (0, 1):
        if check:
            check()
        trE, teE = folds[f], folds[1 - f]
        tr = (trE[:, None] * T + np.arange(T)).reshape(-1); te = (teE[:, None] * T + np.arange(T)).reshape(-1)
        c, *_ = np.linalg.lstsq(D[tr], y[tr], rcond=None)
        r = np.zeros(n); r[tr] = y[tr] - D[tr] @ c
        gl, info = fit_glatent(ev, r.reshape(E, T), items, d, m, trE, seed + f)
        infos.append({k: v for k, v in info.items() if k != "opt_state"})
        z = gl.values(ev).reshape(-1)
        rss_b += float(((y[te] - D[te] @ c) ** 2).sum())
        D2 = np.c_[D, z]; c2, *_ = np.linalg.lstsq(D2[tr], y[tr], rcond=None)
        rss_n += float(((y[te] - D2[te] @ c2) ** 2).sum())
    G = 0.5 * n * np.log(rss_b / max(rss_n, 1e-300)) - np.log(2.0)
    if check:
        check()
    c, *_ = np.linalg.lstsq(D, y, rcond=None)
    r = (y - D @ c).reshape(E, T)
    gl, info = fit_glatent(ev, r, items, d, m, np.arange(E), seed + 7)
    return dict(G_cf=float(G), glat=gl, fold_infos=infos, final_info=info)


# ---------------------------------------------------------------------------- GRU world-model baseline
def gru_world_model(ev_tr, ev_te, d, m, seed, hdim=32):
    def io(ev):
        U = np.concatenate([ev.O[:, :ev.T, :d], onehot(ev.A, m)], -1)
        return U, ev.O[:, 1:ev.T + 1, :d], ev.O[:, :ev.T, :d]
    U, Y, Sk = io(ev_tr)
    mu = U.reshape(-1, U.shape[-1]).mean(0); sd = U.reshape(-1, U.shape[-1]).std(0) + 1e-6
    ym = Y.reshape(-1, d).mean(0); ys = Y.reshape(-1, d).std(0) + 1e-6
    sm, ss = Sk.reshape(-1, d).mean(0), Sk.reshape(-1, d).std(0) + 1e-6
    tr, va = _split(np.arange(ev_tr.E), seed)
    model = _GRUHead(U.shape[-1], hdim, d, skip_dim=d)
    info = _train(model, (U - mu) / sd, (Y - ym) / ys, tr, va, seed, skip=(Sk - sm) / ss)
    Ut, Yt, St = io(ev_te)
    with torch.no_grad():
        model.eval()
        p, _ = model(torch.tensor((Ut - mu) / sd, dtype=torch.float32), torch.tensor((St - sm) / ss, dtype=torch.float32))
    P = p.numpy() * ys + ym
    nm = {j: float(((P[..., j] - Yt[..., j]) ** 2).mean() / Yt[..., j].var()) for j in range(d)}
    return nm, model, info
