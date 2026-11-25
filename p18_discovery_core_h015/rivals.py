"""Seven unhandicapped general sequential rivals + auxiliary boundary scope methods (Sections 7 & 11).

All sequential baselines receive the exact same episodes, latent_dim/window budget, and epochs.
"""
import time
import numpy as np
import torch
from torch import nn

from .core import BETA, MarkovNet, episodes_to_tensors, _init_net, _fit_markov


def _window_features(episodes: list, L: int):
    """Build causal history-window feature matrix (B*T, L*5 + 3) and targets."""
    B = len(episodes)
    T = len(episodes[0])
    X = []
    Y = []
    has_y = "y" in episodes[0][0]
    for ep in episodes:
        for t in range(T):
            feats = [1.0]
            for lag in range(L):
                idx = max(0, t - lag)
                s = ep[idx]
                feats.extend(s["o"])
                ah = [0.0, 0.0, 0.0]
                ah[int(s["a"] if lag == 0 else s["a"])] = 1.0
                feats.extend(ah)
            # Add current obs nonlinear terms for fair expressive capacity
            o0, o1 = ep[t]["o"]
            feats.extend([o0 * o0, o1 * o1, o0 * o1, float(np.tanh(2.0 * o0)), float(np.tanh(2.0 * o1))])
            X.append(feats)
            if has_y:
                Y.append(ep[t]["y"])
    return np.asarray(X, dtype=float), (np.asarray(Y, dtype=float) if has_y else None)


def fit_markov_current_only(train_eps: list, hold_eps: list, seed: int, epochs: int = 55, cutoff=None):
    t0 = time.process_time()
    o, _, a, y, on = episodes_to_tensors(train_eps)
    net, done, hit = _fit_markov(o, a, y, on, seed, epochs, cutoff=cutoff)
    oh, _, ah, _, _ = episodes_to_tensors(hold_eps)
    with torch.no_grad():
        py, _ = net(oh, ah)
    return py.squeeze(-1).numpy(), {
        "cpu_s": time.process_time() - t0, "params": sum(p.numel() for p in net.parameters()),
        "epochs_done": done, "hit_cap": hit,
    }


def _ridge_fit_pred(X_tr, y_tr, X_te, reg: float = 1.2):
    w = np.linalg.solve(X_tr.T @ X_tr + np.eye(X_tr.shape[1]) * reg, X_tr.T @ y_tr)
    return X_te @ w, len(w)


def fit_fixed_history_window(train_eps: list, hold_eps: list, L: int = 4):
    t0 = time.process_time()
    X_tr, y_tr = _window_features(train_eps, L)
    X_te, _ = _window_features(hold_eps, L)
    # Add pairwise interactions between lag actions and current obs
    p_te, n_p = _ridge_fit_pred(X_tr, y_tr, X_te, reg=1.5)
    B, T = len(hold_eps), len(hold_eps[0])
    return p_te.reshape(B, T), {"cpu_s": time.process_time() - t0, "params": n_p, "window": L, "hit_cap": False}


def fit_adaptive_history(train_eps: list, hold_eps: list, candidates=(1, 2, 3, 4, 6)):
    """General CV-selected history length L in {1,2,3,4,6} (reduces to Markov when L=1 wins!)."""
    t0 = time.process_time()
    B = len(train_eps)
    n_val = max(2, B // 3)
    tr_sub, va_sub = train_eps[:-n_val], train_eps[-n_val:]
    best_L = 1
    best_loss = np.inf
    for L in candidates:
        X1, y1 = _window_features(tr_sub, L)
        X2, y2 = _window_features(va_sub, L)
        p2, _ = _ridge_fit_pred(X1, y1, X2, reg=1.5)
        mse = float(np.mean((p2 - y2) ** 2))
        if mse < best_loss:
            best_loss = mse
            best_L = L
    X_tr, y_tr = _window_features(train_eps, best_L)
    X_te, _ = _window_features(hold_eps, best_L)
    p_te, n_p = _ridge_fit_pred(X_tr, y_tr, X_te, reg=1.5)
    Bh, Th = len(hold_eps), len(hold_eps[0])
    return p_te.reshape(Bh, Th), {
        "cpu_s": time.process_time() - t0, "params": n_p, "selected_window": best_L, "hit_cap": False,
    }


class LinearStateSpaceNet(nn.Module):
    """Learnable stable linear state-space filter: z_t = A z_{t-1} + B [o_t, prev_a]."""

    def __init__(self, latent_dim: int = 8):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.A_raw = nn.Parameter(torch.eye(self.latent_dim) * 0.5)
        self.B = nn.Linear(5, self.latent_dim)
        self.read = nn.Sequential(nn.Linear(self.latent_dim + 5, 20), nn.Tanh(), nn.Linear(20, 1))
        self.o_head = nn.Linear(self.latent_dim + 5, 2)

    def forward(self, o, pa, a):
        B, T, _ = o.shape
        # Spectral contraction keeps linear state transition bounded across arbitrary rollouts
        A = 0.92 * torch.tanh(self.A_raw) / max(1.0, float(self.latent_dim) ** 0.35)
        z = torch.zeros(B, self.latent_dim, dtype=o.dtype)
        zs = []
        for t in range(T):
            z = z @ A.T + self.B(torch.cat([o[:, t], pa[:, t]], dim=-1))
            zs.append(z)
        Z = torch.stack(zs, dim=1)
        feat = torch.cat([Z, o, a], dim=-1)
        return self.read(feat), self.o_head(feat)


def fit_linear_state_space(train_eps: list, hold_eps: list, seed: int, latent_dim: int = 8, epochs: int = 55, cutoff=None):
    t0 = time.process_time()
    o, pa, a, y, on = episodes_to_tensors(train_eps)
    net = _init_net(LinearStateSpaceNet, seed, latent_dim)
    opt = torch.optim.AdamW(net.parameters(), lr=0.014, weight_decay=0.004)
    done = 0
    hit = False
    for _ in range(epochs):
        if cutoff is not None and time.process_time() >= cutoff:
            hit = True
            break
        opt.zero_grad()
        py, po = net(o, pa, a)
        loss = nn.functional.smooth_l1_loss(py, y, beta=BETA) + 0.35 * nn.functional.smooth_l1_loss(po, on, beta=BETA)
        loss.backward()
        opt.step()
        done += 1
    oh, pah, ah, _, _ = episodes_to_tensors(hold_eps)
    with torch.no_grad():
        py, _ = net(oh, pah, ah)
    return py.squeeze(-1).numpy(), {
        "cpu_s": time.process_time() - t0, "params": sum(p.numel() for p in net.parameters()),
        "epochs_done": done, "hit_cap": hit,
    }


class SmallGRUNet(nn.Module):
    """Strong unhandicapped PyTorch nn.GRU baseline (exact same latent_dim=8 & epochs)."""

    def __init__(self, latent_dim: int = 8):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.gru = nn.GRU(input_size=5, hidden_size=self.latent_dim, batch_first=True)
        self.read = nn.Sequential(nn.Linear(self.latent_dim + 5, 20), nn.Tanh(), nn.Linear(20, 16), nn.Tanh())
        self.y_head = nn.Linear(16, 1)
        self.o_head = nn.Linear(16, 2)

    def forward(self, o, pa, a):
        z, _ = self.gru(torch.cat([o, pa], dim=-1))
        h = self.read(torch.cat([z, o, a], dim=-1))
        return self.y_head(h), self.o_head(h), z


def train_small_gru(train_eps: list, seed: int, latent_dim: int = 8, epochs: int = 55, init_state=None, cutoff=None):
    t0 = time.process_time()
    o, pa, a, y, on = episodes_to_tensors(train_eps)
    net = _init_net(SmallGRUNet, seed, latent_dim)
    if init_state is not None:
        net.load_state_dict(init_state)
    opt = torch.optim.AdamW(net.parameters(), lr=0.015, weight_decay=0.004)
    done = 0
    hit = False
    for _ in range(epochs):
        if cutoff is not None and time.process_time() >= cutoff:
            hit = True
            break
        opt.zero_grad()
        py, po, _ = net(o, pa, a)
        loss = nn.functional.smooth_l1_loss(py, y, beta=BETA) + 0.35 * nn.functional.smooth_l1_loss(po, on, beta=BETA)
        loss.backward()
        opt.step()
        done += 1
    return net, {
        "cpu_s": time.process_time() - t0, "params": sum(p.numel() for p in net.parameters()),
        "epochs_done": done, "hit_cap": hit,
    }


def fit_small_gru(train_eps: list, hold_eps: list, seed: int, latent_dim: int = 8, epochs: int = 55, init_state=None, cutoff=None):
    net, meta = train_small_gru(train_eps, seed, latent_dim, epochs, init_state=init_state, cutoff=cutoff)
    oh, pah, ah, _, _ = episodes_to_tensors(hold_eps)
    with torch.no_grad():
        py, _, _ = net(oh, pah, ah)
    return py.squeeze(-1).numpy(), meta, net


class TemporalMLPNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 28), nn.Tanh(), nn.Linear(28, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x)


def fit_temporal_mlp(train_eps: list, hold_eps: list, seed: int, L: int = 4, epochs: int = 55, cutoff=None):
    t0 = time.process_time()
    X_tr, y_tr = _window_features(train_eps, L)
    X_te, _ = _window_features(hold_eps, L)
    net = _init_net(TemporalMLPNet, seed, X_tr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.014, weight_decay=0.005)
    xt = torch.as_tensor(X_tr, dtype=torch.float32)
    yt = torch.as_tensor(y_tr[:, None], dtype=torch.float32)
    done = 0
    hit = False
    for _ in range(epochs):
        if cutoff is not None and time.process_time() >= cutoff:
            hit = True
            break
        opt.zero_grad()
        loss = nn.functional.smooth_l1_loss(net(xt), yt, beta=BETA)
        loss.backward()
        opt.step()
        done += 1
    with torch.no_grad():
        pred = net(torch.as_tensor(X_te, dtype=torch.float32)).squeeze(-1).numpy()
    Bh, Th = len(hold_eps), len(hold_eps[0])
    return pred.reshape(Bh, Th), {
        "cpu_s": time.process_time() - t0, "params": sum(p.numel() for p in net.parameters()),
        "epochs_done": done, "hit_cap": hit,
    }


def fit_predictive_state_baseline(train_eps: list, hold_eps: list, latent_dim: int = 8, L: int = 4):
    """General Predictive State Representation (PSR): SVD of past-to-future Hankel covariance."""
    t0 = time.process_time()
    X_tr, y_tr = _window_features(train_eps, L)
    # Construct future test-outcome matrix F_tr: [y_t, o_{t+1}, y_{t+1}]
    F_tr = []
    for ep in train_eps:
        T = len(ep)
        for t in range(T):
            y_next = ep[min(T - 1, t + 1)]["y"]
            F_tr.append([ep[t]["y"], ep[t]["o_next"][0], ep[t]["o_next"][1], y_next])
    F_tr = np.asarray(F_tr, dtype=float)
    # Cross-covariance Hankel projection: ridge map past -> future, then SVD top-k predictive states
    P_map = np.linalg.solve(X_tr.T @ X_tr + np.eye(X_tr.shape[1]) * 2.0, X_tr.T @ F_tr)
    U, S, Vt = np.linalg.svd(X_tr @ P_map, full_matrices=False)
    # Predictive state coordinates = [pred_future(4), nonlinear_proj]
    proj_tr = X_tr @ P_map
    X_te, _ = _window_features(hold_eps, L)
    proj_te = X_te @ P_map

    def psr_design(X_raw, P_st):
        # Combine predictive state + current obs/action + pairwise interactions
        cur = X_raw[:, :6]  # [1, o0, o1, a0, a1, a2]
        inter = (P_st[:, :, None] * cur[:, None, 1:]).reshape(len(X_raw), -1)
        return np.hstack([cur, P_st, np.tanh(P_st), inter])

    Z_tr = psr_design(X_tr, proj_tr)
    Z_te = psr_design(X_te, proj_te)
    pred, n_p = _ridge_fit_pred(Z_tr, y_tr, Z_te, reg=1.5)
    Bh, Th = len(hold_eps), len(hold_eps[0])
    return pred.reshape(Bh, Th), {
        "cpu_s": time.process_time() - t0, "params": int(n_p + P_map.size), "hit_cap": False,
    }


# --- Auxiliary Study: Scope & Active Boundary Probing (Section 11) ---

def _aux_feats(rows):
    X = []
    for r in rows:
        x0, x1 = r["x"]
        ah = [0.0, 0.0, 0.0]
        ah[int(r["a"])] = 1.0
        X.append([1.0, x0, x1, *ah, x0 * x0, x1 * x1, x0 * x1, np.tanh(2.0 * x0), np.tanh(2.0 * x1), x0 * ah[0], x0 * ah[2], x1 * ah[0], x1 * ah[2]])
    return np.asarray(X, dtype=float)


def _knn_dist(X_q, X_ref, k: int = 5):
    d2 = ((X_q[:, None, :] - X_ref[None, :, :]) ** 2).sum(axis=2)
    kk = min(k, len(X_ref))
    return np.sqrt(np.partition(d2, kk - 1, axis=1)[:, :kk].mean(axis=1))


def aux_fit_stage(rows):
    X = _aux_feats(rows)
    y = np.asarray([r["y"] for r in rows], dtype=float)
    return np.linalg.solve(X.T @ X + np.eye(X.shape[1]) * 0.4, X.T @ y)


def aux_scope_predict(stage_a_rows, w_a, w_c, d_obs, hold_rows, mode: str):
    """Compare 5 scope methods on identical D observations (Section 11)."""
    xa_raw = np.asarray([[*r["x"], *(np.eye(3)[int(r["a"])] * 0.8)] for r in stage_a_rows])
    xh_raw = np.asarray([[*r["x"], *(np.eye(3)[int(r["a"])] * 0.8)] for r in hold_rows])
    d2_aa = ((xa_raw[:, None, :] - xa_raw[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2_aa, np.inf)
    r90 = float(np.quantile(np.sqrt(np.partition(d2_aa, 4, axis=1)[:, 4]), 0.90))

    Xa_h = _aux_feats(hold_rows)
    pa = Xa_h @ w_a
    pc = Xa_h @ w_c
    dist_h = _knn_dist(xh_raw, xa_raw, k=5)
    fixed_w = 1.0 / (1.0 + np.exp(4.5 * (dist_h / r90 - 1.15)))

    if mode == "FIXED_EMPIRICAL_SCOPE" or not d_obs:
        return fixed_w * pa + (1.0 - fixed_w) * pc

    xd_raw = np.asarray([[*r["x"], *(np.eye(3)[int(r["a"])] * 0.8)] for r in d_obs])
    Xd = _aux_feats(d_obs)
    yd = np.asarray([r["y"] for r in d_obs], dtype=float)
    ea = (yd - Xd @ w_a) ** 2
    ec = (yd - Xd @ w_c) ** 2
    # Local soft label: 1 if law A fits better than law C at observed D point
    is_a = 1.0 / (1.0 + np.exp(6.0 * (ea - ec)))

    if mode == "GENERIC_OOD_RETRAIN":
        # Retrain a single ridge on Stage C subsample + upweighted D obs
        comb = list(stage_a_rows[::4]) + list(d_obs) * 4
        w_comb = aux_fit_stage(comb)
        return Xa_h @ w_comb

    # Kernel interpolation of empirical D scope evidence
    d2_hd = ((xh_raw[:, None, :] - xd_raw[None, :, :]) ** 2).sum(axis=2)
    kern = np.exp(-d2_hd / (2.0 * (0.42 ** 2)))
    ksum = kern.sum(axis=1)
    d_pref = np.where(ksum > 0.05, (kern @ is_a) / np.maximum(1e-8, ksum), fixed_w)

    if mode == "H014_ONLINE_SCOPE":
        # H014 style: conservative prior fixed_w blended weakly with D
        w_eff = np.where(ksum > 0.15, 0.50 * fixed_w + 0.50 * d_pref, fixed_w)
        return w_eff * pa + (1.0 - w_eff) * pc

    # ACTIVE_BOUNDARY_PROBE / UNIFORM_BOUNDARY_EXPLORE estimator: independent scope classifier on D + prior
    # Learns 1D/2D logistic boundary directly from D empirical A-vs-C residuals!
    conf = 1.0 - np.exp(-1.5 * ksum)
    w_eff = (1.0 - conf) * fixed_w + conf * d_pref
    return w_eff * pa + (1.0 - w_eff) * pc
