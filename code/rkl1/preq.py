"""Sequential (prequential) code for EVERY move of RKL-1 (CORE). Closed form, incremental.

Rows are grouped into data blocks b = 0..B-1 in arrival order (whole episodes / packets). A split (TR, te) fits on the
blocks TR and predicts block te. Forward splits ({0..v-1}, v), v >= 1, give the prequential (forward-validated) code
    L(D) = (N_v / 2) log( SSE_fwd(D) / N_v ),     N_v = rows of blocks 1..B-1,
i.e. every structural or parametric quantity is charged by how well it predicted data it had not yet seen.
A move M (add a column / a latent block / a distilled operator, swap, delete) is accepted iff
    dL = L(D) - L(D + M) - desc(M) > 0,
desc(M) = description length of the structure (selection index / library prior / operator definition), the only
in-sample quantity. Parameters are never charged by 1/2 log n: their cost is paid by forward prediction.
The 2-fold cross-fit of RKL-0 is the special case B = 2, splits ({0},1), ({1},0) (crit "mix").

Incremental single-column gains: per block keep D'D, D'y, D'C, C'C, C'y; for a split, with G = (D'D)_TR + lam I,
    gamma_c = (v_c - u_c' G^-1 h) / (s_c - u_c' G^-1 u_c),   e_c = e_D - gamma_c (c_te - D_te G^-1 u_c)
(Schur complement of the bordered normal equations), so all candidates cost O(n p) each, as the in-sample gain."""
import numpy as np


def episode_blocks(n_units, unit_len, B):
    """row index arrays of B contiguous groups of units (episodes of unit_len rows, or packets with unit_len 1)."""
    edges = np.linspace(0, n_units, min(B, n_units) + 1).round().astype(int)
    return [np.arange(edges[i] * unit_len, edges[i + 1] * unit_len) for i in range(len(edges) - 1)]


def parity_blocks(n_units, unit_len):
    u = np.arange(n_units)
    return [np.concatenate([np.arange(i * unit_len, (i + 1) * unit_len) for i in u[u % 2 == k]]) for k in (0, 1)]


def forward_splits(B):
    return [(list(range(v)), v) for v in range(1, B)]


def cf_splits():
    return [([0], 1), ([1], 0)]


def _ridge_I(G, rel=1e-6):
    p = G.shape[0]
    return G + (rel * np.trace(G) / max(p, 1) + 1e-10) * np.eye(p)


class Splits:
    def __init__(self, bidx, splits):
        self.bidx, self.splits = bidx, splits
        self.Nv = sum(len(bidx[te]) for _, te in splits)
        self.te_rows = np.concatenate([bidx[te] for _, te in splits])


def col_gains(D, y, S, C):
    """forward-validated code gain (nats) of adding each column of C (n, m) to design D (n, p); also SSE(D)."""
    bidx = S.bidx
    DD = [D[ix].T @ D[ix] for ix in bidx]; Dy = [D[ix].T @ y[ix] for ix in bidx]
    DC = [D[ix].T @ C[ix] for ix in bidx]; CC = [np.einsum("ij,ij->j", C[ix], C[ix]) for ix in bidx]
    Cy = [C[ix].T @ y[ix] for ix in bidx]
    sseD = 0.0; sseC = np.zeros(C.shape[1])
    for tr, te in S.splits:
        G = _ridge_I(sum(DD[b] for b in tr)); h = sum(Dy[b] for b in tr)
        U = sum(DC[b] for b in tr); s = sum(CC[b] for b in tr); v = sum(Cy[b] for b in tr)
        Gi = np.linalg.inv(G); beta = Gi @ h; GiU = Gi @ U
        den = s - np.einsum("ij,ij->j", U, GiU) + 1e-9 * s + 1e-12
        ok = den > 1e-8 * (s + 1e-12)
        gam = np.where(ok, (v - U.T @ beta) / np.where(ok, den, 1.0), 0.0)
        ix = bidx[te]; eD = y[ix] - D[ix] @ beta; Ct = C[ix] - D[ix] @ GiU
        sseD += float(eD @ eD)
        sseC += float(eD @ eD) - 2 * gam * (eD @ Ct) + gam ** 2 * np.einsum("ij,ij->j", Ct, Ct)
    return 0.5 * S.Nv * (np.log(max(sseD, 1e-300)) - np.log(np.maximum(sseC, 1e-300))), sseD


def design_sse(D, y, S):
    sse = 0.0
    for tr, te in S.splits:
        rows = np.concatenate([S.bidx[b] for b in tr])
        beta = np.linalg.solve(_ridge_I(D[rows].T @ D[rows]), D[rows].T @ y[rows])
        e = y[S.bidx[te]] - D[S.bidx[te]] @ beta; sse += float(e @ e)
    return sse


def code_gain(sse_old, sse_new, Nv):
    return 0.5 * Nv * (np.log(max(sse_old, 1e-300)) - np.log(max(sse_new, 1e-300)))


# ------------------------------------------------------------------ latent growth (M2), sequential
def _diag_ridge(M, lam_frac):
    d = np.diag(M).copy()
    return M + np.diag(lam_frac * d + 1e-9 * (d.mean() + 1e-12) + 1e-12)


def grow_latent(ev, y, D, descs, gates, S, Ks=(1, 2, 3), lam_frac=0.01, check=None, beam=4):
    """best latent proposal: readout gate g, K lift blocks selected and fitted INSIDE every split (selection uses only
    the split's training blocks), scored by forward-validated code gain minus the selection index.
    returns dict(gate, K, G, descs, W, idx_cost, gains_by_K)."""
    bidx = S.bidx; nb = len(bidx); nd = len(descs); Kmax = min(max(Ks), nd)
    DD = [D[ix].T @ D[ix] for ix in bidx]; Dy = [D[ix].T @ y[ix] for ix in bidx]
    betas = []; sseD = 0.0
    for tr, te in S.splits:
        beta = np.linalg.solve(_ridge_I(sum(DD[b] for b in tr)), sum(Dy[b] for b in tr)); betas.append(beta)
        e = y[bidx[te]] - D[bidx[te]] @ beta; sseD += float(e @ e)
    idx_cost = {K: np.log(len(gates)) + K * np.log(max(nd, 2)) + np.log(len(Ks)) for K in Ks}
    best = None
    for g in gates:
        if check:
            check()
        gv = None if g is None else ev.col(g)
        XX, Xy, XD = [], [], []
        for desc in descs:
            X = ev.block(desc)
            if gv is not None:
                X = X * gv[:, None]
            XX.append([X[ix].T @ X[ix] for ix in bidx]); Xy.append([X[ix].T @ y[ix] for ix in bidx]); XD.append([X[ix].T @ D[ix] for ix in bidx])
        sseK = {K: 0.0 for K in Ks}
        for (tr, te), beta in zip(S.splits, betas):
            sc = np.empty(nd)
            for i in range(nd):
                M = sum(XX[i][b] for b in tr); xr = sum(Xy[i][b] for b in tr) - sum(XD[i][b] for b in tr) @ beta
                sc[i] = xr @ np.linalg.solve(_diag_ridge(M, lam_frac), xr)
            top = np.argsort(-sc)[:Kmax]
            rows = np.concatenate([bidx[b] for b in tr]); ix = bidx[te]
            Xt = np.concatenate([_gated(ev, descs[i], gv) for i in top], 1)
            sizes = [_ncols(ev, descs[i]) for i in top]
            M = Xt[rows].T @ Xt[rows]; r = y[rows] - D[rows] @ beta; xr = Xt[rows].T @ r
            base_pred = D[ix] @ beta
            for K in Ks:
                c = sum(sizes[:K])
                w = np.linalg.solve(_diag_ridge(M[:c, :c], lam_frac), xr[:c])
                e = y[ix] - base_pred - Xt[ix, :c] @ w; sseK[K] += float(e @ e)
        for K in Ks:
            G = code_gain(sseD, sseK[K], S.Nv) - idx_cost[K]
            if best is None or G > best["G"]:
                best = dict(gate=g, K=K, G=float(G), sseD=sseD, sseK=sseK[K])
    # final fit on all rows with the chosen gate and K
    g = best["gate"]; gv = None if g is None else ev.col(g); K = best["K"]
    beta = np.linalg.solve(_ridge_I(D.T @ D), D.T @ y); r = y - D @ beta
    sc = np.empty(nd)
    for i in range(nd):
        X = _gated(ev, descs[i], gv); xr = X.T @ r
        sc[i] = xr @ np.linalg.solve(_diag_ridge(X.T @ X, lam_frac), xr)
    top = np.argsort(-sc)[:K]
    Xt = np.concatenate([_gated(ev, descs[i], gv) for i in top], 1)
    w = np.linalg.solve(_diag_ridge(Xt.T @ Xt, lam_frac), Xt.T @ r)
    Ws, o = [], 0
    for i in top:
        c = _ncols(ev, descs[i]); Ws.append(w[o:o + c]); o += c
    single = []                                        # beam: the top screened blocks, each fitted alone (distillation hypotheses)
    for i in np.argsort(-sc)[:beam]:
        X = _gated(ev, descs[i], gv)
        single.append((descs[i], np.linalg.solve(_diag_ridge(X.T @ X, lam_frac), X.T @ r)))
    best.update(descs=[descs[i] for i in top], W=Ws, idx_cost=float(idx_cost[K]), n_descs=nd, n_gates=len(gates),
                screen_top=[float(sc[i]) for i in top], single=single)
    return best


def _gated(ev, desc, gv):
    X = ev.block(desc)
    return X if gv is None else X * gv[:, None]


def _ncols(ev, desc):
    return len(desc[2]) if desc[0] == "L" else ev.block_full(desc).shape[0]
