"""NOUS-LCN-0 knowledge-conditioned JEPA (closed form, CORE; never imports world / evaluator code).

Representation <-> knowledge loop (PR003-02 sec. 8, prop. 11):
  * a STATE CELL (type 'pole', AR(1) dynamics of a latent cause) is formed by the Core from data where the cause was
    instrumented (Laplace belief, information J, lineage = that context);
  * in a new context with unknown sensor mixing, the cell selects a latent direction
        w* = argmin_w  w' R_cell w / w' R_free w,
    R_cell = Cov(o_{t+1} - p o_t), R_free = Cov(o_{t+1} - B o_t - G a_t) (full VAR(1) with action input);
    ratio 1 is attained only by a source with pole p (linear-Gaussian mixing) - a passive cause becomes identifiable
    through knowledge;
  * representation -> knowledge: the cell's pole is re-estimated on z = w*' o; the tension e-value compares it with the
    cell. LINEAGE: z was selected WITH the cell, so its estimate is not independent evidence FOR the cell (selection
    makes it agree); it is still a valid FALSIFIER (if the cell is wrong, z is another source or a mixture whose pole
    differs). LCN-0 therefore never commits z-evidence as own evidence (ablation 'nolineage' does, and drifts);
  * fixed-point iteration (pole <- AR(z), w <- argmin ratio) is used only to REFINE a cell that passed the tension test.
Baselines: passive JEPA (most predictable direction), action-excess (QJEPA R1: largest action-explained variance).
Provenance: EXTERNAL_RESEARCH_AGENT computational tool; cells are CORE_GENERATED."""
import numpy as np
from scipy.linalg import eigh
from .cells import hedge, gauss_logpdf


def ar1(x):
    """AR(1) pole of a (E, T) signal with intercept per episode; returns (p, J) with J = Laplace information of p."""
    x0 = x[:, :-1] - x[:, :-1].mean(1, keepdims=True); x1 = x[:, 1:] - x[:, 1:].mean(1, keepdims=True)
    sxx = float((x0 ** 2).sum()); p = float((x0 * x1).sum() / max(sxx, 1e-12)); r = x1 - p * x0
    s2 = float((r ** 2).sum()) / max(r.size - 1, 1); return p, sxx / max(s2, 1e-12)


def form_state_cell(lib, x, ctx, how="instrumented"):
    """Core forms a state cell from an instrumented signal x (E, T): own evidence (p, J), lineage = ctx."""
    p, J = ar1(x)
    cid = lib.new_cell("pole", [p], ctx, how=how)
    lib.commit(cid, ctx, 0, [p], np.array([[J]]), ["state"], dict(ctx=ctx, how=how), own=True)
    return cid, p, J


def _cov(M):
    M = M - M.mean(0); return M.T @ M / max(len(M) - 1, 1)


def _pairs(O, A, m):
    o0 = O[:, :-1].reshape(-1, O.shape[2]); o1 = O[:, 1:].reshape(-1, O.shape[2])
    a = np.eye(m)[A[:, :O.shape[1] - 1].reshape(-1)] if A is not None else np.zeros((len(o0), 0))
    return o0, o1, a


def free_residual_cov(O, A, m):
    o0, o1, a = _pairs(O, A, m); X = np.c_[np.ones(len(o0)), o0, a]
    B = np.linalg.lstsq(X, o1, rcond=None)[0]; return _cov(o1 - X @ B)


def kc_direction(O, A, m, p, ridge=1e-6):
    """generalised eigenproblem: smallest eigenvalue of R_cell w = lam R_free w. Returns (w, lam)."""
    o0, o1, _ = _pairs(O, A, m)
    Rc = _cov(o1 - p * o0); Rf = free_residual_cov(O, A, m); d = Rf.shape[0]
    lam, V = eigh(Rc + ridge * np.eye(d), Rf + ridge * np.eye(d))
    w = V[:, 0]; return w / np.linalg.norm(w), float(lam[0])


def passive_direction(O, ridge=1e-6):
    """passive JEPA (max one-step predictability): argmin w' R_free w / w' Sigma w."""
    S = _cov(O.reshape(-1, O.shape[2])); Rf = free_residual_cov(O, None, 0); d = S.shape[0]
    lam, V = eigh(Rf + ridge * np.eye(d), S + ridge * np.eye(d)); w = V[:, 0]; return w / np.linalg.norm(w)


def action_excess_direction(O, A, m, ridge=1e-6):
    """QJEPA R1 action-excess: argmax w' (Sigma_marg - mean Sigma_cond|a) w / w' Sigma w (one-step-ahead)."""
    o1 = O[:, 1:].reshape(-1, O.shape[2]); a = A[:, :O.shape[1] - 1].reshape(-1)
    S = _cov(o1); Sc = sum(_cov(o1[a == k]) * np.mean(a == k) for k in range(m) if np.sum(a == k) > 2)
    d = S.shape[0]; lam, V = eigh(S - Sc + ridge * np.eye(d), S + ridge * np.eye(d)); w = V[:, -1]; return w / np.linalg.norm(w)


def tension_pole(lib, cid, p_hat, J_hat, tau=0.05):
    """hedged Gaussian-mixture e-value of a representation-side estimate against the cell's branch."""
    b = lib.cells[cid]["branches"][0]; v = 1.0 / J_hat + np.atleast_2d(b["V"])[0, 0]
    return hedge(gauss_logpdf([p_hat], b["mu"], [[v + tau ** 2]]) - gauss_logpdf([p_hat], b["mu"], [[v]]))


def kc_loop(O, A, m, lib, cid, alpha=0.01, iters=8, lineage_strict=True):
    """knowledge -> representation -> knowledge. Returns dict(w, z, p_cell, p_hat, log_e, fired, refined_p, iters)."""
    c = lib.cells[cid]; p = float(c["branches"][0]["mu"][0])
    w, lam = kc_direction(O, A, m, p); z = O @ w; p_hat, J = ar1(z)
    le = tension_pole(lib, cid, p_hat, J); fired = le >= np.log(1 / alpha)
    out = dict(p_cell=p, p_hat=p_hat, log_e=le, fired=bool(fired), lam=lam)
    if fired:                                   # the cell does not hold in this representation context: do not use it
        out.update(w=None, z=None, used=False)
        return out
    pp = p; it = 0
    for it in range(iters):                     # refine (fixed point); a refinement, NOT evidence for the cell
        w2, _ = kc_direction(O, A, m, pp); p2, _ = ar1(O @ w2)
        if abs(p2 - pp) < 1e-4:
            w = w2; pp = p2; break
        w, pp = w2, p2
    out.update(w=w, z=O @ w, refined_p=pp, iters=it + 1, used=True)
    if not lineage_strict:                      # ablation: circular evidence committed as own evidence
        ctx = max(e["ctx"] for e in c["ledger"]) + 1 if c["ledger"] else 1
        lib.commit(cid, ctx, 0, [pp], np.array([[ar1(O @ w)[1]]]), ["repr"], dict(ctx=ctx, how="representation"), own=True)
    return out
