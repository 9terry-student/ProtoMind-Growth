"""NOUS-LCN-1 closed-form function cells, forward (prequential-style) cross-validation and function-level relaxation
selection for knowledge-conditioned representations (CORE; never imports world / evaluator code).

Function cell F (formed from experience):  y(t+1) = a y(t) + c + k * leak_q(x)(t) + e,  leak_q = (1-q)/(1-qL).
q is the cell's knowledge (profile likelihood over a grid, Laplace information from the curvature); (a, c, k) are
nuisances refitted in every use (scale and sign of a representation are not identified, k absorbs them).

Function-level falsification (F014-O L8): a knowledge-conditioned representation z_K is tested by the forward prediction
of a function that USES it, never by its own self-consistency. Relaxation candidates (minimal relaxation, scored by
forward CV loss = sum over folds of log held-out NMSE):
  M0     state cell C and function cell F as they are       (F_q o z_K)
  Mfunc  relax the function cell                           (F_q' o z_K, q' refitted)
  Mcell  relax the state cell                              (F_q o w(p')'z, p' searched; w(p') closed-form KC direction)
  Mboth  relax both
  Mfree  knowledge does not apply here                     (free FIR model on the whole representation)
Decision: M0 kept if within margin delta of the best; otherwise the best relaxation; ABSTAIN when the best two
non-M0 candidates are within delta of each other and imply different revisions (unidentifiable here)."""
import numpy as np
from scipy.signal import lfilter
from lcn0 import kcjepa as KJ

QGRID = np.round(np.linspace(0.2, 0.97, 78), 4)
PGRID = np.round(np.linspace(0.3, 0.97, 35), 4)


def leak(x, q):
    return lfilter([1 - q], [1, -q], x, axis=-1)


def fir(z, L=16):
    E, T = z.shape; P = np.zeros((E, T, L))
    for k in range(L):
        P[:, k:, k] = z[:, :T - k]
    return P


def design(F, Y):
    """rows t = 0..T-1: [1, y(t), F(t)] -> y(t+1)."""
    E, T1, f = F.shape; T = T1 - 1
    X = np.concatenate([np.ones((E, T, 1)), Y[:, :T, None], F[:, :T]], 2).reshape(E * T, -1)
    return X, Y[:, 1:].reshape(-1)


def ridge_gcv(X, y, lams=(1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5)):
    mu, sd = X.mean(0), X.std(0) + 1e-9; sd[0] = 1; mu[0] = 0; Xs = (X - mu) / sd; best = None
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False); uy = U.T @ y
    for lam in lams:
        d = s / (s ** 2 + lam); b = Vt.T @ (d * uy); r = y - Xs @ b; df = float(np.sum(s ** 2 / (s ** 2 + lam)))
        g = float(r @ r) / max((len(y) - df) ** 2, 1e-9)
        if best is None or g < best[0]:
            best = (g, b)
    return lambda Xn: ((Xn - mu) / sd) @ best[1]


def ols(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; return lambda Xn: Xn @ b


# ----------------------------------------------------------------------------- function cell formation
def fit_function_cell(x, Y):
    """Core forms F from a signal x (E, T+1) believed to be the cause and the observed target Y (E, T+1)."""
    ll = []
    for q in QGRID:
        X, y = design(leak(x, q)[:, :, None], Y); b = np.linalg.lstsq(X, y, rcond=None)[0]; s = float(((y - X @ b) ** 2).sum())
        ll.append(-0.5 * len(y) * np.log(s / len(y)))
    ll = np.array(ll); i = int(np.argmax(ll)); q = float(QGRID[i])
    if 0 < i < len(QGRID) - 1:
        h = QGRID[1] - QGRID[0]; J = max(-(ll[i + 1] - 2 * ll[i] + ll[i - 1]) / h ** 2, 1e-6)
    else:
        J = 1e-6
    return dict(q=q, J=float(J), ll=ll.tolist())


# ----------------------------------------------------------------------------- models and forward CV
def feats_of(kind, Z, O=None, q=None, w=None):
    """kind: 'F' (leak_q of a 1-d signal), 'FIR1' (FIR of a 1-d signal), 'FIRz' (FIR of all z dims), 'FIRraw'
    (lifted raw sensors o, o^2)."""
    if kind == "F":
        return leak(Z, q)[:, :, None]
    if kind == "FIR1":
        return fir(Z)
    if kind == "FIRz":
        return np.concatenate([fir(Z[:, :, i]) for i in range(Z.shape[2])], 2)
    if kind == "FIRraw":
        O2 = np.concatenate([O, O ** 2], 2); return np.concatenate([fir(O2[:, :, i]) for i in range(O2.shape[2])], 2)
    raise ValueError(kind)


def _fitter(kind):
    return ols if kind == "F" else ridge_gcv


def nmse(kind, Ftr, Ytr, Fte, Yte):
    X, y = design(Ftr, Ytr); Xt, yt = design(Fte, Yte); f = _fitter(kind)(X, y)
    return float(((f(Xt) - yt) ** 2).mean() / max(yt.var(), 1e-12))


def folds(E, T1):
    """2-fold forward CV: episode split when E >= 2, else time halves (each half predicts the other)."""
    if E >= 2:
        a, b = slice(0, E // 2), slice(E // 2, E); return [((a, slice(None)), (b, slice(None))), ((b, slice(None)), (a, slice(None)))]
    h = T1 // 2
    return [((slice(None), slice(0, h + 1)), (slice(None), slice(h, T1))), ((slice(None), slice(h, T1)), (slice(None), slice(0, h + 1)))]


def cv_loss(kind, F, Y):
    """sum over folds of log held-out NMSE for precomputed features F (E, T+1, f)."""
    tot = 0.0
    for tr, te in folds(F.shape[0], F.shape[1]):
        tot += np.log(nmse(kind, F[tr], Y[tr], F[te], Y[te]))
    return float(tot)


def cv_q(x, Y):
    """function relaxation: q refitted inside each training fold (honest CV of the relaxed model)."""
    tot = 0.0
    for tr, te in folds(x.shape[0], x.shape[1]):
        q = fit_function_cell(x[tr], Y[tr])["q"]
        tot += np.log(nmse("F", leak(x[tr], q)[:, :, None], Y[tr], leak(x[te], q)[:, :, None], Y[te]))
    return float(tot)


def cv_cell(Zu, Au, m, Z, Y, q, refit_q=False, grid=PGRID):
    """state-cell relaxation: for every p' the closed-form KC direction w(p') in the representation (unlabelled data
    Zu, Au) gives u = w'Z; p' is chosen INSIDE each training fold (honest CV). Returns (cv, p_star_full, u_star)."""
    W = {float(p): KJ.kc_direction(Zu, Au, m, float(p))[0] for p in grid}
    tot = 0.0
    for tr, te in folds(Z.shape[0], Z.shape[1]):
        best = None
        for p, w in W.items():
            u = Z @ w; qq = fit_function_cell(u[tr], Y[tr])["q"] if refit_q else q
            l = np.log(nmse("F", leak(u[tr], qq)[:, :, None], Y[tr], leak(u[tr], qq)[:, :, None], Y[tr]))
            if best is None or l < best[0]:
                best = (l, p, qq)
        u = Z @ W[best[1]]
        tot += np.log(nmse("F", leak(u[tr], best[2])[:, :, None], Y[tr], leak(u[te], best[2])[:, :, None], Y[te]))
    best = None                                                             # final choice on all labelled data
    for p, w in W.items():
        u = Z @ w; qq = fit_function_cell(u, Y)["q"] if refit_q else q
        l = np.log(nmse("F", leak(u, qq)[:, :, None], Y, leak(u, qq)[:, :, None], Y))
        if best is None or l < best[0]:
            best = (l, p, qq)
    return float(tot), best[1], best[2]


def relaxation_select(zK, Z, Zu, Au, m, Y, q, delta=2 * np.log(1.1)):
    """function-level minimal relaxation selection for a knowledge fibre zK (E, T+1) inside representation Z
    (E, T+1, d). Returns dict(scores, choice, fired, abstain, p_star, q_star)."""
    sc = {}
    sc["M0"] = cv_loss("F", feats_of("F", zK, q=q), Y)
    sc["Mfunc"] = cv_q(zK, Y)
    sc["Mcell"], p_star, _ = cv_cell(Zu, Au, m, Z, Y, q)
    sc["Mboth"], p_star2, q_star2 = cv_cell(Zu, Au, m, Z, Y, q, refit_q=True)
    sc["Mfree"] = cv_loss("FIRz", feats_of("FIRz", Z), Y)
    best = min(sc, key=sc.get); fired = sc["M0"] - sc[best] > delta
    choice = "M0"; abstain = False
    if fired:
        alt = sorted((v, k) for k, v in sc.items() if k != "M0")
        choice = alt[0][1]
        if len(alt) > 1 and alt[1][0] - alt[0][0] < delta and {alt[0][1], alt[1][1]} not in ({"Mcell", "Mboth"},):
            abstain = True                                                 # two different revisions explain equally well
    fq = fit_function_cell(zK, Y)["q"]
    return dict(scores=sc, choice=choice, fired=bool(fired), abstain=bool(abstain), p_star=float(p_star),
                p_star_both=float(p_star2), q_star_both=float(q_star2), q_refit=float(fq))


# ----------------------------------------------------------------------------- new knowledge from a representation
def latent_cells(Zu, Au, m, exclude=None, lo=0.3, hi=0.97, sep=0.08, p_known=(), stab=0.04):
    """representation -> knowledge: fit a latent VAR(1) with action input on the representation, eigen-decompose the
    transition, keep real, split-half-stable components (|lambda_A - lambda_B| < stab) whose pole lies in (lo, hi), is
    separated from known cells by > sep and whose series is not the existing knowledge fibre (|corr| < 0.5 with
    `exclude`). Each candidate becomes a HOLD state cell (CORE_GENERATED; lineage = the unlabelled episodes)."""
    E = Zu.shape[0]

    def var_eigs(Z, A):
        o0 = Z[:, :-1].reshape(-1, Z.shape[2]); o1 = Z[:, 1:].reshape(-1, Z.shape[2]); a = np.eye(m)[A[:, :Z.shape[1] - 1].reshape(-1)]
        X = np.c_[np.ones(len(o0)), o0, a]; B = np.linalg.lstsq(X, o1, rcond=None)[0]; M = B[1:1 + Z.shape[2]].T
        lam, V = np.linalg.eig(M); L = np.linalg.inv(V); return lam, L
    lam, L = var_eigs(Zu, Au)
    if E >= 2:
        lamA, _ = var_eigs(Zu[:E // 2], Au[:E // 2]); lamB, _ = var_eigs(Zu[E // 2:], Au[E // 2:])
    else:
        h = Zu.shape[1] // 2; lamA, _ = var_eigs(Zu[:, :h], Au[:, :h]); lamB, _ = var_eigs(Zu[:, h:], Au[:, h:])
    out = []
    for i, l in enumerate(lam):
        if abs(l.imag) > 1e-6 or not lo < l.real < hi:
            continue
        lr = float(l.real); dA = np.min(np.abs(lamA - lr)); dB = np.min(np.abs(lamB - lr))
        if max(dA, dB) > stab or any(abs(lr - pk) <= sep for pk in p_known):
            continue
        w = np.real(L[i]); u = Zu @ w
        if exclude is not None and abs(np.corrcoef(u.reshape(-1), exclude.reshape(-1))[0, 1]) > 0.5:
            continue
        p, J = KJ.ar1(u)
        # action dependence of the component (F-test style: log RSS ratio with / without action offsets)
        x0 = u[:, :-1].reshape(-1); x1 = u[:, 1:].reshape(-1); a = np.eye(m)[Au[:, :u.shape[1] - 1].reshape(-1)]
        r0 = x1 - np.c_[np.ones(len(x0)), x0] @ np.linalg.lstsq(np.c_[np.ones(len(x0)), x0], x1, rcond=None)[0]
        r1 = x1 - np.c_[x0, a] @ np.linalg.lstsq(np.c_[x0, a], x1, rcond=None)[0]
        lr_act = 0.5 * len(x1) * np.log(float(r0 @ r0) / float(r1 @ r1))
        out.append(dict(pole=lr, w=w.tolist(), p_ar=float(p), J=float(J), stab=float(max(dA, dB)), action=bool(lr_act > np.log(len(x1)))))        # BIC, 2 extra parameters
    out.sort(key=lambda c: -c["J"])
    return out


def f_direction(Z, Y, q):
    """closed-form fibre of a FUNCTION cell inside a representation: the direction w of Z (E, T+1, d) whose leak_q best
    predicts y(t+1) given [1, y(t)] (least squares); returns unit w."""
    lz = leak(np.moveaxis(Z, 2, 1), q); lz = np.moveaxis(lz, 1, 2)
    X, y = design(lz, Y); b = np.linalg.lstsq(X, y, rcond=None)[0][2:]
    return b / (np.linalg.norm(b) + 1e-12)



def relaxation_tension(rel, p_cell, J_p, q_cell, J_q, grid_sd=0.02, z=2.576):
    """exploratory D-X: a CV-preferred relaxation counts as FALSIFICATION only if the relaxed parameter departs from the
    cell's value beyond the cell's own uncertainty (|delta| > z sd); otherwise it is a REFINEMENT (the cell holds; its
    value is updated). Returns dict(falsified, refinement, which)."""
    if not rel["fired"] or rel["abstain"]:
        return dict(falsified=False, refinement=False, which=None)
    ch = rel["choice"]; dp = dq = 0.0
    if ch in ("Mcell", "Mboth"):
        pn = rel["p_star"] if ch == "Mcell" else rel["p_star_both"]; dp = abs(pn - p_cell) / np.sqrt(1.0 / J_p + grid_sd ** 2)
    if ch in ("Mfunc", "Mboth"):
        qn = rel["q_refit"] if ch == "Mfunc" else rel["q_star_both"]; dq = abs(qn - q_cell) / np.sqrt(1.0 / J_q + grid_sd ** 2)
    if ch == "Mfree":
        return dict(falsified=True, refinement=False, which="free")
    fal = max(dp, dq) > z
    return dict(falsified=bool(fal), refinement=bool(not fal), which=("state" if dp >= dq else "function") if fal else None, z_state=float(dp), z_func=float(dq))
