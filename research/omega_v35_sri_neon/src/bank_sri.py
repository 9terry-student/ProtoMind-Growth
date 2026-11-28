"""Structure bank: several autonomously formed structures with evidence-based scope selection.

A structure j is a frozen subspace B_j of a representation kind. Its Gaussian prior on task
coefficients is w ~ N(mu_j, s^2 P_j^-1), P_j = 6(I-B_jB_j^T) + 0.15 B_jB_j^T (v3.4 Frame).
Direct learning is the isotropic prior 0.25 I. Given n observations of a context the marginal
likelihood of each prior is closed form; s^2 is integrated with a Jeffreys prior. Selection rules:
  bma  : posterior-weighted prediction (prior mass 1/2 on Direct, 1/2 shared by structures)
  hard : posterior argmax
  loo  : minimum closed-form leave-one-out error
No rule receives a task, regime or group identifier."""
import common_sri  # noqa: F401  (path setup)
from dataclasses import dataclass
import numpy as np

from core_csi import Frame, reg, mse
from world_csi import design, dims, KINDS

DIRECT = .25


def frame_precision(basis):
    p = basis @ basis.T
    return 6 * (np.eye(len(p)) - p) + .15 * p


@dataclass
class Cand:
    label: str
    kind: str
    P: np.ndarray
    mu: np.ndarray | None = None
    frame: Frame | None = None
    feat: object = None  # optional callable representation (learned / random)

    def Z(self, x):
        return design(x, self.kind) if self.feat is None else self.feat(x)


def direct_cand(kind, feat=None, width=None):
    d = dims(kind) if feat is None else width
    return Cand("Direct", kind, np.eye(d) * DIRECT, None, None, feat)


def direct_cands(feat=None, width=None):
    """Evidence-chosen direct learning over the three inherited dictionaries (no structure)."""
    if feat is not None:
        return [direct_cand("learned", feat, width)]
    return [Cand("Direct", k, np.eye(dims(k)) * DIRECT) for k in KINDS]


def frame_cand(frame, label=None, feat=None):
    return Cand(label or frame.key, frame.kind, frame_precision(frame.basis), None, frame, feat)


def log_evidence(Z, y, P, mu=None):
    n = len(y)
    if n == 0:
        return 0.
    r = y if mu is None else y - Z @ mu
    G = np.linalg.solve(P, Z.T)
    C = np.eye(n) + Z @ G
    sign, logdet = np.linalg.slogdet(C)
    q = float(r @ np.linalg.solve(C, r))
    return -.5 * n * np.log(max(q, 1e-12)) - .5 * logdet


def fit(c, Z, y):
    if c.mu is None:
        return reg(Z, y, c.P)
    return np.linalg.solve(Z.T @ Z + c.P, Z.T @ y + c.P @ c.mu)


def loo_error(c, Z, y):
    n = len(y)
    if n < 3:
        return np.inf
    A = np.linalg.solve(Z.T @ Z + c.P, Z.T)
    H = Z @ A
    w = fit(c, Z, y)
    e = (y - Z @ w) / np.maximum(1 - np.diag(H), 1e-6)
    return float(np.mean(e ** 2))


def scoped(cands, x, y, q, mode="bma", extra_q=()):
    """Return predictions for q (and any extra query sets) plus weights and diagnostics."""
    m = len(cands)
    if len(y) == 0:
        zeros = np.zeros(len(q))
        w = np.zeros(m); w[0] = 1.
        return zeros, [np.zeros(len(e)) for e in extra_q], w
    preds, extra, ev, loo = [], [], [], []
    nstruct = max(1, sum(c.label != "Direct" for c in cands))
    ndirect = max(1, sum(c.label == "Direct" for c in cands))
    for c in cands:
        Z = c.Z(x)
        w = fit(c, Z, y)
        preds.append(c.Z(q) @ w)
        extra.append([c.Z(e) @ w for e in extra_q])
        prior = np.log(.5 / ndirect) if c.label == "Direct" else np.log(.5 / nstruct)
        if all(cc.label != "Direct" for cc in cands):
            prior = -np.log(m)
        ev.append(log_evidence(Z, y, c.P, c.mu) + prior)
        if mode == "loo":
            loo.append(loo_error(c, Z, y))
    ev = np.array(ev)
    if mode == "bma":
        wts = np.exp(ev - ev.max()); wts /= wts.sum()
    elif mode == "hard":
        wts = np.zeros(m); wts[int(np.argmax(ev))] = 1.
    elif mode == "loo":
        wts = np.zeros(m)
        if np.all(~np.isfinite(loo)):
            wts[int(np.argmax(ev))] = 1.
        else:
            wts[int(np.argmin(loo))] = 1.
    else:
        raise ValueError(mode)
    P = np.stack(preds)
    out = wts @ P
    ex = [wts @ np.stack([e[i] for e in extra]) for i in range(len(extra_q))]
    return out, ex, wts


# ------------------------------------------------------------------ discovery of several structures
def k_subspaces(F, K, r, tau=.5, iters=15):
    """Unsupervised K-subspace clustering of segment coefficient vectors with an outlier class.
    Assignment uses the direction (residual energy fraction) so weak and strong segments of one
    structure are grouped together; each basis is the SVD of the raw (unnormalised) member rows, so
    better-determined segments carry more weight. Returns bases and labels (-1 = no structure)."""
    S, D = F.shape
    if S < r + 1:
        return [], -np.ones(S, int)
    X = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)

    def basis(rows):
        return np.linalg.svd(rows, full_matrices=False)[2][:r].T

    def resid(Bs):
        return np.stack([1 - np.sum((X @ B) ** 2, 1) for B in Bs])
    bases = [basis(F)]
    for _ in range(1, K):
        res = resid(bases).min(0)
        far = np.argsort(-res)[:max(r + 1, S // K)]
        bases.append(basis(F[far]))
    labels = -np.ones(S, int)
    for _ in range(iters):
        res = resid(bases)
        new = np.argmin(res, 0)
        new[res.min(0) > tau] = -1
        nb = [basis(F[new == j]) for j in range(len(bases)) if np.sum(new == j) >= r + 1]
        if not nb:
            return [], -np.ones(S, int)
        if len(nb) == len(bases) and np.array_equal(new, labels):
            break
        bases, labels = nb, new
    res = resid(bases)
    labels = np.argmin(res, 0)
    labels[res.min(0) > tau] = -1
    return bases, labels


def bank_frames(F, kind, K, r, created, parents=None):
    bases, labels = k_subspaces(F, K, r)
    frames = []
    for j, B in enumerate(bases):
        Bf = B.copy(); Bf.flags.writeable = False
        frames.append(Frame(kind, Bf, created, None if parents is None else parents(Bf)))
    return frames, labels


def iso_lambda(frame, Z):
    """Scalar ridge with the same design effective degrees of freedom (v3.4 Guard construction)."""
    gram = Z.T @ Z
    P = frame_precision(frame.basis)
    df = float(np.trace(np.linalg.solve(gram + P, gram)))
    v = np.maximum(0, np.linalg.eigvalsh(gram))
    low, high = 1e-8, 1e5
    for _ in range(32):
        mid = np.sqrt(low * high)
        if float(np.sum(v / (v + mid))) > df:
            low = mid
        else:
            high = mid
    return np.sqrt(low * high)


def iso_cands(cands, x):
    """Orientation-free twin: each structure replaced by its df-matched isotropic ridge on these x."""
    out = []
    for c in cands:
        if c.frame is None:
            out.append(c)
        else:
            lam = iso_lambda(c.frame, c.Z(x))
            out.append(Cand("iso:" + c.label, c.kind, np.eye(c.P.shape[0]) * lam, None, None, c.feat))
    return out


def loso_bank_score(segments, kind, K, r, source="fits", nfit=8, ntest=16, mode="bma"):
    """Leave-one-segment-out: rebuild the bank without the held segment and learn the held segment
    from its first nfit observations. Returns mean gain over Direct and over the orientation-free twin."""
    F = np.stack([s[source][kind] for s in segments])
    g_direct, g_orient, used = [], [], []
    for i, s in enumerate(segments):
        rest = np.delete(F, i, axis=0)
        frames, _ = bank_frames(rest, kind, K, r, -1)
        if not frames:
            return None
        x, y = s["x"], s["y"]
        tx, ty, qx, qy = x[:nfit], y[:nfit], x[-ntest:], y[-ntest:]
        dc = direct_cands()
        cands = dc + [frame_cand(f, f"S{j}") for j, f in enumerate(frames)]
        p_bank, _, w = scoped(cands, tx, ty, qx, mode)
        p_dir = scoped(dc, tx, ty, qx, mode)[0]
        fc = cands[len(dc):]
        p_struct = scoped(fc, tx, ty, qx, mode)[0]
        p_iso = scoped(iso_cands(fc, tx), tx, ty, qx, mode)[0]
        e = mse(p_bank, qy)
        g_direct.append(mse(p_dir, qy) - e)
        g_orient.append(mse(p_iso, qy) - mse(p_struct, qy))
        used.append(float(1 - w[:len(dc)].sum()))
    return {"gain_direct": float(np.mean(g_direct)), "gain_orient": float(np.mean(g_orient)),
            "structure_weight": float(np.mean(used)), "per_segment_orient": g_orient}


# ------------------------------------------------------------------ prospective activation with lifetime error spending
def sign_threshold(attempt, m=12, alpha=.05):
    """Smallest k with P(Bin(m,1/2) >= k) <= alpha/(attempt(attempt+1)). Under the conditional null
    'P(bank beats its orientation-free twin on a packet | past) <= 1/2' the count of wins is
    stochastically dominated by Bin(m,1/2), so summing the spent levels bounds the probability of
    any null activation in a life by alpha."""
    from math import comb
    level = alpha / (attempt * (attempt + 1))
    for k in range(m + 1):
        if sum(comb(m, j) for j in range(k, m + 1)) / 2 ** m <= level:
            return k
    return m + 1
