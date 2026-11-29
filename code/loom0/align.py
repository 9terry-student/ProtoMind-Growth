"""ALIGN: anchor-free transfer of a learned operator system to a new sensor chart, plus an equivalence test.

The Core only uses (i) its own learned system, (ii) statistics of its own old observations and (iii) the new
observation/action stream. No paired (anchor) observations and no knowledge of the true mixing are used.
Provenance: EXTERNAL_RESEARCH_AGENT design (HUMAN_SPECIFIED_PRIOR).
"""
import numpy as np
from scipy.optimize import least_squares
from .core import kstep_items, nmse


def _mapped_eps(eps, A, q):
    return [dict(O=e["O"] @ A.T + q, A=e["A"]) for e in eps]


def _kstep_resid(pred, mapped, k, sd):
    lift = pred.lift
    out = []
    for e in mapped:
        Psi = lift.eval_episode(e["O"], e["A"])
        T = len(e["A"])
        for j in range(1, k + 1):
            if T - j + 1 <= 0:
                break
            starts = np.arange(0, T - j + 1)
            FA = np.stack([e["A"][starts + i] for i in range(j)], 1)
            oj = pred.rollout(Psi[starts], FA, pred.mode)[:, -1]
            out.append(((oj - e["O"][starts + j]) / sd).ravel() / np.sqrt(k))
    return np.concatenate(out)


def _resid(theta, pred, eps, d, k=3):
    """k-step (1..k) prediction residual in the OLD chart, normalised per dimension by the spread of the mapped
    observations (scale-invariant, so shrinking the map cannot reduce the objective)."""
    A = theta[: d * d].reshape(d, d); q = theta[d * d:]
    mapped = _mapped_eps(eps, A, q)
    sd = np.vstack([e["O"] for e in mapped]).std(0) + 1e-9
    return _kstep_resid(pred, mapped, k, sd)


def moment_init(old_O, new_O):
    mo, mn = old_O.mean(0), new_O.mean(0)
    Co = np.cov(old_O.T) + 1e-6 * np.eye(old_O.shape[1]); Cn = np.cov(new_O.T) + 1e-6 * np.eye(new_O.shape[1])
    Lo = np.linalg.cholesky(Co); Ln = np.linalg.cholesky(Cn)
    return Lo, Ln, mo, mn


def _fit_map(pred, eps, starts, max_nfev, k, d):
    best = None
    for th0 in starts:
        try:
            sol = least_squares(_resid, th0, args=(pred, eps, d, k), method="trf", max_nfev=max_nfev)
        except Exception:
            continue
        c = float(np.mean(sol.fun ** 2))
        if best is None or c < best[0]:
            best = (c, sol.x)
    return best


def align(pred, old_eps, new_eps, rng, n_starts=12, max_nfev=200, k=3):
    """Fit the map on the first part of the new data; judge equivalence prospectively on the held-out part.
    Equivalence statistic = held-out 5-step error in the old chart / the old system's own 5-step error on its
    recent data (both in old-chart units). Returns the map refitted on all new data."""
    from .core import split_eps
    d = pred.lift.d_o
    old_O = np.vstack([e["O"] for e in old_eps]); new_O = np.vstack([e["O"] for e in new_eps])
    Lo, Ln, mo, mn = moment_init(old_O, new_O)
    Lni = np.linalg.inv(Ln)
    starts = []
    for s_ in range(n_starts):
        if s_ == 0:
            R = np.eye(d)
        else:
            Q, Rr = np.linalg.qr(rng.normal(size=(d, d)))
            R = Q @ np.diag(np.sign(np.diag(Rr)))
            if s_ % 2 == 1:
                R = R @ np.diag(np.where(np.arange(d) == 0, -1.0, 1.0))
        A0 = Lo @ R @ Lni
        starts.append(np.concatenate([A0.ravel(), mo - A0 @ mn]))
    tr, va = split_eps([dict(O=e["O"], A=e["A"]) for e in new_eps])
    c_tr, th_tr = _fit_map(pred, tr, starts, max_nfev, k, d)
    ref_eps = old_eps[-max(2, len(new_eps)):]
    sd_old = np.vstack([e["O"] for e in ref_eps]).std(0) + 1e-9
    ref = float(np.mean(_kstep_resid(pred, ref_eps, 5, sd_old) ** 2))
    A_tr = th_tr[: d * d].reshape(d, d); q_tr = th_tr[d * d:]
    held = float(np.mean(_kstep_resid(pred, _mapped_eps(va, A_tr, q_tr), 5, sd_old) ** 2))
    if not np.isfinite(held) or np.linalg.cond(A_tr) > 1e3:
        held = np.inf
    c_all, th = _fit_map(pred, [dict(O=e["O"], A=e["A"]) for e in new_eps], [th_tr] + starts[:2], max_nfev, k, d)
    A = th[: d * d].reshape(d, d); q = th[d * d:]
    return dict(A=A, q=q, resid=c_all, held=held, ref=ref, ratio=held / (ref + 1e-12), A_tr=A_tr, q_tr=q_tr, split=(tr, va))


def heldout_compare(pred, al, fresh_core_factory, k=5):
    """ALIGN v2 gate (added after P2): prospective model comparison on the held-out part of the new data.
    aligned system (map fitted on the training part) vs a fresh Core fitted on the same training part; both scored by
    k-step error in NEW-chart units. Accept transfer iff the aligned system is better."""
    tr, va = al["split"]
    A, q = al["A_tr"], al["q_tr"]
    Ai = np.linalg.inv(A)
    sd = np.vstack([e["O"] for e in va]).std(0) + 1e-9
    def aligned_err():
        errs = []
        for e in va:
            Om = e["O"] @ A.T + q
            Psi = pred.lift.eval_episode(Om, e["A"])
            T = len(e["A"])
            for j in range(1, min(k, T) + 1):
                st = np.arange(0, T - j + 1)
                FA = np.stack([e["A"][st + i] for i in range(j)], 1)
                o_old = pred.rollout(Psi[st], FA)[:, -1]
                o_new = (o_old - q) @ Ai.T
                errs.append((((o_new - e["O"][st + j]) / sd) ** 2).ravel())
        return float(np.mean(np.concatenate(errs)))
    core = fresh_core_factory()
    for e in tr:
        core.observe_episode(dict(O=e["O"], A=e["A"], prop=np.ones(len(e["A"]))))
    fp = core.checkpoint()
    errs = []
    for e in va:
        Psi = core.lift.eval_episode(e["O"], e["A"])
        T = len(e["A"])
        for j in range(1, min(k, T) + 1):
            st = np.arange(0, T - j + 1)
            FA = np.stack([e["A"][st + i] for i in range(j)], 1)
            o = fp.rollout(Psi[st], FA)[:, -1]
            errs.append((((o - e["O"][st + j]) / sd) ** 2).ravel())
    fresh = float(np.mean(np.concatenate(errs)))
    ae = aligned_err()
    return dict(aligned_heldout=ae, fresh_heldout=fresh, accept=bool(ae < fresh))


class AlignedPredictor:
    """Wraps an old-chart predictor: new obs -> old chart -> rollout -> back to new chart."""

    def __init__(self, core_pred, lift, A, q):
        self.p, self.lift, self.A, self.q = core_pred, lift, A, q
        self.Ai = np.linalg.inv(A)

    def predict(self, ev):
        cO = ev["ctxO"] @ self.A.T + self.q
        P0 = np.array([self.lift.eval_episode(O, Ac)[-1] for O, Ac in zip(cO, ev["ctxA"])])
        out = self.p.rollout(P0, ev["futA"])
        return (out - self.q) @ self.Ai.T


def intertwiner_linear(Kfull, P, Act, Pn):
    """Linear intertwiner for systems whose lift is [1, o] (R002 V1). Kfull[b] is the (d, d) transition matrix
    (row 0 = constant). Solves m_i + M_i.o' - sum_j K_ij (m_j + M_j.o) = K_i0 for M = [[1,0],[m, Mss]]
    mapping the target chart to the source chart. Linear in (m, Mss)."""
    d = P.shape[1]; ds = d - 1
    rows, rhs = [], []
    for t in range(len(P)):
        K = Kfull[Act[t]]
        o, on = P[t, 1:], Pn[t, 1:]
        for i in range(1, d):
            r = np.zeros(ds + ds * ds)
            r[i - 1] += 1.0
            r[ds + (i - 1) * ds: ds + i * ds] += on
            for j in range(1, d):
                r[j - 1] -= K[i, j]
                r[ds + (j - 1) * ds: ds + j * ds] -= K[i, j] * o
            rows.append(r); rhs.append(K[i, 0])
    sol, res, rank, _ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    M = np.eye(d)
    M[1:, 0] = sol[:ds]
    M[1:, 1:] = sol[ds:].reshape(ds, ds)
    return M, int(rank)
