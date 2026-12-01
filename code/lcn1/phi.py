"""NOUS-LCN-1 phi-level learners (Study C; CORE: never imports world / evaluator code).

A function family is learned as a cell with chart chi = (rho, omega, z) of a resonance mechanism (cell TYPE is a
HUMAN_SPECIFIED_PRIOR computational tool, as the LTI algebra in LCN-0). What is CORE_GENERATED here:
  * family cells (chi_hat, Laplace covariance) learned from experience;
  * phi-cells: learners OVER family cells. A phi-cell is a linear-Gaussian dependence model among chart coordinates,
        omega ~ N(m_w, s_w^2),  rho | omega ~ N(b0 + b1 omega + b2 omega^2, s_r^2),  z | rho, omega ~ N(c0 + c1 rho cos omega + c2 omega, s_z^2)
    where EVERY conditional's regressor set is selected by evidence (BIC) from {constant} up to the full set - so 'no law'
    (independent coordinates) is one of the models; coefficients and noise are learned from the stored families
    (Bayesian linear regression predictive, parameter uncertainty included). The regressor dictionary is generic (a
    computational type, HSP); which dependence exists, its form among the dictionary and its coefficients are learned.
  * phi-mixture: Chinese-restaurant-process over phi-cells; a family that is poorly predicted by every existing
    phi-cell opens a new one (a NEW generative principle = a new learner over learners).
Priors offered to a new family's learner (all mixed with a 10% 'relax' uniform component):
  fresh (uniform) | reuse (mixture of stored family cells) | phi_single | phi_mixture.
Learning a family from data: profile likelihood (nuisances a, c, k by OLS) + log prior, L-BFGS-B from the prior's
modes and two generic starts; evaluation counts are returned (cost accounting)."""
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

BOX = np.array([[0.5, 0.995], [0.1, 1.5], [-0.9, 0.95]]); VOL = float(np.prod(BOX[:, 1] - BOX[:, 0]))
COUNT = {"evals": 0, "fits": 0}


def mech(x, rho, om, z):
    a1, a2 = 2 * rho * np.cos(om), -rho ** 2; g = (1 - a1 - a2) / max(1 - z, 1e-3)
    return lfilter(g * np.array([1.0, -z]), [1.0, -a1, -a2], x, axis=-1)


def prof_ll(chi, x, y):
    COUNT["evals"] += 1
    M = mech(x, *chi); E, T1 = y.shape
    X = np.stack([np.ones((E, T1 - 1)), y[:, :-1], M[:, :-1]], 2).reshape(-1, 3); yy = y[:, 1:].reshape(-1)
    b = np.linalg.lstsq(X, yy, rcond=None)[0]; s = float(((yy - X @ b) ** 2).sum()); return -0.5 * len(yy) * np.log(s / len(yy))


def nmse(chi, x, y, xt, yt):
    E, T1 = y.shape; M = mech(x, *chi); Mt = mech(xt, *chi)
    X = np.stack([np.ones((E, T1 - 1)), y[:, :-1], M[:, :-1]], 2).reshape(-1, 3); b = np.linalg.lstsq(X, y[:, 1:].reshape(-1), rcond=None)[0]
    Xt = np.stack([np.ones(yt[:, :-1].shape), yt[:, :-1], Mt[:, :-1]], 2).reshape(-1, 3); r = yt[:, 1:].reshape(-1)
    return float(((Xt @ b - r) ** 2).mean() / r.var())


# ------------------------------------------------------------------ priors
class Prior:
    """log density on the chart = log( sum_k w_k N(chi; m_k, S_k) + w_relax / VOL ), weights absolute, w_relax = 1 - sum w_k."""
    def __init__(self, comps=()):
        self.comps = [(float(w), np.asarray(m, float), np.asarray(S, float)) for w, m, S in comps if w > 0]
        self.relax = max(1.0 - sum(w for w, _, _ in self.comps), 1e-6)
        if self.comps:
            self._lw = np.array([np.log(w) for w, _, _ in self.comps]); self._M = np.stack([m for _, m, _ in self.comps])
            self._Si = np.stack([np.linalg.inv(S) for _, _, S in self.comps]); self._lz = np.array([-0.5 * np.linalg.slogdet(2 * np.pi * S)[1] for _, _, S in self.comps])

    def logp(self, chi):
        lr = np.log(self.relax / VOL)
        if not self.comps:
            return float(lr)
        d = np.asarray(chi)[None, :] - self._M; q = np.einsum("ki,kij,kj->k", d, self._Si, d)
        return float(np.logaddexp(lr, np.logaddexp.reduce(self._lw + self._lz - 0.5 * q)))

    def modes(self, k=3):
        return [m for w, m, S in sorted(self.comps, key=lambda c: -c[0])[:k]]


def scaled(comps, total):
    s = sum(w for w, _, _ in comps); return [(total * w / s, m, S) for w, m, S in comps] if s > 0 else []


def fit_family(x, y, prior, starts=((0.9, 0.7, 0.3), (0.85, 0.4, -0.2))):
    best = None; COUNT["fits"] += 1
    for s in list(prior.modes()) + [np.array(s_) for s_ in starts]:
        s = np.clip(np.asarray(s, float), BOX[:, 0] + 1e-3, BOX[:, 1] - 1e-3)
        r = minimize(lambda c: -(prof_ll(c, x, y) + prior.logp(c)), s, method="L-BFGS-B", bounds=[tuple(b) for b in BOX], options=dict(maxiter=80))
        if best is None or r.fun < best.fun:
            best = r
    chi = best.x; h = np.array([1e-3, 2e-3, 2e-3]); H = np.zeros((3, 3)); f0 = prof_ll(chi, x, y)
    for i in range(3):                                  # Laplace information of the LIKELIHOOD only (own evidence)
        e = np.zeros(3); e[i] = h[i]; H[i, i] = -(prof_ll(chi + e, x, y) - 2 * f0 + prof_ll(chi - e, x, y)) / h[i] ** 2
    J = np.diag(np.maximum(np.diag(H), 1.0))
    return chi, J


# ------------------------------------------------------------------ phi-cells
def _blr(X, y, lam=1e-2):
    """Bayesian linear regression with weak ridge prior, noise variance by ML; returns (beta, Vb, s2, log evidence BIC)."""
    n, k = X.shape; A = X.T @ X + lam * np.eye(k); beta = np.linalg.solve(A, X.T @ y); r = y - X @ beta
    s2 = max(float(r @ r) / max(n - k, 1), 1e-6); Vb = s2 * np.linalg.inv(A)
    bic = -0.5 * n * np.log(2 * np.pi * max(float(r @ r) / n, 1e-12)) - 0.5 * n - 0.5 * (k + 1) * np.log(max(n, 2))
    return beta, Vb, s2, bic


FEATS = {"rho": [("1", lambda c: np.ones(len(c))), ("w", lambda c: c[:, 1]), ("w2", lambda c: c[:, 1] ** 2)],
         "z": [("1", lambda c: np.ones(len(c))), ("rcw", lambda c: c[:, 0] * np.cos(c[:, 1])), ("w", lambda c: c[:, 1]), ("r", lambda c: c[:, 0])]}


class PhiCell:
    """dependence model over family cells; fitted on the members' chi_hat (CORE_GENERATED)."""
    def __init__(self, chis):
        C = np.asarray(chis); self.n = len(C); self.mw = float(C[:, 1].mean()); self.sw = float(max(C[:, 1].std(), 0.15))
        self.cond = {}
        for tgt, col in (("rho", 0), ("z", 2)):
            best = None; fs = FEATS[tgt]
            for r_ in range(1, len(fs) + 1):
                for idx in _subsets_with_const(len(fs), r_):
                    X = np.stack([fs[i][1](C) for i in idx], 1)
                    if X.shape[1] >= len(C):
                        continue
                    beta, Vb, s2, bic = _blr(X, C[:, col])
                    if best is None or bic > best[0]:
                        best = (bic, idx, beta, Vb, s2)
            self.cond[tgt] = best
        self.law = {t: [FEATS[t][i][0] for i in v[1]] for t, v in self.cond.items()}

    def predict(self, omega):
        """Gaussian prior over chi given omega (Laplace of the chain rule at the predicted rho)."""
        c = np.array([[0.0, omega, 0.0]]); out = []
        _, idx, beta, Vb, s2 = self.cond["rho"]; X = np.stack([FEATS["rho"][i][1](c) for i in idx], 1)[0]
        mr = float(X @ beta); vr = float(s2 + X @ Vb @ X); c[0, 0] = mr
        _, idx, beta, Vb, s2 = self.cond["z"]; X = np.stack([FEATS["z"][i][1](c) for i in idx], 1)[0]
        mz = float(X @ beta); vz = float(s2 + X @ Vb @ X)
        return mr, vr, mz, vz

    def logpred(self, chi):
        mr, vr, mz, vz = self.predict(chi[1])
        return float(-0.5 * (chi[0] - mr) ** 2 / vr - 0.5 * np.log(2 * np.pi * vr) - 0.5 * (chi[2] - mz) ** 2 / vz - 0.5 * np.log(2 * np.pi * vz)
                     - 0.5 * (chi[1] - self.mw) ** 2 / self.sw ** 2 - 0.5 * np.log(2 * np.pi * self.sw ** 2))

    def prior_comps(self, grid=np.linspace(0.15, 1.45, 14)):
        """a mixture over omega of the conditional Gaussians (rho, z | omega) -> components in the full chart."""
        out = []
        ws = np.exp(-0.5 * (grid - self.mw) ** 2 / self.sw ** 2); ws /= ws.sum(); dw = grid[1] - grid[0]
        for w, om in zip(ws, grid):
            mr, vr, mz, vz = self.predict(om)
            out.append((w, np.array([mr, om, mz]), np.diag([vr, (dw / 2) ** 2 + 1e-4, vz])))
        return out


def _subsets_with_const(k, r):
    import itertools
    return [c for c in itertools.combinations(range(k), r) if 0 in c]


def broad_logpred(chi):
    return float(-np.log(VOL))


class PhiMixture:
    """CRP over phi-cells (alpha = 1) with sequential assignment of the stored families. A fitted cell (>= min_members)
    scores a family by its phi predictive; a young cell by a wide kernel around its members (sd 0.04 / 0.4 / 0.3 in
    rho / omega / z: members of one law share rho-structure across omega); the 'new principle' option by the broad
    predictive. The first min_members families bootstrap cell 0. A family poorly predicted by every cell opens a new
    phi-cell (a NEW generative principle: a learner over learners)."""
    KS = np.array([0.04, 0.4, 0.3])

    def __init__(self, chis, alpha=1.0, min_members=3):
        self.cells, self.members = [], []
        for chi in chis:
            chi = np.asarray(chi)
            if not self.members or (len(self.members) == 1 and len(self.members[0]) < min_members):
                if not self.members:
                    self.members.append([]); self.cells.append(None)
                self.members[0].append(chi); k = 0
            else:
                scores = []
                for k, mem in enumerate(self.members):
                    lp = self.cells[k].logpred(chi) if self.cells[k] is not None else _kernel(chi, mem, self.KS)
                    scores.append((np.log(len(mem)) + lp, k))
                best = max(scores + [(np.log(alpha) + broad_logpred(chi), -1)])
                if best[1] < 0:
                    self.members.append([chi]); self.cells.append(None); k = len(self.members) - 1
                else:
                    k = best[1]; self.members[k].append(chi)
            self.cells[k] = PhiCell(self.members[k]) if len(self.members[k]) >= min_members else None
        self.n_cells = len(self.members)

    def prior(self, relax=0.1, alpha=1.0):
        comps = []; N = sum(len(m) for m in self.members)
        for c, mem in zip(self.cells, self.members):
            if c is not None:
                comps += scaled(c.prior_comps(), (1 - relax) * len(mem) / (N + alpha))
        return Prior(comps)                                 # remaining mass: relax + new principle + young cells (uniform)


def _kernel(chi, mem, ks):
    d = (np.asarray(mem) - chi[None, :]) / ks[None, :]
    return float(np.logaddexp.reduce(-0.5 * (d ** 2).sum(1)) - np.log(len(mem)) - np.sum(np.log(np.sqrt(2 * np.pi) * ks)))


def reuse_prior(chis, covs, relax=0.1, psi=np.array([0.01, 0.05, 0.05]) ** 2):
    if not chis:
        return Prior()
    w = (1 - relax) / len(chis); return Prior([(w, np.asarray(c), np.linalg.inv(J) + np.diag(psi)) for c, J in zip(chis, covs)])


def single_prior(chis, relax=0.1):
    """phi_single: ONE phi-cell over all stored families (no mixture)."""
    if len(chis) < 3:
        return Prior()
    return Prior(scaled(PhiCell(chis).prior_comps(), 1 - relax))
