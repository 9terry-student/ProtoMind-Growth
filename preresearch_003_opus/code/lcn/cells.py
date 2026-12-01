"""NOUS-LCN minimal closed-form learner-cell library (Architecture Preresearch 003, Opus). CORE: never imports worlds /
evaluators / prototype drivers.

A LEARNER CELL is not a stored value but a pair (belief, update rule) with an evidence ledger:
  belief      q(theta) = N(mu, Lam^-1)                 (knowledge, Laplace / information form)
  evidence    list of (lineage id, info J, info-weighted estimate h)  -- only OWN data, lineage-disjoint
  prior       borrowed belief (from another cell / life / transfer): used for prediction and as the prior of updates,
              but carries ZERO evidential weight (it is not data seen by this cell)
  update      local Laplace update from a local likelihood message (estimate, info) produced by any learner type
  tension     anytime-valid e-process testing H0: theta_true == mu_ref against a Gaussian alternative
The interface between heterogeneous learners is the local likelihood message (estimate, information), i.e. the
quadratic (Laplace) approximation of the local negative log likelihood; any learner type (closed form, filter,
gradient) can emit it."""
import numpy as np


class Belief:
    def __init__(self, mu, lam, lineage=(), borrowed=False):
        self.mu = np.atleast_1d(np.asarray(mu, float)); self.lam = np.atleast_2d(np.asarray(lam, float))
        self.prior_mu, self.prior_lam = self.mu.copy(), self.lam.copy()
        self.borrowed = borrowed                 # True: prior came from elsewhere (no evidential weight)
        self.evidence = []                       # own-data messages: (lineage, J, h)
        self.lineage = set(lineage)

    # ---------------------------------------------------------------- information-form fusion (lineage-disjoint)
    def absorb(self, est, info, lineage):
        """Bayesian update with an own-data local likelihood message; refuses double counting of a lineage."""
        if lineage in self.lineage:
            return False
        J = np.atleast_2d(info); h = J @ np.atleast_1d(est)
        self.evidence.append((lineage, J, h)); self.lineage.add(lineage)
        lam = self.prior_lam + sum(e[1] for e in self.evidence)
        self.mu = np.linalg.solve(lam, self.prior_lam @ self.prior_mu + sum(e[2] for e in self.evidence)); self.lam = lam
        return True

    def own_estimate(self):
        """estimate from own evidence only (flat prior); None if no evidence."""
        if not self.evidence:
            return None, None
        J = sum(e[1] for e in self.evidence); h = sum(e[2] for e in self.evidence)
        return np.linalg.solve(J, h), J

    def evidential_info(self):
        return sum((e[1] for e in self.evidence), np.zeros_like(self.lam))


def log_e_gauss(est, cov_est, mu0, tau2):
    """log of the Bayes factor E = int N(est; t, S) N(t; mu0, tau2 I) dt / N(est; mu0, S).
    Under H0 (est ~ N(mu0, S) exactly) E[E] = 1, so a running product over independent lives is a test martingale
    (Ville: P(sup prod >= 1/alpha) <= alpha). Valid for any fixed tau2 > 0 chosen before seeing the data."""
    est = np.atleast_1d(est); mu0 = np.atleast_1d(mu0); S = np.atleast_2d(cov_est); d = est - mu0
    A = S + tau2 * np.eye(len(d))
    _, l1 = np.linalg.slogdet(A); _, l0 = np.linalg.slogdet(S)
    return float(-0.5 * (l1 - l0) - 0.5 * d @ np.linalg.solve(A, d) + 0.5 * d @ np.linalg.solve(S, d))


class Tension:
    """anytime-valid e-process for one cell's reference value; resets when the reference is replaced."""
    def __init__(self, tau2, alpha=0.05):
        self.tau2, self.alpha, self.logE, self.n = tau2, alpha, 0.0, 0

    def update(self, est, cov, mu_ref):
        self.logE += log_e_gauss(est, cov, mu_ref, self.tau2); self.n += 1
        return self.logE >= np.log(1.0 / self.alpha)

    def reset(self):
        self.logE, self.n = 0.0, 0


# ============================================================ same value vs same cause (identity across contexts)
def log_bf_tied_vs_free(a_est, a_var, b_est, b_var, spread):
    """identity across contexts (PR003-02 prop. 5'). Contexts c = 1..C with estimates of two parameters a_c, b_c.
    Tied ('same cause'): a_c = b_c in every context, so d_c = a_c - b_c ~ N(0, va + vb).
    Free ('different causes'): a_c, b_c independent draws with between-context variance `spread`, so
    d_c ~ N(0, va + vb + 2 spread). Returns log BF(tied : free) summed over contexts."""
    s = 0.0
    for a, va, b, vb in zip(a_est, a_var, b_est, b_var):
        d = a - b; v0 = va + vb; v1 = v0 + 2 * spread
        s += -0.5 * np.log(v0 / v1) - 0.5 * d * d / v0 + 0.5 * d * d / v1
    return float(s)


# ============================================================ closed-form predictive latents (JEPA, linear)
def passive_latent(O, k=1):
    """linear passive JEPA: directions w maximising predictability of w'o_{t+1} from w'o_t (generalised eigenproblem
    C1 C0^-1 C1' w = lam C0 w). Picks the most autocorrelated (slowest) component."""
    X0, X1 = O[:, :-1].reshape(-1, O.shape[2]), O[:, 1:].reshape(-1, O.shape[2])
    X0 = X0 - X0.mean(0); X1 = X1 - X1.mean(0)
    C0 = X0.T @ X0 / len(X0); C1 = X1.T @ X0 / len(X0)
    M = C1 @ np.linalg.solve(C0, C1.T)
    ev, V = _geig(M, C0)
    return V[:, np.argsort(-ev)[:k]]


def cell_latent(O, A, pole, k=1, ridge=1e-6):
    """knowledge-conditioned latent (D-PR3-01 corrected after dev check): the direction whose dynamics the CELL explains
    as well as an unconstrained linear predictor does. With action offsets profiled out in both,
        R_cell = Cov(o_{t+1} - pole o_t | actions),   R_free = Cov(o_{t+1} - B o_t | actions)  (B free, least squares),
    minimise the excess ratio w' R_cell w / w' R_free w (= 1 exactly when the latent follows the cell's dynamics, > 1
    otherwise; white-noise directions give 1 + pole^2). A variance-explained criterion (first version) instead picked the
    largest predictable source regardless of its dynamics."""
    D = O.shape[2]; X0 = O[:, :-1].reshape(-1, D); X1 = O[:, 1:].reshape(-1, D); a = A.reshape(-1)
    G = np.stack([(a == j).astype(float) for j in range(int(a.max()) + 1)], 1)
    Yc = X1 - pole * X0; Yc = Yc - G @ np.linalg.lstsq(G, Yc, rcond=None)[0]
    Z = np.c_[X0, G]; Yf = X1 - Z @ np.linalg.lstsq(Z, X1, rcond=None)[0]
    Rc = Yc.T @ Yc / len(Yc); Rf = Yf.T @ Yf / len(Yf) + ridge * np.eye(D)
    ev, V = _geig(Rc, Rf)
    return V[:, np.argsort(ev)[:k]]


def refine_pole(O, A, w):
    """cell update given the latent: least-squares pole of z = w'o with action offsets (local likelihood message)."""
    z = O @ w; z0 = z[:, :-1].reshape(-1); z1 = z[:, 1:].reshape(-1); a = A.reshape(-1)
    G = np.stack([z0] + [(a == j).astype(float) for j in range(int(a.max()) + 1)], 1)
    beta, res, *_ = np.linalg.lstsq(G, z1, rcond=None); r = z1 - G @ beta
    s2 = r @ r / max(len(z1) - G.shape[1], 1); info = (G.T @ G)[0, 0] / s2
    return float(beta[0]), float(info)


def _geig(M, C):
    L = np.linalg.cholesky(C); Li = np.linalg.inv(L)
    ev, U = np.linalg.eigh(Li @ M @ Li.T)
    return ev, Li.T @ U
