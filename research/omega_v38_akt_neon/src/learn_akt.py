"""Parent-centred learning, learning-value probes and an autonomous change detector.
Representation: the v3.7 human-designed action direct sum (5 actions x (1,s1,s2)); stated as given."""
import common_akt  # noqa: F401
import numpy as np

from core_mdi import features, pred, ridge, WindowDirect  # frozen v3.7 code, unchanged

LAM = .65            # v3.7 ridge penalty
LAM_GRID = (.02, .08, .25, .65, 2., 6., 20.)
PANEL_N = 20


def centred(x, y, centre, lam=LAM):
    """argmin ||y - Xw||^2 + lam ||w - centre||^2 (centre=None -> zero)."""
    d = x.shape[1]
    c = np.zeros(d) if centre is None else centre
    if not len(y):
        return c.copy()
    return np.linalg.solve(x.T @ x + lam * np.eye(d), x.T @ y + lam * c)


def log_evidence(x, y, centre, lam):
    """Marginal likelihood of w ~ N(centre, s^2/lam I), y|w ~ N(Xw, s^2), Jeffreys on s^2."""
    n = len(y)
    if n == 0:
        return 0.
    r = y - x @ (np.zeros(x.shape[1]) if centre is None else centre)
    C = np.eye(n) + x @ x.T / lam
    sign, logdet = np.linalg.slogdet(C)
    q = float(r @ np.linalg.solve(C, r))
    return -.5 * n * np.log(max(q, 1e-12)) - .5 * logdet


def eb_lambda(x, y, centre):
    """Empirical-Bayes parent influence: the lambda (prior precision around the centre) that maximises
    the marginal likelihood. Small lambda = parent effectively ignored."""
    ev = [log_evidence(x, y, centre, l) for l in LAM_GRID]
    return LAM_GRID[int(np.argmax(ev))], max(ev)


def prequential(x, y, centre, lam=LAM, start=4):
    """Small real learning probe: sequentially fit the centred ridge on rows < i and score row i."""
    err = []
    for i in range(start, len(y)):
        w = centred(x[:i], y[:i], centre, lam)
        err.append((y[i] - float(np.clip(x[i] @ w, -1, 1))) ** 2)
    return float(np.mean(err)) if err else np.inf


def residual_probe(x, y, centre, lam=LAM):
    """Low-cost linear residual probe (v3.2 ProbeChoose analogue): leave-one-out error of a ridge on
    the parent's residuals, closed form."""
    r = y - x @ centre
    A = np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T)
    H = x @ A
    e = (r - H @ r) / np.maximum(1 - np.diag(H), 1e-6)
    return float(np.mean(e ** 2))


class Cusum:
    """Autonomous change detector on squared standardised residuals of the current context model:
    S <- max(0, S + r^2/s^2 - 1 - k); alarm at S >= h; change estimate = first row after the last zero."""

    def __init__(self, model, s2, k=2., h=25.):
        self.model, self.s2, self.k, self.h = model, max(s2, 1e-4), k, h
        self.S, self.last_zero, self.t = 0., 0, 0
        self.alarm = None

    def update(self, x, y):
        for xi, yi in zip(x, y):
            z = (yi - float(np.clip(xi @ self.model, -1, 1))) ** 2 / self.s2 - 1 - self.k
            self.S = max(0., self.S + z)
            if self.S == 0.:
                self.last_zero = self.t + 1
            self.t += 1
            if self.alarm is None and self.S >= self.h:
                self.alarm = (self.t, self.last_zero)
        return self.alarm


def residual_scale(x, y, w):
    r = y - x @ w
    return float(r @ r / max(1, len(y) - x.shape[1] * .5))
