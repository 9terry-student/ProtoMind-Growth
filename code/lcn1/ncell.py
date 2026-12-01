"""NOUS-LCN-1 neural learner cells and the Functional Likelihood Message between heterogeneous learners
(registered gradient path G-PR3-2; CORE: never imports world / evaluator code).

Closed-form cells: LTI factors on a source (pole / resonance / delayed pole), fitted by profile likelihood, structure by
greedy forward BIC with library reuse (a stored cell re-used with its value fixed pays no parameter cost).
Structural residual: after the closed-form fit, a random-feature ridge model of the residual on the input window
(3 sources x 8 lags) is compared with the zero model by episode-split forward CV; a gain > log 1.1 means structure the
closed-form cell algebra cannot express -> a NEURAL learner cell is spawned (HOLD).
Neural cell: MLP 24 -> 32 -> 32 -> 1 (tanh), <= 2000 full-batch Adam steps on the residual, Bayesian last layer
(closed-form BLR on the last hidden features) for predictive uncertainty. Calibration on lineage-disjoint held-out data
gives kappa (variance scale). Message statistical status (directive sec. 8):
   'A' likelihood message from raw experience (closed-form cells: own-evidence (theta_hat, J))
   'B' posterior / calibrated predictive (includes the sender's prior or a calibration on its own held-out data)
   'C' functional prediction whose uncertainty is not verified (neural cell before calibration)
   'D' hypothesis not verified by the receiver (any message before the receiver's tension / CV check)
FLM m = (probes X_P, mu_P, S_P = kappa Phi_P Sigma_w Phi_P' + (s_err^2 + s_align^2) I, lineage atoms, status, revision);
s_err^2 = held-out functional error of the cell (calibration). Without it the low-rank last-layer covariance declares
certainty outside its feature span and the pull-back becomes ill-conditioned (dev D-12).
Neural receiver pull-back: its own head g_R (different width) represents the mechanism in the sender's units, the
receiver's own gain a is a nuisance of its data term: loss = sum (L beta + a g_R(W) - y)^2 / (2 s_n^2)
   + 1/2 (g_R(X_P) - mu_P)' S_P^-1 (g_R(X_P) - mu_P)   (a free scale inside the message term admits g = 0: dev D-12)
FKP (HFC behaviour distillation) = the same term with S_P replaced by a fixed isotropic s^2 I (uncertainty dropped).
Output-space tension (chart-invariant): the receiver's own fresh fit vs the message on the probes (hedged Gaussian
e-value); plus a forward-CV gate (the message-informed model must predict the receiver's held-out half better)."""
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.signal import lfilter

torch.set_num_threads(1)
LAGS = 8


# ------------------------------------------------------------------ closed-form part
def lti(x, t, v):
    if t == "pole":
        return lfilter([1 - v[0]], [1, -v[0]], x, axis=-1)
    if t == "res":
        rho, th = v; c = np.cos(th); return lfilter(3 * (1 - rho) * np.array([1.0, -rho * c]), [1.0, -2 * rho * c, rho ** 2], x, axis=-1)
    d, p = int(v[0]), v[1]; z = np.zeros_like(x); z[..., d:] = x[..., :x.shape[-1] - d]; return lfilter([1 - p], [1, -p], z, axis=-1)


BND = {"pole": [(0.05, 0.97)], "res": [(0.6, 0.97), (0.1, 1.5)], "dpole": [(0.05, 0.97)]}


def design(y, cols):
    E, T1 = y.shape; X = [np.ones((E, T1 - 1)), y[:, :-1]] + [c[:, :-1] for c in cols]
    return np.stack(X, 2).reshape(-1, len(X)), y[:, 1:].reshape(-1)


def sse(y, cols):
    X, t = design(y, cols); b = np.linalg.lstsq(X, t, rcond=None)[0]; r = t - X @ b; return float(r @ r)


def fit_feat(X, y, cols, s, t):
    n = y[:, 1:].size; best = None
    if t == "dpole":
        for d in range(1, 9):
            f = lambda v: 0.5 * n * np.log(sse(y, cols + [lti(X[:, :, s], t, [d, v[0]])]) / n)
            r = minimize(f, [0.7], method="L-BFGS-B", bounds=BND["pole"])
            if best is None or r.fun < best[0]:
                best = (r.fun, [d, float(r.x[0])])
        return best[1], best[0]
    starts = [[0.5], [0.85]] if t == "pole" else [[0.88, 0.4], [0.9, 0.9]]
    for s0 in starts:
        r = minimize(lambda v: 0.5 * n * np.log(sse(y, cols + [lti(X[:, :, s], t, v)]) / n), s0, method="L-BFGS-B", bounds=BND[t])
        if best is None or r.fun < best[0]:
            best = (r.fun, list(map(float, r.x)))
    return best[1], best[0]


def closed_form_search(X, y, lib, max_feats=2):
    """greedy forward BIC over (source, type) new fits and library cells (value fixed). Returns feats [(t, v, s, lib_id)]."""
    n = y[:, 1:].size; feats = []; cols = []; cur = 0.5 * n * np.log(sse(y, []) / n) + 0.5 * 2 * np.log(n)
    for _ in range(max_feats):
        cands = []
        for s in range(X.shape[2]):
            for i, (t, v) in enumerate(lib):
                c = lti(X[:, :, s], t, v); nl = 0.5 * n * np.log(sse(y, cols + [c]) / n); cands.append((nl + 0.5 * (len(cols) + 3) * np.log(n) + np.log(3), (t, v, s, i), c))
            for t in ("pole", "res", "dpole"):
                v, nl = fit_feat(X, y, cols, s, t); k = {"pole": 1, "res": 2, "dpole": 2}[t]
                cands.append((nl + 0.5 * (len(cols) + 3 + k) * np.log(n), (t, v, s, None), lti(X[:, :, s], t, v)))
        best = min(cands, key=lambda c: c[0])
        if best[0] >= cur:
            break
        cur = best[0]; feats.append(best[1]); cols.append(best[2])
    return feats


def polish(X, y, feats):
    """exploratory G2-X: joint refit of all continuous feature values after the greedy search (the greedy search fits
    each new feature with the earlier ones FIXED, which leaves expressible structure in the residual)."""
    n = y[:, 1:].size; idx = [(k, len(v) if t != "dpole" else 1) for k, (t, v, s, i) in enumerate(feats)]
    th0 = np.concatenate([np.atleast_1d(v if t != "dpole" else [v[1]]) for t, v, s, i in feats]); bnds = []
    for t, v, s, i in feats:
        bnds += BND[t] if t != "dpole" else BND["dpole"]

    def unpack(th):
        out = []; k = 0
        for t, v, s, i in feats:
            m = 1 if t in ("pole", "dpole") else 2
            vv = list(th[k:k + m]) if t != "dpole" else [v[0], th[k]]; out.append((t, vv, s, i)); k += m
        return out
    r = minimize(lambda th: 0.5 * n * np.log(sse(y, cols_of(X, unpack(th))) / n), th0, method="L-BFGS-B", bounds=bnds)
    return unpack(r.x)


def cols_of(X, feats):
    return [lti(X[:, :, s], t, v) for t, v, s, _ in feats]


def windows(X):
    """(E, T+1, 3) -> (E, T+1, 24): sources at lags 0..7 (zero padded)."""
    E, T1, S = X.shape; out = np.zeros((E, T1, S * LAGS))
    for l in range(LAGS):
        out[:, l:, l * S:(l + 1) * S] = X[:, :T1 - l]
    return out


def residual(X, y, feats):
    X_, t = design(y, cols_of(X, feats)); b = np.linalg.lstsq(X_, t, rcond=None)[0]; return (t - X_ @ b).reshape(y.shape[0], -1)


def rf_cv_gain(Xw, r, n_feat=200, seed=0, lams=(1e-1, 1, 10, 100, 1e3, 1e4)):
    """structural-residual test: forward (episode-split) CV of random-feature ridge (lambda by GCV inside the training
    fold) vs the zero model; returns the summed log ratio of held-out SSE (negative = structure the cells miss)."""
    rng = np.random.default_rng(seed); W = rng.normal(0, 1 / np.sqrt(Xw.shape[2]), (Xw.shape[2], n_feat)); b0 = rng.uniform(-1, 1, n_feat)
    F = np.tanh(Xw[:, :-1] @ W + b0); E = F.shape[0]; tot = 0.0
    for tr, te in ((slice(0, E // 2), slice(E // 2, E)), (slice(E // 2, E), slice(0, E // 2))):
        A = F[tr].reshape(-1, n_feat); t = r[tr].reshape(-1); U, sv, Vt = np.linalg.svd(A, full_matrices=False); ut = U.T @ t; best = None
        for lam in lams:
            d = sv / (sv ** 2 + lam); beta = Vt.T @ (d * ut); res = t - A @ beta; df = float(np.sum(sv ** 2 / (sv ** 2 + lam)))
            g = float(res @ res) / max((len(t) - df) ** 2, 1e-9)
            if best is None or g < best[0]:
                best = (g, beta)
        e1 = r[te].reshape(-1) - F[te].reshape(-1, n_feat) @ best[1]; e0 = r[te].reshape(-1)
        tot += np.log(float(e1 @ e1) / float(e0 @ e0))
    return float(tot)


# ------------------------------------------------------------------ neural learner cell
class Net(nn.Module):
    def __init__(self, din=24, h=(32, 32)):
        super().__init__(); layers = []; d = din
        for k in h:
            layers += [nn.Linear(d, k), nn.Tanh()]; d = k
        self.body = nn.Sequential(*layers); self.out = nn.Linear(d, 1)

    def feats(self, x):
        return self.body(x)

    def forward(self, x):
        return self.out(self.body(x))[:, 0]


class NeuralCell:
    def __init__(self, seed, h=(32, 32), lineage=(), name="cell"):
        torch.manual_seed(int(seed)); self.net = Net(h=h); self.lineage = set(lineage); self.status = "C"; self.kappa = 1.0
        self.steps = 0; self.name = name; self.revision = 0; self.parent = None

    def train(self, Xw, r, steps=2000, lr=3e-3, prior_msg=None, lam=1.0, wd=1e-2):
        X = torch.tensor(Xw[:, :-1].reshape(-1, Xw.shape[2]), dtype=torch.float32); t = torch.tensor(r.reshape(-1), dtype=torch.float32)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=wd); s2 = float(t.var()) + 1e-6
        for _ in range(steps):
            loss = ((self.net(X) - t) ** 2).mean() / s2
            if prior_msg is not None:
                loss = loss + lam * msg_term(self.net, prior_msg, scale=None) / len(t)
            opt.zero_grad(); loss.backward(); opt.step(); self.steps += 1
        self._blr(X, t); return self

    def _blr(self, X, t, alpha=1.0):
        with torch.no_grad():
            P = torch.cat([self.net.feats(X), torch.ones(len(X), 1)], 1).double().numpy()
        r = t.double().numpy() - (P[:, :-1] @ self.net.out.weight.detach().double().numpy()[0] + float(self.net.out.bias.detach()))
        self.s2 = max(float(r @ r) / max(len(r) - P.shape[1], 1), 1e-8)
        self.Sw = np.linalg.inv(P.T @ P / self.s2 + alpha * np.eye(P.shape[1]))

    def predict(self, Xw2d):
        X = torch.tensor(Xw2d, dtype=torch.float32)
        with torch.no_grad():
            mu = self.net(X).double().numpy(); P = torch.cat([self.net.feats(X), torch.ones(len(X), 1)], 1).double().numpy()
        return mu, P

    def calibrate(self, Xw, r):
        """kappa from lineage-disjoint held-out data: mean standardised squared residual (status C -> B)."""
        mu, P = self.predict(Xw[:, :-1].reshape(-1, Xw.shape[2])); v = np.einsum("ij,jk,ik->i", P, self.Sw, P) + self.s2
        z2 = (r.reshape(-1) - mu) ** 2 / v; self.kappa = float(max(np.mean(z2), 1e-3)); self.status = "B"
        self.s_err2 = float(np.mean((r.reshape(-1) - mu) ** 2))   # held-out functional error: floor of the message covariance (D-12)
        cov_before = float(np.mean(z2 <= 1.96 ** 2)); cov_after = float(np.mean(z2 / self.kappa <= 1.96 ** 2)); return cov_before, cov_after

    def message(self, probes, s_align=0.0):
        mu, P = self.predict(probes); floor = getattr(self, "s_err2", None)
        floor = floor if floor is not None else 1e-6                              # uncalibrated (status C): no floor known
        S = self.kappa * P @ self.Sw @ P.T + (s_align ** 2 + floor) * np.eye(len(mu))
        return dict(probes=probes, mu=mu, S=S, lineage=frozenset(self.lineage), status=self.status, revision=self.revision, sender=self.name)


def msg_term(net, msg, scale=None):
    """(g(X_P) - c mu)' S^-1 (g(X_P) - c mu) with c the LS gain (receiver's own scale) or a given scale."""
    if "_Si" not in msg:
        msg["_Si"] = torch.tensor(np.linalg.inv(msg["S"]), dtype=torch.float32); msg["_X"] = torch.tensor(msg["probes"], dtype=torch.float32)
        msg["_mu"] = torch.tensor(msg["mu"], dtype=torch.float32)
    g = net(msg["_X"]); mu = msg["_mu"]
    c = (g @ mu) / (mu @ mu + 1e-8) if scale is None else scale
    d = g - c * mu; return d @ msg["_Si"] @ d


class Receiver:
    """a new function's learner: closed-form columns (fixed) + optional frozen cells + optional own neural head; all
    linear weights and the head trained jointly on the function's data (<= steps), optional message term."""
    def __init__(self, seed, head=(16,), frozen=()):
        torch.manual_seed(int(seed)); self.head = Net(h=head) if head else None; self.frozen = list(frozen)

    def _design(self, X, y, feats):
        cols = cols_of(X, feats); Xw = windows(X)
        for cell in self.frozen:
            cols.append(cell.predict(Xw.reshape(-1, Xw.shape[2]))[0].reshape(Xw.shape[:2]))
        L, t = design(y, cols); return torch.tensor(L, dtype=torch.float32), torch.tensor(Xw[:, :-1].reshape(-1, Xw.shape[2]), dtype=torch.float32), torch.tensor(t, dtype=torch.float32)

    def fit(self, X, y, feats, steps=1000, msg=None, lam=1.0, fixed_S=None, lr=3e-3):
        L, W, t = self._design(X, y, feats); self.feats = feats
        self.beta = nn.Parameter(torch.tensor(np.linalg.lstsq(L.numpy(), t.numpy(), rcond=None)[0], dtype=torch.float32))
        if self.head is None:
            return self
        self.a = nn.Parameter(torch.tensor(1.0))                  # the receiver's own gain on its head (nuisance)
        params = [self.beta, self.a] + list(self.head.parameters()); opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
        r0 = t - L @ self.beta.detach(); s2n = float((r0 ** 2).mean()) + 1e-6        # noise scale from the closed-form fit
        m = msg
        if msg is not None and fixed_S is not None:
            m = dict(msg); m["S"] = fixed_S * np.eye(len(msg["mu"])); m.pop("_Si", None)
        n = len(t)
        for _ in range(steps):                     # Bayesian pull-back: sum data NLL + message NLL (both / n for the optimiser)
            pred = L @ self.beta + self.a * self.head(W); loss = 0.5 * ((pred - t) ** 2).sum() / s2n / n
            if m is not None:                      # the head carries the mechanism in the SENDER's units (scale 1);
                loss = loss + lam * 0.5 * msg_term(self.head, m, scale=1.0) / n      # the receiver's gain is self.a
            opt.zero_grad(); loss.backward(); opt.step()
        return self

    def nmse(self, X, y):
        L, W, t = self._design(X, y, self.feats)
        with torch.no_grad():
            pred = L @ self.beta + (self.a * self.head(W) if self.head is not None else 0.0)
        return float(((pred - t) ** 2).mean() / t.var())


def tension_output(own_pred, own_var, msg, tau_frac=0.25):
    """hedged Gaussian-mixture e-value in OUTPUT space: own probe predictions (mean, diag var) vs c * mu_P (c by LS)."""
    mu = msg["mu"]; c = float(own_pred @ mu / (mu @ mu + 1e-12)); d = own_pred - c * mu
    S = c ** 2 * msg["S"] + np.diag(own_var) + 1e-8 * np.eye(len(d)); tau2 = (tau_frac * np.std(c * mu)) ** 2

    def lp(C):
        s, ld = np.linalg.slogdet(C); return -0.5 * d @ np.linalg.solve(C, d) - 0.5 * ld
    le = lp(S + tau2 * np.eye(len(d))) - lp(S)
    return float(np.logaddexp(np.log(0.5), np.log(0.5) + le)), c
