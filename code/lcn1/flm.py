"""FLM - Functional Likelihood Message: common interface between heterogeneous learners (LCN closed-form cells, neural
cells, HFC packets). CORE; never imports world / evaluator code. Specification v1 (F015-O, directive sec. 8):

  FLM = {
    probes      X_P                (inputs, plus the action / intervention condition 'cond' they were evaluated under)
    mean        mu_P = f_C(X_P)    (sender's functional prediction on the probes, sender's output units)
    cov         S_P                (prediction covariance on the probes; see status)
    lineage     set of data atoms  (episode / source-segment identifiers the sender's evidence used; 'unknown' allowed)
    scope       support descriptor (probe support: centre / radius of the sender's training inputs, context scope)
    revision    (model id, concept id, revision number, parent)
    status      'A' likelihood from raw experience only (no sender prior)            -> may be multiplied (if lineage-disjoint)
                'B' posterior including a declared sender prior (prior_info given)     -> prior removed before use as evidence,
                                                                                         otherwise used as a PRIOR only
                'C' functional prediction whose uncertainty is not verified           -> receiver calibrates (scale kappa) first;
                                                                                         uncalibrated: prior only, inflated
                'D' hypothesis not verified by the receiver                            -> tension / forward check only, never evidence
    align       s_align^2 (probe / coordinate correspondence variance, receiver-estimated when the correspondence is uncertain)
  }
Pull-back (receiver chart phi, receiver function g): information G_R' S^-1 G_R, Gauss-Newton mean (exact in the
same-chart linear-Gaussian case = LCN parameter message; first order otherwise).
Fusion of several messages by lineage: disjoint atoms -> product (information sum); known overlap -> GLS with the
overlap covariance (atom counts); unknown / unverified dependence -> covariance intersection (conservative).
e-values: product only across Core-verified lineage-disjoint groups; arithmetic mean (Vovk-Wang) otherwise.
Mapping to Neon Track N UnifiedFEM (read-only reference, f014_track_n/code/nhfc/epistemic_kernel.py at fbcaad3):
  behavioral_outputs <- mu (on shared probes), support_center/radius <- scope, info_J / info_h <- pulled-back
  information of a status-A message in a shared chart, lineage_ids <- lineage, role: status A & disjoint -> OWN_LIKELIHOOD,
  any other status -> BORROWED_PRIOR. FLM adds S_P (uncertainty in output space), the status taxonomy B/C/D, the
  alignment variance and lineage atoms below learner IDs."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class FLM:
    probes: np.ndarray
    mu: np.ndarray
    S: np.ndarray
    lineage: frozenset = frozenset()
    status: str = "A"
    scope: dict = field(default_factory=dict)
    revision: tuple = ("model", "concept", 0, None)
    cond: str = "obs"
    align: float = 0.0
    prior_info: tuple = None          # (J0, h0) of a declared sender prior in the sender chart (status B)
    sender_theta: np.ndarray = None   # optional: sender parameters (for prior removal in a shared chart)

    def to_unified_fem(self, sender_id="sender", sender_kind="lcn_closed_form"):
        role = "OWN_LIKELIHOOD" if self.status == "A" else "BORROWED_PRIOR"
        return dict(sender_id=sender_id, sender_kind=sender_kind, role=role, behavioral_outputs=self.mu.tolist(),
                    support_center=self.scope.get("center"), support_radius=self.scope.get("radius"), lineage_ids=sorted(map(str, self.lineage)),
                    flm_extra=dict(S_diag=np.diag(self.S).tolist(), status=self.status, align=self.align, revision=list(map(str, self.revision))))


def jac(f, th, X, eps=1e-5):
    th = np.asarray(th, float); y0 = f(th, X); G = np.zeros((len(y0), len(th)))
    for i in range(len(th)):
        e = np.zeros(len(th)); e[i] = eps; G[:, i] = (f(th + e, X) - f(th - e, X)) / (2 * eps)
    return G


def make(f, theta, V, probes, lineage=(), status="A", align=0.0, **kw):
    mu = f(theta, probes); G = jac(f, theta, probes)
    S = G @ np.atleast_2d(V) @ G.T + (align + 1e-10) * np.eye(len(mu))
    return FLM(probes=probes, mu=mu, S=S, lineage=frozenset(lineage), status=status, align=align, sender_theta=np.asarray(theta, float), **kw)


def pullback(m, g, phi0, iters=30, prior=None):
    """Gauss-Newton MAP of log N(mu; g(phi, X_P), S) [+ Gaussian prior (m0, P0)]; returns (phi, information)."""
    phi = np.array(phi0, float); Si = np.linalg.inv(m.S + m.align * np.eye(len(m.mu)))
    for _ in range(iters):
        r = m.mu - g(phi, m.probes); G = jac(g, phi, m.probes); H = G.T @ Si @ G; b = G.T @ Si @ r
        if prior is not None:
            H = H + prior[1]; b = b - prior[1] @ (phi - prior[0])
        step = np.linalg.solve(H + 1e-9 * np.eye(len(phi)), b); phi = phi + step
        if np.max(np.abs(step)) < 1e-10:
            break
    G = jac(g, phi, m.probes); return phi, G.T @ Si @ G


def remove_prior(m, V_post, J0):
    """status B -> A in the sender chart: posterior information minus the declared prior information (Gaussian)."""
    J = np.linalg.inv(np.atleast_2d(V_post)) - np.atleast_2d(J0)
    w, U = np.linalg.eigh(J); J = U @ np.diag(np.maximum(w, 1e-8)) @ U.T
    return np.linalg.inv(J)


def calibrate_scale(m, own_pred, own_var):
    """status C -> B: variance scale kappa from the receiver's own evidence on the probes (moment estimate of
    E[(own - c mu)^2] = kappa S_ii + own_var), conservative (>= 1)."""
    mu = m.mu; c = float(own_pred @ mu / (mu @ mu + 1e-12)); d2 = (own_pred - c * mu) ** 2
    kappa = float(max(np.mean((d2 - own_var) / (c ** 2 * np.diag(m.S) + 1e-12)), 1.0)); return kappa


def fuse(ests, covs, atoms=None, rule="auto"):
    """fuse K estimates of one parameter vector. rule: 'product' (independent), 'gls' (overlap from atom counts),
    'ci' (covariance intersection, any dependence), 'auto' = gls when every pair's atoms are known else ci."""
    k = len(ests); d = len(np.atleast_1d(ests[0]))
    if rule == "auto":
        rule = "gls" if atoms is not None and all(a is not None for a in atoms) else "ci"
    if rule == "product":
        P = sum(np.linalg.inv(np.atleast_2d(C)) for C in covs); V = np.linalg.inv(P)
        return V @ sum(np.linalg.inv(np.atleast_2d(C)) @ np.atleast_1d(e) for e, C in zip(ests, covs)), V
    if rule == "gls":
        big = np.zeros((k * d, k * d))
        for i in range(k):
            for j in range(k):
                ov = len(atoms[i] & atoms[j]) / np.sqrt(len(atoms[i]) * len(atoms[j]))
                Ci, Cj = np.atleast_2d(covs[i]), np.atleast_2d(covs[j])
                big[i * d:(i + 1) * d, j * d:(j + 1) * d] = ov * _sqrtm(Ci) @ _sqrtm(Cj).T
        Hm = np.vstack([np.eye(d)] * k); Bi = np.linalg.pinv(big); V = np.linalg.inv(Hm.T @ Bi @ Hm)
        return V @ Hm.T @ Bi @ np.concatenate([np.atleast_1d(e) for e in ests]), V
    best = None                                                     # covariance intersection over a weight grid (k <= 3)
    grid = np.linspace(0, 1, 21)
    for w in (np.array(x) for x in _simplex(k, grid)):
        P = sum(wi * np.linalg.inv(np.atleast_2d(C)) for wi, C in zip(w, covs))
        if np.linalg.det(P) <= 0:
            continue
        V = np.linalg.inv(P)
        if best is None or np.trace(V) < np.trace(best[1]):
            best = (V @ sum(wi * np.linalg.inv(np.atleast_2d(C)) @ np.atleast_1d(e) for wi, e, C in zip(w, ests, covs)), V)
    return best


def _sqrtm(C):
    w, U = np.linalg.eigh(C); return U @ np.diag(np.sqrt(np.maximum(w, 0))) @ U.T


def _simplex(k, grid):
    if k == 1:
        return [(1.0,)]
    if k == 2:
        return [(a, 1 - a) for a in grid]
    return [(a, b, 1 - a - b) for a in grid for b in grid if a + b <= 1 + 1e-9]


def merge_e(log_es, groups, verified):
    """product across groups whose disjointness is VERIFIED by the Core (traceable atoms), arithmetic mean within groups
    and across any group whose independence is unverified."""
    tot = 0.0; unver = []
    for g in sorted(set(groups)):
        v = np.array([e for e, gg in zip(log_es, groups) if gg == g]); m = v.max(); lm = m + np.log(np.mean(np.exp(v - m)))
        if verified.get(g, False):
            tot += lm
        else:
            unver.append(lm)
    if unver:
        v = np.array(unver); m = v.max(); tot += m + np.log(np.mean(np.exp(v - m)))
    return float(tot)


def tension_output(m, own_pred, own_cov, tau_frac=0.25):
    """chart-invariant hedged Gaussian-mixture e-value in output space (receiver's own prediction vs message)."""
    d = own_pred - m.mu; S = m.S + np.atleast_2d(own_cov) + (m.align + 1e-10) * np.eye(len(d)); tau2 = (tau_frac * np.std(m.mu) + 1e-6) ** 2

    def lp(C):
        s, ld = np.linalg.slogdet(C); return -0.5 * d @ np.linalg.solve(C, d) - 0.5 * ld
    le = lp(S + tau2 * np.eye(len(d))) - lp(S); return float(np.logaddexp(np.log(0.5), np.log(0.5) + le))
