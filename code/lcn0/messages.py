"""NOUS-LCN-0 messages, identity tests and evidence merging (CORE; never imports world / evaluator code).

FUNCTIONAL LIKELIHOOD MESSAGE (FLM) - proposed unification of the LCN likelihood message and the HFC functional
knowledge packet (FKP):
    m_{C->.} = ( probes X_P,  mu_P = f_C(X_P; theta_hat),  S_P = G_C V_C G_C' + s_align^2 I,  lineage L_C,  support )
with G_C = d f_C(X_P) / d theta (sender Jacobian) and V_C the sender's posterior covariance (own evidence only).
A receiver with ITS OWN parametrisation f_R(.; phi) pulls the message back by its own Jacobian G_R:
    log m(phi) = log N(mu_P; f_R(X_P; phi), S_P)   ->  information  G_R' S_P^-1 G_R,  Gauss-Newton mean.
Reductions (exact in the linear-Gaussian case):
  * same coordinates and f linear in theta  -> FLM pull-back == LCN parameter message (J, h)  (prop. F1)
  * S_P -> s^2 I (uncertainty dropped)       -> FLM == HFC FKP behaviour distillation          (prop. F2)
  * parameter averaging is not a special case: it needs a shared coordinate chart (Neon thm R2-2).
Approximation error: linearisation of f_C around theta_hat (nonlinear cells), probe coverage (support), and the
alignment variance s_align^2 (probe distribution mismatch). Lineage decides whether a message is EVIDENCE (disjoint)
or PRIOR (overlapping / unknown) - lineage is a set of data-source atoms (episodes, latent sources, reused estimates),
not a learner ID.
Identity tests: value BF (single context; cannot separate same cause from coincidence, prop. 5), covariation BF
(prop. 5'), intervention test (separates a common driver from a shared cause).
Evidence merging: product of e-values over lineage-disjoint groups, arithmetic mean within dependent groups
(valid under arbitrary dependence, Vovk-Wang)."""
import numpy as np


# ------------------------------------------------------------------ functional likelihood message
def flm(f, theta, V, probes, s_align=0.0, eps=1e-4, lineage=()):
    """build an FLM from a sender function f(theta, probes) -> outputs (P,), posterior covariance V."""
    mu = f(theta, probes); k = len(theta); G = np.zeros((len(mu), k))
    for i in range(k):
        e = np.zeros(k); e[i] = eps; G[:, i] = (f(theta + e, probes) - f(theta - e, probes)) / (2 * eps)
    S = G @ V @ G.T + (s_align ** 2 + 1e-10) * np.eye(len(mu))
    return dict(mu=mu, S=S, probes=probes, lineage=frozenset(lineage))


def pullback(msg, g, phi0, iters=20, eps=1e-4, prior=None):
    """receiver parametrisation g(phi, probes): Gauss-Newton MAP of log N(mu; g(phi), S) (+ optional Gaussian prior
    (m0, P0)); returns (phi_hat, information matrix)."""
    phi = np.array(phi0, float); Si = np.linalg.inv(msg["S"]); k = len(phi)
    for _ in range(iters):
        r = msg["mu"] - g(phi, msg["probes"]); G = np.zeros((len(r), k))
        for i in range(k):
            e = np.zeros(k); e[i] = eps; G[:, i] = (g(phi + e, msg["probes"]) - g(phi - e, msg["probes"])) / (2 * eps)
        H = G.T @ Si @ G; b = G.T @ Si @ r
        if prior is not None:
            H = H + prior[1]; b = b - prior[1] @ (phi - prior[0])
        step = np.linalg.solve(H + 1e-9 * np.eye(k), b); phi = phi + step
        if np.max(np.abs(step)) < 1e-9:
            break
    r = msg["mu"] - g(phi, msg["probes"]); G = np.zeros((len(r), k))
    for i in range(k):
        e = np.zeros(k); e[i] = eps; G[:, i] = (g(phi + e, msg["probes"]) - g(phi - e, msg["probes"])) / (2 * eps)
    return phi, G.T @ Si @ G


def tension_behaviour(g, theta_own, V_own, msg, tau=0.02, eps=1e-4):
    """chart-invariant tension: own-data behaviour on the message probes vs the message (hedged Gaussian-mixture
    e-value in OUTPUT units, alternative spread tau). Valid as an e-value when both are Gaussian and lineage-disjoint."""
    mu_o = g(theta_own, msg["probes"]); k = len(theta_own); G = np.zeros((len(mu_o), k))
    for i in range(k):
        e = np.zeros(k); e[i] = eps; G[:, i] = (g(theta_own + e, msg["probes"]) - g(theta_own - e, msg["probes"])) / (2 * eps)
    S = G @ np.atleast_2d(V_own) @ G.T + msg["S"] + 1e-8 * np.eye(len(mu_o)); d = mu_o - msg["mu"]
    def lp(C):
        sg, ld = np.linalg.slogdet(C); return -0.5 * (d @ np.linalg.solve(C, d)) - 0.5 * ld
    le = lp(S + tau ** 2 * np.eye(len(d))) - lp(S)
    return float(np.logaddexp(np.log(0.5), np.log(0.5) + le))


# ------------------------------------------------------------------ fusion under lineage
def fuse_naive(ests, vars_):
    w = 1 / np.asarray(vars_); return float(np.sum(w * ests) / w.sum()), float(1 / w.sum())


def fuse_gls(ests, C):
    C = np.asarray(C); one = np.ones(len(ests)); Ci = np.linalg.inv(C)
    v = 1 / float(one @ Ci @ one); return float(v * one @ Ci @ np.asarray(ests)), v


def fuse_ci(ests, vars_, grid=51):
    """covariance intersection (scalar): min variance over convex weights of precisions; conservative under any correlation."""
    best = None
    for w in np.linspace(0, 1, grid):
        if len(ests) != 2:
            raise ValueError("2 sources")
        P = w / vars_[0] + (1 - w) / vars_[1]; m = (w * ests[0] / vars_[0] + (1 - w) * ests[1] / vars_[1]) / P
        if best is None or 1 / P < best[1]:
            best = (m, 1 / P)
    return float(best[0]), float(best[1])


def lineage_overlap_cov(vars_, atoms, atom_weights=None):
    """covariance of estimates from lineage atom sets: cov_ij = sqrt(v_i v_j) * |A_i & A_j| / sqrt(|A_i| |A_j|)
    (equal-information atoms; exact for sample means / least squares over i.i.d. atoms)."""
    k = len(vars_); C = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            ov = len(atoms[i] & atoms[j]) / np.sqrt(len(atoms[i]) * len(atoms[j]))
            C[i, j] = np.sqrt(vars_[i] * vars_[j]) * ov
    return C


def score_corr(si, sj):
    """estimated correlation of two estimators from their per-atom influence (score) contributions on a COMMON index
    (time steps / probes); detects shared latent causes that IDs do not reveal."""
    si = np.asarray(si) - np.mean(si); sj = np.asarray(sj) - np.mean(sj)
    return float(np.sum(si * sj) / np.sqrt(np.sum(si ** 2) * np.sum(sj ** 2) + 1e-300))


# ------------------------------------------------------------------ e-value merging
def merge_e(log_es, groups):
    """product over lineage-disjoint groups of the arithmetic mean within each group (valid: mean of e-values is an
    e-value under any dependence; product of independent e-values is an e-value)."""
    tot = 0.0
    for g in set(groups):
        v = np.array([e for e, gg in zip(log_es, groups) if gg == g]); m = v.max()
        tot += m + np.log(np.mean(np.exp(v - m)))
    return float(tot)


# ------------------------------------------------------------------ identity tests
def value_logbf(a, va, b, vb, width=0.4):
    """same value (one parameter) vs two parameters, single context: log BF = log W + log N(a - b; 0, va + vb)."""
    return float(np.log(width) - 0.5 * np.log(2 * np.pi * (va + vb)) - 0.5 * (a - b) ** 2 / (va + vb))


def covariation_logbf(d, v, psi):
    """prop. 5': d_c = a_c - b_c ; H_tie: N(0, v_c) ; H_free: N(0, v_c + 2 psi). Returns log BF(tie : free)."""
    d, v = np.asarray(d), np.asarray(v)
    return float(np.sum(0.5 * np.log((v + 2 * psi) / v) - d ** 2 / (2 * v) + d ** 2 / (2 * (v + 2 * psi))))


def intervention_logbf(db, vb, shift, width=0.3):
    """intervention on a (do: a -> a + shift): same cause predicts b moves by `shift`; distinct causes (incl. a common
    driver) predict b unchanged. db = observed change of b, vb its variance. log BF(same : distinct)."""
    return float(-0.5 * (db - shift) ** 2 / vb + 0.5 * db ** 2 / vb)
