"""Knowledge Formation Value (KFV) inquiry (R007 §E3).

KFV(pi) = E[R_future(K) - R_future(K')] - Cost : the value of an experience plan pi is the expected reduction of
the loss of the knowledge where it WILL BE USED, not the information about it anywhere (R006 I_op) and not a count
of new LIVE items. Two instances, both computed only from Core-side quantities:

KFVAgent (operator knowledge; worlds with action choice)
  use distribution U: states the Core expects to predict from = its own visited states rolled out by its knowledge
  system for the use horizon (10 steps) under uniform future actions (HUMAN_SPECIFIED_PRIOR: future use resembles
  uniform-action forecasting from visited states). S_b = mean psi psi' over U (action-agnostic: any action can be
  applied at a use state).
  The plan's predicted feature rows U_b (steps with action b) update the operator posterior precision exactly
  (rank-k, Woodbury): M_b' = M_b - M_b U_b' (I + U_b M_b U_b')^-1 U_b M_b, M_b = (G_b + R)^-1.
  kfv_op(pi) = sum_b -0.5 log(1 - tr((M_b - M_b') S_b) / tr(M_b S_b))   (nats; fraction of use-variance removed)
  kfv_hcd    = kfv_op + R006 hypothesis groups (STATE / MODEL / GRAMMAR MI lower bounds), calibrated as in R006
  diverse    = diversity only: mean distance of the plan's predicted states to the nearest visited state
               (state coverage, no hypotheses, no use weighting)
Law questions (conditional laws; R006 F: one-action plans starved the joint hypothesis of cross transitions)
  The hypothesis unit is an ACTION SET S with its law candidate (slowness lam_S, lag ratio rho_S). Plans are
  ORDERS of actions: cyclic sequences over every S with |S| >= 2 and single-action repeats.
  kfv_joint(pi) = sum_S |S| u_S e_S(pi) / len(pi) : u_S = decision uncertainty of S's exactness and slowness
  verdicts (4 p (1 - p)), |S| = use weight (a larger law is used for more actions), e_S = balanced evidence:
  sum over the plan's within-S transitions 0.5 / sqrt(n_a + 1) and within-S ordered pairs (a, b) 1 / sqrt(n_ab + 1)
  (lag-test evidence), divided by |S|. Only joint sets (|S| >= 2) that could become the decided law (|S| >= |S*|)
  count (decision relevance).
  diverse_law = least-visited ordered action pair next (coverage only).
Provenance: EXTERNAL_RESEARCH_AGENT (R007). Value formulas EXTERNAL_DESIGN; hypotheses CORE_GENERATED."""
import itertools
import numpy as np
from scipy.stats import norm
from hcd.inquiry import HCDAgent, _tile
from hcd.experts import LinStats


class KFVAgent(HCDAgent):
    def __init__(self, kc, pool, policy, rng, n_ref=30, H_use=10, **kw):
        self.kind = policy
        super().__init__(kc, pool, "hcd" if policy == "kfv_hcd" else policy, rng, **kw)
        self.n_ref, self.H_use = n_ref, H_use; self.S = None; self.vis = None; self.kfv_log = []

    def begin_episode(self, O0):
        super().begin_episode(O0)
        kc = self.kc
        if kc.stats is None or self.base is None:
            return
        O = np.vstack([e["O"] for e in kc.eps]); self.vis = (O - kc.mu) / kc.sd
        e = self.base; Ps = []
        for _ in range(self.n_ref):
            ep = kc.eps[int(self.rng.integers(len(kc.eps)))]; t = int(self.rng.integers(len(ep["A"])))
            st = e.start(ep["O"][None, : t + 1], ep["A"][None, :t]); x = ep["O"][t:t + 1].astype(float)
            for j in range(self.H_use):
                a = self.rng.integers(kc.m, size=1); dx, P = e.incr(st, x, a); Ps.append(P[0])
                xn = np.clip(x + dx, -1e3, 1e3); st = e.advance(st, P, x, xn, a); x = xn
        Ps = np.array(Ps); self.S = Ps.T @ Ps / len(Ps)

    def _kfv(self, rows):
        """rows: dict b -> (k, d) predicted feature rows of the plan with action b."""
        kc = self.kc; tot = 0.0
        for b, U in rows.items():
            if not len(U):
                continue
            M = kc.stats.Pinv(b); MU = M @ U.T
            red = MU @ np.linalg.solve(np.eye(len(U)) + U @ MU, MU.T)
            base = float(np.trace(M @ self.S)); r = float(np.trace(red @ self.S))
            tot += -0.5 * np.log(max(1 - r / (base + 1e-12), 1e-9))
        return tot

    def _plan_values(self, O, plans):
        if self.kind not in ("kfv_op", "kfv_hcd", "diverse") or self.S is None:
            return super()._plan_values(O, plans)
        V0, parts, groups = super()._plan_values(O, plans) if self.kind == "kfv_hcd" else (None, {}, [])
        kc = self.kc; L = self.L; x0 = np.asarray(O[-1], float); N = len(plans)
        st = _tile(self.trk["__base__"].st, N); x = np.tile(x0, (N, 1)); lens = np.array([len(p) for p in plans])
        Apad = np.array([p + [p[-1]] * (L - len(p)) for p in plans]); rows = [dict() for _ in range(N)]; nov = np.zeros(N)
        for j in range(L):
            a = Apad[:, j]; dx, P = self.base.incr(st, x, a); xn = x + dx
            for i in range(N):
                if j < lens[i]:
                    rows[i].setdefault(int(a[i]), []).append(P[i])
                    z = (xn[i] - kc.mu) / kc.sd; nov[i] += np.sqrt(((self.vis - z) ** 2).sum(1)).min() / lens[i]
            st = self.base.advance(st, P, x, xn, a); x = xn
        if self.kind == "diverse":
            V = nov; parts = dict(op=nov)
        else:
            kfv = np.array([self._kfv({b: np.array(v) for b, v in r.items()}) for r in rows])
            kfv = np.where(np.isfinite(kfv), kfv, 0.0)
            if self.kind == "kfv_op":
                V = kfv; parts = dict(op=kfv)
            else:
                hyp = sum(v for k, v in parts.items() if k != "op") if len(parts) > 1 else np.zeros(N)
                parts = dict(parts); parts["op"] = kfv
                V = self.cal["op"] * kfv + self.cal["H"] * hyp
        self.kfv_log.append(dict(n_plans=N, vmax=float(np.max(V)), vmin=float(np.min(V))))
        return V, parts, groups

    def summary(self):
        d = super().summary(); d.update(kind=self.kind, n_kfv=len(self.kfv_log))
        return d


# ------------------------------------------------------------------ law questions
def law_plan_menu(m):
    P = [[a] * 3 for a in range(m)]
    for r in range(2, m + 1):
        for S in itertools.combinations(range(m), r):
            for perm in set(itertools.permutations(S)):
                P.append(list(perm) * (6 // len(S)))
    return P


def _evidence(seq, S, n_tr, n_pr, prev=None):
    """Evidence a plan adds to the joint law hypothesis S, with diminishing returns per action and per ordered pair
    inside S (balanced evidence: the joint verdict needs every action of S and their cross transitions)."""
    s = ([prev] if prev is not None else []) + list(seq); Sset = set(S); v = 0.0
    for a in seq:
        if a in Sset:
            v += 0.5 / np.sqrt(n_tr[a] + 1)
    for i in range(1, len(s)):
        a, b = s[i - 1], s[i]
        if a in Sset and b in Sset:
            v += 1.0 / np.sqrt(n_pr[a, b] + 1)
    return v / len(S)


def kfv_joint_plan(lc, m, A_hist, rng, eps_mix=0.1):
    h = lc.history[-1] if lc.history else None
    menu = law_plan_menu(m)
    if h is None or not h["cands"] or rng.random() < eps_mix:
        return menu[int(rng.integers(len(menu)))], None
    best = h["law"]["S"] if h["law"] else []
    prev = A_hist[-1] if A_hist else None
    n_tr = np.bincount(np.asarray(A_hist, int), minlength=m) if A_hist else np.zeros(m)
    n_pr = np.zeros((m, m))
    for i in range(1, len(A_hist)):
        n_pr[A_hist[i - 1], A_hist[i]] += 1
    vals = np.zeros(len(menu))
    for c in h["cands"]:
        S = c["S"]
        if len(S) < max(len(best), 2):
            continue
        p_slow = norm.cdf((np.log(lc.tau) - np.log(max(c["lam"], 1e-12))) / 0.5); u = 4 * p_slow * (1 - p_slow)
        if np.isfinite(c["rho_mean"]) and np.isfinite(c["rho_hi"]):
            se = max((c["rho_hi"] - c["rho_lo"]) / 3.92, 1e-6); p_ex = norm.cdf((lc.rho_exact - c["rho_mean"]) / se)
            u += 4 * p_ex * (1 - p_ex)
        else:
            u += 1.0
        for i, pl in enumerate(menu):
            vals[i] += len(S) * u * _evidence(pl, S, n_tr, n_pr, prev) / len(pl)
    i = int(np.argmax(vals + 1e-9 * rng.random(len(menu))))
    return menu[i], float(vals[i])


def diverse_law_action(A_hist, m, counts):
    prev = A_hist[-1] if A_hist else None
    if prev is None:
        return int(np.argmin(counts.sum(0)))
    return int(np.argmin(counts[prev] + 1e-3 * np.arange(m)))
