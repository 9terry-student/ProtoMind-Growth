"""LawCore: explanation candidates (conserved quantities), conditional laws, exact vs approximate, active
counterexample search, and use of the law inside prediction.

Candidates   q(x) = phi(x) . w over a Core feature dictionary phi = [x_i, x_i x_j] (+ Core-generated tanh
             ridge features for non-polynomial laws). For every action subset S (condition), the slowest
             direction solves the generalized eigenproblem  C_dphi^S w = lam C_phi w  (slow-feature analysis
             restricted to transitions under actions in S).
Validity     lam_S < tau (slowness).  Not sufficient (R004 B-4: degree-2 approximations of non-polynomial
             invariants pass slowness tests), so:
Exactness    lag test: rho = Var(q_{t+2}-q_t) / Var(q_{t+1}-q_t) on consecutive S-transitions. Exact invariant +
             independent observation noise -> rho ~ 1 (both are 2 sigma_q^2); a drifting approximate quantity
             accumulates -> rho > 1. Decided with a per-episode CI (exact: upper < 1.35; approximate: lower > 1.35).
Condition    S* = the largest action subset with a valid exact law (ties: smaller lam). Actions outside S* are
             reported as violating (conditional law). |S*| = 1 means 'no law common to several actions'.
Revision     every new batch of evidence re-derives (w, S*); changes of S* are logged as REVISION events
             (counterexample: an action leaves S*; scope expansion: an action joins).
Questions    active law testing: the next action is the one whose per-action verdict is most uncertain
             (fewest transitions, smallest margin to the decision threshold).
Use          law projection inside closed-form rollouts (one Newton step back to q(x_hat) = q(x_0) after actions
             in S*), adopted only if it improves the Core's own held-out error (ledger credit).
Provenance: EXTERNAL_RESEARCH_AGENT; feature dictionary family HUMAN_SPECIFIED_PRIOR, instances CORE_GENERATED."""
import itertools
import numpy as np
from scipy import linalg as sla
from scipy import stats as sst


class LawCore:
    def __init__(self, d_o, m, seed, tanh_feats=8, tau=0.05, rho_exact=1.35, knots=0):
        self.d_o, self.m, self.tau, self.rho_exact, self.knots = d_o, m, tau, rho_exact, knots
        self.rng = np.random.default_rng(int(seed) % (2 ** 32))
        self.n_tanh = tanh_feats; self.W = None; self.mu = None
        self.history = []; self.law = None

    # ------------------------------------------------------------ dictionary
    def _init(self, eps):
        O = np.vstack([e["O"] for e in eps]); self.mu, self.sd = O.mean(0), O.std(0) + 1e-6
        X = (O - self.mu) / self.sd
        if self.n_tanh:
            U, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
            W = []; B = []
            for r in range(self.n_tanh):
                W.append(Vt[r % self.d_o] * (0.7 + 0.4 * (r // self.d_o)) + self.rng.normal(0, 0.25, self.d_o)); B.append(self.rng.normal(0, 0.6))
            self.W, self.B = np.array(W), np.array(B)
        if self.knots:
            # additive 1-D basis per coordinate: tanh(2 (x_i - c_k)), knots at Core data quantiles
            Wk, Bk = [], []
            for i in range(self.d_o):
                for c in np.quantile(X[:, i], np.linspace(0.08, 0.92, self.knots)):
                    w = np.zeros(self.d_o); w[i] = 2.0; Wk.append(w); Bk.append(-2.0 * c)
            Wk, Bk = np.array(Wk), np.array(Bk)
            self.W = Wk if self.W is None else np.vstack([self.W, Wk]); self.B = Bk if not self.n_tanh else np.r_[self.B, Bk]

    def phi(self, O):
        X = (np.atleast_2d(O) - self.mu) / self.sd
        cols = [X]
        iu = np.triu_indices(self.d_o)
        cols.append((X[:, :, None] * X[:, None, :])[:, iu[0], iu[1]])
        if self.W is not None:
            cols.append(np.tanh(X @ self.W.T + self.B))
        return np.concatenate(cols, 1)

    def grad_phi(self, x):
        """d phi / d x at one standardised point x (d_o,) -> (n_phi, d_o)."""
        d = self.d_o; rows = [np.eye(d)]
        iu = np.triu_indices(d)
        G = np.zeros((len(iu[0]), d))
        for k, (i, j) in enumerate(zip(*iu)):
            G[k, i] += x[j]; G[k, j] += x[i]
        rows.append(G)
        if self.W is not None:
            t = np.tanh(self.W @ x + self.B)
            rows.append((1 - t ** 2)[:, None] * self.W)
        return np.vstack(rows)

    # ------------------------------------------------------------ analysis
    def _transitions(self, eps):
        P0, P1, A, E = [], [], [], []
        for k, e in enumerate(eps):
            F = self.phi(e["O"])
            P0.append(F[:-1]); P1.append(F[1:]); A.append(e["A"]); E.append(np.full(len(e["A"]), k))
        return np.vstack(P0), np.vstack(P1), np.concatenate(A), np.concatenate(E)

    def analyse(self, eps, now=None):
        if self.mu is None:
            self._init(eps)
        P0, P1, A, E = self._transitions(eps)
        Fall = np.vstack([self.phi(e["O"]) for e in eps]); Fm = Fall.mean(0)
        Cphi = np.cov((Fall - Fm).T) + 1e-6 * np.eye(Fall.shape[1])
        D = P1 - P0
        cands = []
        for r in range(self.m, 0, -1):
            for S in itertools.combinations(range(self.m), r):
                k = np.isin(A, S)
                if k.sum() < 20:
                    continue
                Cd = D[k].T @ D[k] / k.sum() + 1e-9 * np.eye(D.shape[1])
                lam, V = sla.eigh(Cd, Cphi)
                w = V[:, 0] / np.sqrt(V[:, 0] @ Cphi @ V[:, 0])
                rho = self._lag(eps, w, S)
                cands.append(dict(S=list(S), lam=float(lam[0]), lam_next=float(lam[1]), w=w, rho=rho))
        for c in cands:
            c["status"] = ("EXACT" if c["lam"] < self.tau and c["rho"]["hi"] < self.rho_exact else
                           "APPROX" if c["rho"]["lo"] > self.rho_exact else
                           "DEFER" if c["lam"] < self.tau and (np.isnan(c["rho"]["mean"]) or c["rho"]["mean"] < self.rho_exact) else "NONE")
        valid = [c for c in cands if c["status"] == "EXACT"]
        approx = [c for c in cands if c["status"] == "APPROX"]
        defer = [c for c in cands if c["status"] == "DEFER" and len(c["S"]) >= 2]
        best = sorted(valid, key=lambda c: (-len(c["S"]), c["lam"]))[0] if valid else None
        # the leading open hypothesis: a larger condition set still in evidence shortage
        lead = sorted(defer, key=lambda c: (-len(c["S"]), c["lam"]))
        lead = [c for c in lead if best is None or len(c["S"]) > len(best["S"])]
        self.open_hyp = dict(S=lead[0]["S"], rho=lead[0]["rho"]) if lead else None
        per_action = self.per_action(eps, best["w"] if best else (cands[0]["w"] if cands else None))
        rec = dict(t=now, n_eps=len(eps), law=None if best is None else dict(S=best["S"], lam=best["lam"], rho=best["rho"]),
                   n_valid=len(valid), n_approx=len(approx), open_hypothesis=self.open_hyp,
                   approx_sets=[c["S"] for c in approx][:6], per_action=per_action,
                   cands=[dict(S=c["S"], lam=c["lam"], rho_mean=c["rho"]["mean"], rho_lo=c["rho"]["lo"], rho_hi=c["rho"]["hi"], status=c["status"]) for c in cands])
        old = self.law
        self.law = None if best is None else dict(S=best["S"], w=best["w"], lam=best["lam"])
        oldS = None if old is None else old["S"]; newS = None if best is None else best["S"]
        if oldS != newS:
            rec["revision"] = dict(frm=oldS, to=newS,
                                   kind=("COUNTEREXAMPLE" if (oldS and newS is not None and len(newS) < len(oldS)) or (oldS and newS is None)
                                         else "SCOPE_EXPANSION" if (oldS and newS and len(newS) > len(oldS)) else "NEW" if not oldS else "CHANGE"))
        self.history.append(rec)
        return rec

    def _lag(self, eps, w, S, n_boot=300):
        """Pooled lag ratio sum d2^2/n2 / sum d1^2/n1 with an episode bootstrap CI (power over per-episode means)."""
        s1, n1, s2, n2 = [], [], [], []
        for e in eps:
            q = self.phi(e["O"]) @ w; a = e["A"]
            ok1 = np.isin(a, S); d1 = (q[1:] - q[:-1])[ok1]
            ok2 = ok1[:-1] & ok1[1:]; d2 = (q[2:] - q[:-2])[ok2]
            s1.append((d1 ** 2).sum()); n1.append(len(d1)); s2.append((d2 ** 2).sum()); n2.append(len(d2))
        s1, n1, s2, n2 = map(np.array, (s1, n1, s2, n2))
        if n2.sum() < 8 or n1.sum() < 8:
            return dict(mean=np.nan, lo=-np.inf, hi=np.inf, n=int(n2.sum()))
        est = (s2.sum() / n2.sum()) / (s1.sum() / n1.sum() + 1e-12)
        r = np.random.default_rng(0); bs = []
        for _ in range(n_boot):
            i = r.integers(len(eps), size=len(eps))
            if n2[i].sum() > 0 and n1[i].sum() > 0:
                bs.append((s2[i].sum() / n2[i].sum()) / (s1[i].sum() / n1[i].sum() + 1e-12))
        lo, hi = np.quantile(bs, [0.025, 0.975])
        return dict(mean=float(est), lo=float(lo), hi=float(hi), n=int(n2.sum()))

    def per_action(self, eps, w):
        if w is None:
            return {}
        out = {}
        Fall = np.vstack([self.phi(e["O"]) for e in eps]); vq = np.var(Fall @ w) + 1e-12
        for a in range(self.m):
            vals = []
            for e in eps:
                q = self.phi(e["O"]) @ w; k = e["A"] == a
                if k.sum() >= 2:
                    vals.append(np.mean((q[1:] - q[:-1])[k] ** 2) / vq)
            out[a] = dict(n_eps=len(vals), n=int(sum((e["A"] == a).sum() for e in eps)),
                          r=float(np.mean(vals)) if vals else None, r_sd=float(np.std(vals)) if len(vals) > 1 else None)
        return out

    # ------------------------------------------------------------ questions
    def next_action(self, A_hist, rng):
        """Active law testing. If an open (DEFER) law hypothesis exists, the Core runs consecutive actions inside its
        condition set (the evidence the lag test lacks) and occasionally probes outside it (counterexample search);
        otherwise it probes the most uncertain per-action verdict."""
        oh = getattr(self, "open_hyp", None)
        if oh is not None and rng.random() < 0.75:
            return int(rng.choice(oh["S"]))
        return int(rng.choice(self.m, p=self.next_action_probs()))

    def next_action_probs(self):
        """Most uncertain per-action verdict first (softmax over uncertainty)."""
        h = self.history[-1] if self.history else None
        if h is None or not h["per_action"]:
            return np.ones(self.m) / self.m
        u = np.zeros(self.m)
        thr = self.tau
        for a, v in h["per_action"].items():
            a = int(a)
            if v["r"] is None:
                u[a] = 10.0; continue
            se = (v["r_sd"] or v["r"]) / np.sqrt(max(v["n_eps"], 1))
            margin = abs(np.log((v["r"] + 1e-9) / thr))
            u[a] = 1.0 / np.sqrt(v["n"] + 1) + se / (margin + 0.1)
        p = np.exp((u - u.max()) / (u.std() + 1e-9)); p = 0.8 * p / p.sum() + 0.2 / self.m
        return p

    # ------------------------------------------------------------ use in prediction
    def project(self, O_pred, O0, A_fut):
        """One Newton step per rollout step back to the law's level set (only after actions in S*)."""
        if self.law is None:
            return O_pred
        w, S = self.law["w"], self.law["S"]
        out = O_pred.copy()
        for i in range(len(out)):
            q0 = self.phi(O0[i:i + 1]) @ w
            for j in range(out.shape[1]):
                if A_fut[i, j] not in S:
                    continue
                x = (out[i, j] - self.mu) / self.sd
                q = self.phi(out[i, j:j + 1]) @ w
                g = self.grad_phi(x).T @ w                     # dq/dx (standardised)
                x = x - (q - q0) * g / (g @ g + 1e-9)
                out[i, j] = x * self.sd + self.mu
        return out
