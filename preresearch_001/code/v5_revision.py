"""V5: Retain / Forget / Revise as exact operations on sufficient statistics, and
dependency-aware revision through the knowledge DAG (prior links).

Knowledge item = (sufficient statistics G, b, n, yy per row) + prior link (mean from a parent item).
 Forget  : subtract the statistics of a revoked data block (downdate) == refit without it.
 Revise  : when a parent's posterior changes, every child whose prior mean is linked to it is
           recomputed from its own unchanged statistics (O(d^3)), no replay of child data.
Scenario (V2 world): parent learned in life 0; child formed in life 1 with parent prior (Q-form);
the world's action-2 law then changes; the parent receives new action-2 data and forgets its
old action-2 data. Child variants: frozen (immutable certified, OMEGA/NOUS style), dependency-aware
recompute, scratch (child data only).  Seeds 970501-970520 (exploratory).
"""
import time
import numpy as np
from common import lower_priority, tci, label, save
import v2_reuse_forms as w

lower_priority()


class Row:
    """Bayesian linear regression row kept only as sufficient statistics."""
    def __init__(self, d):
        self.G, self.b, self.n, self.yy = np.zeros((d, d)), np.zeros(d), 0, 0.0

    def add(self, Psi, y, sign=1):
        self.G += sign * Psi.T @ Psi; self.b += sign * Psi.T @ y
        self.n += sign * len(y); self.yy += sign * float(y @ y)

    def posterior(self, m, taus=(1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3)):
        d = len(self.b); best = None
        for tau in taus:
            A = self.G + tau * np.eye(d)
            L = np.linalg.cholesky(A)
            bc = self.b - self.G @ m
            z = np.linalg.solve(L, bc)
            yc_yc = self.yy - 2 * m @ self.b + m @ self.G @ m
            quad = yc_yc - z @ z
            logdet = 2 * np.log(np.diag(L)).sum() - d * np.log(tau)
            s2 = max(quad / max(self.n, 1), 1e-300)
            le = -0.5 * (self.n * np.log(2 * np.pi * s2) + logdet + self.n)
            if best is None or le > best[1]:
                best = (m + np.linalg.solve(L.T, z), le)
        return best


def model_from(rows, NA, D, NF, use_prior=None):
    W = np.zeros((NA, D, NF))
    for a in range(NA):
        for i in range(D):
            m = np.zeros(NF) if use_prior is None else use_prior[a, i]
            if use_prior is not None:
                rp, lp = rows[a][i].posterior(m)
                r0, l0 = rows[a][i].posterior(np.zeros(NF))
                W[a, i] = rp if lp > l0 else r0
            else:
                W[a, i] = rows[a][i].posterior(m)[0]
    return {"W": W, "c": np.zeros((NA, D)), "extra": None}


def collect(o0, o1, a, NA, D, NF):
    rows = [[Row(NF) for _ in range(D)] for _ in range(NA)]
    P0 = w.phi(o0)
    for x in range(NA):
        m = a == x
        for i in range(D): rows[x][i].add(P0[m], o1[m, i])
    return rows


def run(seeds, n_child=24, n_par_new=150):
    NA, D, NF = w.NA, w.D, w.NF
    exact, res = [], {k: [] for k in ["frozen", "recompute", "scratch", "parent_old_as_is"]}
    for s in seeds:
        rng = np.random.default_rng(s)
        W0 = w.make_world(rng)
        Op, Ap = w.rollouts(W0, rng, 60, 10); o0p, o1p, ap = w.trans(Op, Ap)
        prow = collect(o0p, o1p, ap, NA, D, NF)
        parent = model_from(prow, NA, D, NF)
        # child life (world still W0): Q-form prior from parent
        Oc, Ac = w.rollouts(W0, rng, 3, 10); o0c, o1c, ac = w.trans(Oc, Ac)
        o0c, o1c, ac = o0c[:n_child], o1c[:n_child], ac[:n_child]
        crow = collect(o0c, o1c, ac, NA, D, NF)
        child_frozen = model_from(crow, NA, D, NF, use_prior=parent["W"])
        # world change: action-2 law replaced
        W1 = W0.copy(); W1[2] = w.make_world(np.random.default_rng(s + 900))[2]
        On, An = w.rollouts(W1, rng, 30, 10); o0n, o1n, an = w.trans(On, An)
        keep = an == 2
        o0n, o1n, an = o0n[keep][:n_par_new], o1n[keep][:n_par_new], an[keep][:n_par_new]
        # Forget: downdate parent's old action-2 statistics; add new action-2 data
        P0p = w.phi(o0p); m2 = ap == 2
        for i in range(D):
            prow[2][i].add(P0p[m2], o1p[m2, i], sign=-1)
        # exactness check of a partial downdate: revoke a random half of action-0 data from a
        # separate copy and compare posterior means with a refit on the remaining half
        m0 = np.where(ap == 0)[0]; rev = rng.choice(m0, len(m0) // 2, replace=False)
        cp = collect(o0p, o1p, ap, NA, D, NF)
        for i in range(D): cp[0][i].add(P0p[rev], o1p[rev, i], sign=-1)
        keepm = np.ones(len(ap), bool); keepm[rev] = False
        ref = collect(o0p[keepm], o1p[keepm], ap[keepm], NA, D, NF)
        exact.append(max(float(np.abs(cp[0][i].posterior(np.zeros(NF))[0] - ref[0][i].posterior(np.zeros(NF))[0]).max())
                         for i in range(D)))
        P0n = w.phi(o0n)
        for i in range(D): prow[2][i].add(P0n, o1n[:, i])
        parent_rev = model_from(prow, NA, D, NF)
        # Revise: child's statistics unchanged, prior link re-evaluated with the revised parent
        child_re = model_from(crow, NA, D, NF, use_prior=parent_rev["W"])
        child_scr = model_from(crow, NA, D, NF)
        Ot, At = w.rollouts(W1, rng, 300, 8)
        res["frozen"].append(w.nmse_H(child_frozen, Ot, At))
        res["recompute"].append(w.nmse_H(child_re, Ot, At))
        res["scratch"].append(w.nmse_H(child_scr, Ot, At))
        res["parent_old_as_is"].append(w.nmse_H(parent, Ot, At))
    out = {"downdate_max_abs_diff": float(max(exact)),
           "nmse_gmean": {k: float(np.exp(np.mean(np.log(v)))) for k, v in res.items()}}
    for k in ["frozen", "scratch", "parent_old_as_is"]:
        c = tci(np.log(np.array(res["recompute"]) / np.array(res[k]))); c["verdict"] = label(c)
        out[f"recompute/{k}"] = c
    return out


if __name__ == "__main__":
    t0 = time.time()
    out = run(list(range(970501, 970521)))
    out["elapsed_s"] = time.time() - t0
    print("sha", save("V5_REVISION_RESULTS.json", {"script": "v5_revision.py", **out}))
    print({k: v for k, v in out.items()})
