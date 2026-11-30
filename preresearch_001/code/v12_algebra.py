"""V1 + V2: where can the *content* of knowledge act?

V1 (proposal invariance): a generator only orders/truncates the candidate pool. If the
screening score is computed for every candidate (pool fits the budget), the admitted
structure is identical whatever the parents' content is. Content can only matter through
truncation (budget < pool).

V2 (Koopman algebra transfer): for deterministic action-conditioned dynamics the Koopman
operator is multiplicative, K_a(fg) = (K_a f)(K_a g). Knowledge rows (operators of admitted
features) therefore *predict* the operator rows of product children. Used as the prior mean
of the child row (evidence-chosen strength), parent content enters the estimator itself.
Arms differ only in the prior mean of the child rows; feature sets are identical.

World (finite Koopman closure, depth chain x1 -> x1^2 -> x1^3, x1*x2):
  x1' = alpha_a x1 + u_a (+ process noise in variant P)
  x2' = beta_a x2 + gamma_a x1^2
  x3' = delta_a x3 + eta_a x1 x2
  o = x + obs noise
Exploratory seeds 970001-970020 (V2), 970101-970120 (V1).
"""
import itertools, time
import numpy as np
from common import lower_priority, evidence_ridge, tci, label, save

lower_priority()

MONO = [e for d in range(4) for e in itertools.product(range(4), repeat=3) if sum(e) == d]
MONO = sorted(set(MONO), key=lambda e: (sum(e), e[::-1]))
IDX = {e: i for i, e in enumerate(MONO)}
CLOSURE = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (1, 1, 0), (3, 0, 0)]
LEAVES = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
# product structure (child -> parents) used by the algebraic prior
PARENTS = {(2, 0, 0): ((1, 0, 0), (1, 0, 0)), (1, 1, 0): ((1, 0, 0), (0, 1, 0)),
           (3, 0, 0): ((2, 0, 0), (1, 0, 0))}
NA = 3


def world_params(rng=None):
    P = dict(alpha=np.array([0.9, -0.8, 0.6]), u=np.array([0.0, 0.3, -0.2]),
             beta=np.array([0.7, 0.5, -0.6]), gamma=np.array([0.8, -0.5, 0.6]),
             delta=np.array([0.6, -0.7, 0.8]), eta=np.array([0.9, 0.7, -0.8]))
    if rng is not None:  # unrelated world with the same structure
        P = {k: np.clip(v * rng.uniform(0.3, 1.2, 3) * rng.choice([-1, 1], 3), -0.9, 0.9) for k, v in P.items()}
    return P


def step(x, a, P, rng, sp):
    x1, x2, x3 = x[..., 0], x[..., 1], x[..., 2]
    n1 = P["alpha"][a] * x1 + P["u"][a] + (sp * rng.standard_normal(x1.shape) if sp > 0 else 0)
    n2 = P["beta"][a] * x2 + P["gamma"][a] * x1 ** 2
    n3 = P["delta"][a] * x3 + P["eta"][a] * x1 * x2
    return np.stack([n1, n2, n3], -1)


def rollouts(P, rng, n_ep, L, so, sp, box=1.0):
    X = rng.uniform(-box, box, (n_ep, 3))
    obs, act = [X + so * rng.standard_normal(X.shape)], []
    for t in range(L):
        a = rng.integers(0, NA, n_ep)
        X = step(X, a, P, rng, sp)
        obs.append(X + so * rng.standard_normal(X.shape)); act.append(a)
    return np.stack(obs, 1), np.stack(act, 1)  # (n_ep, L+1, 3), (n_ep, L)


def feats(O, basis):
    return np.stack([np.prod(O ** np.array(e), -1) for e in basis], -1)


def transitions(O, A):
    return O[:, :-1].reshape(-1, 3), O[:, 1:].reshape(-1, 3), A.reshape(-1)


def fit_rows(O0, O1, A, basis, targets, prior=None, tau_fixed=None):
    """rows[a][target] = coefficients over basis predicting target(o') from basis(o)."""
    Psi0, rows = feats(O0, basis), {}
    for a in range(NA):
        m = A == a
        rows[a] = {}
        for tgt in targets:
            y = feats(O1[m], [tgt])[:, 0]
            mu = None if prior is None else prior[a].get(tgt)
            if (tau_fixed is not None and mu is not None) or m.sum() < 2:
                rows[a][tgt] = mu.copy() if mu is not None else np.zeros(len(basis)); continue
            r, _, _ = evidence_ridge(Psi0[m], y, mu)
            rows[a][tgt] = r
    return rows


def product_row(rf, rg, basis):
    out, dropped = np.zeros(len(basis)), 0.0
    bi = {e: i for i, e in enumerate(basis)}
    for i, ei in enumerate(basis):
        for j, ej in enumerate(basis):
            c = rf[i] * rg[j]
            e = tuple(np.add(ei, ej))
            if e in bi: out[bi[e]] += c
            else: dropped += abs(c)
    return out, dropped


def algebra_prior(leaf_rows, basis, perm=None):
    """Recursively derive child rows from leaf rows (Koopman multiplicativity).
    perm: action relabelling of parent content (wrong-context control)."""
    pri = {a: {} for a in range(NA)}
    for a in range(NA):
        src = a if perm is None else perm[a]
        rows = {e: leaf_rows[src][e] for e in LEAVES}
        rows[(0, 0, 0)] = np.eye(len(basis))[0]
        for child in [(2, 0, 0), (1, 1, 0), (3, 0, 0)]:
            f, g = PARENTS[child]
            rows[child], _ = product_row(rows[f], rows[g], basis)
            pri[a][child] = rows[child]
    return pri


def predict(rows, basis, O0, Aseq):
    z = feats(O0, basis)
    li = [basis.index(e) for e in LEAVES]
    out = []
    for t in range(Aseq.shape[1]):
        zn = np.zeros_like(z)
        for a in range(NA):
            m = Aseq[:, t] == a
            R = np.stack([rows[a][e] if e != (0, 0, 0) else np.eye(len(basis))[0] for e in basis])
            zn[m] = z[m] @ R.T
        z = np.clip(zn, -1e6, 1e6)
        out.append(z[:, li])
    return np.stack(out, 1)


def nmse(pred, truth):
    v = truth.reshape(-1, 3).var(0)
    return float((((pred - truth) ** 2).mean((0, 1)) / v).mean())


def run_v2(seeds, n_list, so, sp, H=10, train_box=1.0, test_box=1.0):
    res = {n: {k: [] for k in ["R", "A_same", "A_pure", "A_prev", "W_act", "U_unrel", "Z_rand", "D_all"]} for n in n_list}
    basis, nonconst = CLOSURE, [e for e in CLOSURE if e != (0, 0, 0)]
    kids = [(2, 0, 0), (1, 1, 0), (3, 0, 0)]
    for s in seeds:
        rng = np.random.default_rng(s)
        P = world_params()
        Ot, At = rollouts(P, rng, 300, H, so, sp, test_box)     # test
        Op, Ap = rollouts(P, rng, 40, 10, so, sp, train_box)               # previous lifetime (400 transitions)
        PU = world_params(np.random.default_rng(s + 50000))
        Ou, Au = rollouts(PU, rng, 40, 10, so, sp, train_box)              # unrelated world, same structure
        Ol, Al = rollouts(P, rng, 40, 10, so, sp, train_box)               # current lifetime stream
        o0p, o1p, ap = transitions(Op, Ap)
        o0u, o1u, au = transitions(Ou, Au)
        prev_leaf = fit_rows(o0p, o1p, ap, basis, LEAVES)
        unrel_leaf = fit_rows(o0u, o1u, au, basis, LEAVES)
        for n in n_list:
            o0, o1, a = transitions(Ol, Al)
            o0, o1, a = o0[:n], o1[:n], a[:n]
            leaf = fit_rows(o0, o1, a, basis, LEAVES)
            arms = {}
            arms["R"] = {**{x: dict(leaf[x]) for x in range(NA)}}
            kidR = fit_rows(o0, o1, a, basis, kids)
            for x in range(NA): arms["R"][x].update(kidR[x])
            pri_same = algebra_prior(leaf, basis)
            pri_prev = algebra_prior(prev_leaf, basis)
            pri_perm = algebra_prior(leaf, basis, perm=[1, 2, 0])
            pri_unrel = algebra_prior(unrel_leaf, basis)
            rngz = np.random.default_rng(s + 7)
            pri_rand = {x: {k: rngz.standard_normal(len(basis)) * np.linalg.norm(pri_same[x][k]) / np.sqrt(len(basis))
                            for k in kids} for x in range(NA)}
            for name, pri, base_leaf, pure in [("A_same", pri_same, leaf, False), ("A_pure", pri_same, leaf, True),
                                                ("A_prev", pri_prev, leaf, False), ("W_act", pri_perm, leaf, False),
                                                ("U_unrel", pri_unrel, leaf, False), ("Z_rand", pri_rand, leaf, False)]:
                kid = fit_rows(o0, o1, a, basis, kids, prior=pri, tau_fixed=(1 if pure else None))
                arms[name] = {x: {**base_leaf[x], **kid[x]} for x in range(NA)}
            # direct learner with all data (previous + current), isotropic prior: Theorem N4 reference
            D = fit_rows(np.vstack([o0p, o0]), np.vstack([o1p, o1]), np.concatenate([ap, a]), basis, nonconst)
            arms["D_all"] = D
            for k, rows in arms.items():
                res[n][k].append(nmse(predict(rows, basis, Ot[:, 0], At), Ot[:, 1:]))
    return res


def summarize_v2(res):
    out = {}
    for n, d in res.items():
        out[n] = {"nmse_gmean": {k: float(np.exp(np.mean(np.log(v)))) for k, v in d.items()}}
        for k in d:
            if k == "R": continue
            c = tci(np.log(np.array(d[k]) / np.array(d["R"])))
            c["verdict"] = label(c); out[n][f"{k}/R"] = c
        for k in ["W_act", "U_unrel", "Z_rand", "A_prev", "D_all"]:
            c = tci(np.log(np.array(d[k]) / np.array(d["A_same"])))
            c["verdict"] = label(c); out[n][f"{k}/A_same"] = c
    return out


# ---------------- V1: proposal invariance -----------------
def generator_order(kind, admitted, pool, rng):
    if kind == "enum":
        return list(pool)
    if kind == "random":
        return [pool[i] for i in rng.permutation(len(pool))]
    adm = [e for e in admitted if e != (0, 0, 0)]
    if kind == "knowledge":
        first = [tuple(np.add(f, g)) for f, g in itertools.combinations_with_replacement(adm, 2)]
    elif kind == "wrongbind":  # products that involve x3 (no role in the closure) first
        first = [e for e in pool if e[2] > 0]
    first = [e for e in dict.fromkeys(first) if e in pool]
    return first + [e for e in pool if e not in first]


def structure_search(O0, O1, A, kind, Bp, rng, rounds=5):
    basis = [(0, 0, 0)] + LEAVES
    ntr = int(0.7 * len(A))
    for _ in range(rounds):
        tg = [e for e in basis if e != (0, 0, 0)]
        rows = fit_rows(O0[:ntr], O1[:ntr], A[:ntr], basis, tg)
        Psi = feats(O0[:ntr], basis)
        resid = []
        for a in range(NA):
            m = A[:ntr] == a
            R = np.stack([rows[a][e] for e in tg], 1)
            resid.append((m, feats(O1[:ntr][m], tg) - Psi[m] @ R))
        pool = [e for e in MONO if e not in basis and sum(e) >= 2]
        cand = generator_order(kind, basis, pool, rng)[:Bp]
        best, bs = None, -1
        for c in cand:
            v = feats(O0[:ntr], [c])[:, 0]
            sc = 0
            for m, r in resid:
                vv = v[m] - v[m].mean()
                rr = r - r.mean(0)
                cc = np.abs(vv @ rr) / (np.linalg.norm(vv) * np.linalg.norm(rr, axis=0) + 1e-12)
                sc = max(sc, cc.max())
            if sc > bs: best, bs = c, sc
        if best is None: break
        def val_err(bas, tg_eval=tuple(tg)):
            # closure deficit of the *current* lifted state (all admitted features), not only
            # of the observed leaves: admission on the use horizon of the lifted model
            rw = fit_rows(O0[:ntr], O1[:ntr], A[:ntr], bas, list(tg_eval))
            Pv, err = feats(O0[ntr:], bas), 0.0
            sd = feats(O1[ntr:], list(tg_eval)).std(0) + 1e-9
            for a in range(NA):
                m = A[ntr:] == a
                Y = feats(O1[ntr:][m], list(tg_eval))
                R = np.stack([rw[a][e] for e in tg_eval], 1)
                err += (((Y - Pv[m] @ R) / sd) ** 2).sum()
            return err
        if val_err(basis + [best]) < 0.99 * val_err(basis):
            basis = basis + [best]
        else:
            break
    return basis


def run_v1(seeds, n, so, Bps, H=10):
    out = {}
    for Bp in Bps:
        sets, errs = {k: [] for k in ["enum", "knowledge", "wrongbind", "random"]}, {k: [] for k in ["enum", "knowledge", "wrongbind", "random"]}
        for s in seeds:
            rng = np.random.default_rng(s)
            P = world_params()
            Ot, At = rollouts(P, rng, 200, H, so, 0.0)
            Ol, Al = rollouts(P, rng, 60, 10, so, 0.0)
            o0, o1, a = transitions(Ol, Al)
            o0, o1, a = o0[:n], o1[:n], a[:n]
            for k in sets:
                b = structure_search(o0, o1, a, k, Bp, np.random.default_rng(s + 3))
                tg = [e for e in b if e != (0, 0, 0)]
                rows = fit_rows(o0, o1, a, b, tg)
                sets[k].append(sorted(b)); errs[k].append(nmse(predict(rows, b, Ot[:, 0], At), Ot[:, 1:]))
        same = sum(1 for i in range(len(seeds)) if len({tuple(sets[k][i]) for k in sets}) == 1)
        closure_found = {k: sum(1 for b in v if set(CLOSURE) <= set(b)) for k, v in sets.items()}
        cmp = {}
        for k in ["enum", "wrongbind", "random"]:
            c = tci(np.log(np.array(errs[k]) / np.array(errs["knowledge"]))); c["verdict"] = label(c); cmp[f"{k}/knowledge"] = c
        out[Bp] = {"identical_admitted_sets": f"{same}/{len(seeds)}", "closure_found": closure_found,
                   "nmse_gmean": {k: float(np.exp(np.mean(np.log(v)))) for k, v in errs.items()}, "ratios": cmp}
    return out


if __name__ == "__main__":
    t0 = time.time()
    rec = {"script": "v12_algebra.py", "pool_size": len([e for e in MONO if sum(e) >= 2])}
    rec["V1_proposal_invariance"] = run_v1(list(range(970101, 970121)), n=240, so=0.01, Bps=[16, 3, 1])
    print("V1 done", round(time.time() - t0, 1)); t1 = time.time()
    rec["V2a_algebra_vs_refit_rows_NOTE"] = "A_pure == relift-equivalent derivation of feature rows from leaf rows; KC-LOOM already relifts (kcloom/knowledge.py rollout_np), so this is a consistency check, not a content-effect mechanism"
    rec["V2_algebra"] = {}
    for tag, so, sp, tb in [("det_obs0.01_insupport", 0.01, 0.0, 1.0), ("det_obs0.01_shift", 0.01, 0.0, 0.5),
                            ("det_obs0.05_shift", 0.05, 0.0, 0.5), ("proc0.05_obs0.01_shift", 0.01, 0.05, 0.5)]:
        r = run_v2(list(range(970001, 970021)), [24, 48, 96, 192, 384], so, sp, train_box=tb, test_box=1.0)
        rec["V2_algebra"][tag] = summarize_v2(r)
        print(tag, "done", round(time.time() - t1, 1))
    rec["elapsed_s"] = time.time() - t0
    print("sha", save("V12_ALGEBRA_RESULTS.json", rec))
