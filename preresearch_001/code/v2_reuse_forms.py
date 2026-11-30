"""V2: the form in which knowledge enters decides whether its *content* can matter.

Three reuse forms of the same parent knowledge (a predictor learned in a previous lifetime):
  S  structure only  : parent's feature set proposed, coefficients re-estimated freely
                       (NOUS expression trees; see V1 - content-invariant when the pool is screened)
  F  compiled function: the parent's full prediction f_par(x,a) enters as ONE regressor per output
                       (ASTRA EBOF / K2 'operator' kind: exported operator used as a feature)
  P  prior on coefficients: parent's coefficients are the prior mean, strength chosen by
                       marginal likelihood per (action, output) row (hierarchical / empirical Bayes)
  Q  P + inferred applicability: parent-mean prior vs isotropic prior compared by marginal
                       likelihood pooled over the outputs of each action (QPA knowledge-as-prior)
Content controls (same shape, different content): correct, wrongbind (variable permutation),
actperm (action relabelling), random (same norm).  World for the new life: same / changed
(one action's law changed) / unrelated.  Reference: none (isotropic, direct) and D_all
(direct learner with the previous lifetime's raw data too; Theorem N4 reference).
Metric: H=8 relift NMSE on fresh test episodes.  Seeds 970201-970220 (exploratory).
"""
import itertools, time
import numpy as np
from common import lower_priority, evidence_ridge, tci, label, save

lower_priority()
D, NA, SIG = 4, 3, 0.05
MONO = [e for k in range(3) for e in itertools.product(range(3), repeat=D) if sum(e) == k]
MONO = sorted(set(MONO), key=lambda e: (sum(e), e[::-1]))
NF = len(MONO)


def phi(X):
    return np.stack([np.prod(X ** np.array(e), -1) for e in MONO], -1)


def make_world(rng):
    W = np.zeros((NA, D, NF))
    for a in range(NA):
        for i in range(D):
            W[a, i, MONO.index(tuple(int(k == i) for k in range(D)))] = rng.uniform(0.4, 0.85) * rng.choice([-1, 1])
            j = (i + 1 + rng.integers(0, D - 1)) % D
            W[a, i, MONO.index(tuple(int(k == j) for k in range(D)))] += rng.uniform(-0.4, 0.4)
            p, q = rng.choice(D, 2, replace=True)
            e = [0] * D; e[p] += 1; e[q] += 1
            W[a, i, MONO.index(tuple(e))] += rng.uniform(-0.5, 0.5)
            W[a, i, 0] += rng.uniform(-0.2, 0.2)
    return W


def rollouts(W, rng, n_ep, L):
    X = rng.uniform(-1, 1, (n_ep, D))
    O, A = [X + SIG * rng.standard_normal(X.shape)], []
    for t in range(L):
        a = rng.integers(0, NA, n_ep)
        X = np.clip(np.einsum("nf,ndf->nd", phi(X), W[a]), -2, 2)
        O.append(X + SIG * rng.standard_normal(X.shape)); A.append(a)
    return np.stack(O, 1), np.stack(A, 1)


def trans(O, A):
    return O[:, :-1].reshape(-1, D), O[:, 1:].reshape(-1, D), A.reshape(-1)


def fit(o0, o1, a, prior=None, extra=None, sel=None):
    """Returns predictor rows. prior: (NA,D,NF) prior means. extra: callable giving one
    compiled-function regressor per output (F form)."""
    P0 = phi(o0)
    model = {"W": np.zeros((NA, D, NF)), "c": np.zeros((NA, D)), "extra": extra}
    for x in range(NA):
        m = a == x
        if m.sum() < 2:
            if prior is not None and sel is None: model["W"][x] = prior[x]
            continue
        for i in range(D):
            if extra is not None:
                f = extra(o0[m], x)[:, i:i + 1]
                Z = np.hstack([f, P0[m]])
                r, _, _ = evidence_ridge(Z, o1[m, i])
                model["c"][x, i], model["W"][x, i] = r[0], r[1:]
            elif sel is None:
                mu = None if prior is None else prior[x, i]
                r, _, _ = evidence_ridge(P0[m], o1[m, i], mu)
                model["W"][x, i] = r
        if prior is not None and sel is not None and m.sum() >= 2:
            # applicability of the parent prior is itself inferred: parent-mean vs zero-mean
            # prior compared by marginal likelihood, per row ('row') or pooled per action ('action')
            fits = [(evidence_ridge(P0[m], o1[m, i], prior[x, i]), evidence_ridge(P0[m], o1[m, i], None)) for i in range(D)]
            if sel == "action":
                use = sum(fp[2] for fp, f0 in fits) > sum(f0[2] for fp, f0 in fits)
                for i, (fp, f0) in enumerate(fits):
                    model["W"][x, i] = fp[0] if use else f0[0]
                model.setdefault("use", []).append(bool(use))
            else:
                for i, (fp, f0) in enumerate(fits):
                    model["W"][x, i] = fp[0] if fp[2] > f0[2] else f0[0]
                    model.setdefault("use", []).append(bool(fp[2] > f0[2]))
    return model


def predict_step(model, X, a):
    out = np.einsum("nf,ndf->nd", phi(X), model["W"][a])
    if model["extra"] is not None:
        for x in range(NA):
            m = a == x
            if m.any(): out[m] += model["c"][x] * model["extra"](X[m], x)
    return np.clip(out, -3, 3)


def nmse_H(model, Ot, At):
    X, err = Ot[:, 0], []
    for t in range(At.shape[1]):
        X = predict_step(model, X, At[:, t]); err.append((X - Ot[:, t + 1]) ** 2)
    v = Ot.reshape(-1, D).var(0)
    return float((np.stack(err, 1).mean((0, 1)) / v).mean())


def permute_vars(Wp, perm):
    """Same-shape, wrong-binding parent: relabel variables (inputs and outputs) by perm."""
    fmap = [MONO.index(tuple(e[perm[k]] for k in range(D))) for e in MONO]
    Wn = np.zeros_like(Wp)
    for a in range(NA):
        for i in range(D):
            Wn[a, i] = Wp[a, perm[i]][fmap]
    return Wn


def run(seeds, n_list, H=8):
    arms = ["none", "D_all", "F_correct", "F_wrongbind", "F_actperm", "F_random",
            "P_correct", "P_wrongbind", "P_actperm", "P_random",
            "Q_correct", "Q_wrongbind", "Q_actperm", "Q_random"]
    res = {w: {n: {k: [] for k in arms} for n in n_list} for w in ["same", "changed", "unrelated"]}
    for s in seeds:
        rng = np.random.default_rng(s)
        W0 = make_world(rng)
        Op, Ap = rollouts(W0, rng, 60, 10)                      # previous lifetime, 600 transitions
        o0p, o1p, ap = trans(Op, Ap)
        par = fit(o0p, o1p, ap)                                # parent knowledge (coefficients)
        Wp = par["W"]
        perm = [1, 2, 3, 0]
        cand = {"correct": Wp, "wrongbind": permute_vars(Wp, perm), "actperm": Wp[[1, 2, 0]],
                "random": rng.standard_normal(Wp.shape) * (np.linalg.norm(Wp) / np.sqrt(Wp.size))}
        for w in res:
            Wn = W0.copy()
            if w == "changed":
                Wn[2] = make_world(np.random.default_rng(s + 900))[2]
            elif w == "unrelated":
                Wn = make_world(np.random.default_rng(s + 901))
            Ot, At = rollouts(Wn, rng, 300, H)
            Ol, Al = rollouts(Wn, rng, 40, 10)
            o0a, o1a, aa = trans(Ol, Al)
            for n in n_list:
                o0, o1, a = o0a[:n], o1a[:n], aa[:n]
                r = res[w][n]
                r["none"].append(nmse_H(fit(o0, o1, a), Ot, At))
                r["D_all"].append(nmse_H(fit(np.vstack([o0p, o0]), np.vstack([o1p, o1]), np.concatenate([ap, a])), Ot, At))
                for c, Wc in cand.items():
                    ex = (lambda Wc: (lambda X, x: np.einsum("nf,df->nd", phi(X), Wc[x])))(Wc)
                    r[f"F_{c}"].append(nmse_H(fit(o0, o1, a, extra=ex), Ot, At))
                    r[f"P_{c}"].append(nmse_H(fit(o0, o1, a, prior=Wc), Ot, At))
                    r[f"Q_{c}"].append(nmse_H(fit(o0, o1, a, prior=Wc, sel="action"), Ot, At))
    out = {}
    for w, dn in res.items():
        out[w] = {}
        for n, d in dn.items():
            o = {"nmse_gmean": {k: float(np.exp(np.mean(np.log(v)))) for k, v in d.items()}}
            for k in d:
                if k != "none":
                    c = tci(np.log(np.array(d[k]) / np.array(d["none"]))); c["verdict"] = label(c); o[f"{k}/none"] = c
            for f in ["F", "P", "Q"]:
                for c in ["wrongbind", "actperm", "random"]:
                    cc = tci(np.log(np.array(d[f"{f}_{c}"]) / np.array(d[f"{f}_correct"]))); cc["verdict"] = label(cc)
                    o[f"{f}_{c}/{f}_correct"] = cc
            out[w][n] = o
    return out


if __name__ == "__main__":
    t0 = time.time()
    rec = {"script": "v2_reuse_forms.py", "features": NF, "noise_sd": SIG,
           "V2_reuse_forms": run(list(range(970201, 970221)), [12, 24, 48, 96, 192])}
    rec["elapsed_s"] = time.time() - t0
    print("sha", save("V2_REUSE_FORMS_RESULTS.json", rec), round(rec["elapsed_s"], 1))
