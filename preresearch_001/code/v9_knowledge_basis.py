"""V9 (rev1). Can knowledge do more than select a prior? Knowledge as basis (code) across lives.

A chain of lives with different targets. Life d sees n samples (x, y_d), x ~ N(0, I_6):
  f1 = x0 x1 + 0.5 x2                 (degree 2 in x)
  f2 = f1 * x3 + 0.5 x4               (degree 3 in x, degree 2 in [x, f1])
  f3 = f2 * f1 + 0.5 x5               (degree 5 in x, degree 2 in [x, f1, f2])
y_d = f_d + noise (0.1 sd(f_d)). Targets differ, so data cannot be pooled across lives and a
prior mean from the previous life is wrong for the new target (P2' route closed).
After each life the learner stores its learned predictor as a knowledge item. Later lives may use
stored items as inputs: the candidate vocabulary is degree<=2 monomials over [x, K].
The store also holds 3 distractor items (unrelated quadratic forms).

Arms
  DIR2 / DIR3 / DIR5   evidence ridge on all monomials of x up to degree 2 / 3 / 5 (fixed banks)
  DIRSEL              forward selection (evidence gain > MDL index cost) on degree<=3 monomials of x
  QPRIOR              DIR3 with the previous life's DIR3 coefficients as prior mean (evidence-weighted)
  KB                  forward selection on degree<=2 monomials over [x, K] (K learned in earlier lives by KB)
  KB_RIDGE            evidence ridge on all those monomials (knowledge bank without selection)
  KB_WRONG            K replaced by items learned in a different chain (content control)
  KB_SHUF             K values permuted across samples (content destroyed, marginals kept)
  ORACLE              KB with the exact f_1..f_{d-1}
Signature novelty of each stored item: residual of its probe signature after projection onto
span{1, x, earlier K} (linear span) and onto degree<=2 closure of [x, earlier K].
A MODIFY item (f1_hat + 0.3 x2) is scored the same way.

Exploratory, numpy, seeds 971401-971420.
"""
import itertools
import numpy as np
from common import lower_priority, evidence_ridge, tci, label, save

lower_priority()
DX = 6


def monos(Z, deg):
    cols = []
    for d in range(1, deg + 1):
        for idx in itertools.combinations_with_replacement(range(Z.shape[1]), d):
            cols.append(np.prod(Z[:, idx], axis=1))
    return np.stack(cols, 1)


def wc(F):
    return np.hstack([F, np.ones((len(F), 1))])


def chain_fns(variant=0):
    if variant == 0:
        f1 = lambda x: x[:, 0] * x[:, 1] + 0.5 * x[:, 2]
        f2 = lambda x: f1(x) * x[:, 3] + 0.5 * x[:, 4]
        f3 = lambda x: f2(x) * f1(x) + 0.5 * x[:, 5]
    else:   # a different world's chain (for KB_WRONG)
        f1 = lambda x: x[:, 0] * x[:, 2] + 0.5 * x[:, 1]
        f2 = lambda x: f1(x) * x[:, 4] + 0.5 * x[:, 3]
        f3 = lambda x: f2(x) * f1(x) + 0.5 * x[:, 5]
    return [f1, f2, f3]


class Ridge:
    """predictor = evidence ridge on a fixed feature map."""
    def __init__(self, fmap, X, y, m=None):
        self.fmap = fmap
        self.r, self.tau, self.le = evidence_ridge(wc(fmap(X)), y, m)

    def __call__(self, X):
        return wc(self.fmap(X)) @ self.r


class Select:
    """forward selection over a candidate feature map; admit while log-evidence gain > log(#cands)."""
    def __init__(self, fmap, X, y, max_feat=8):
        self.fmap = fmap
        F = fmap(X)
        cost = np.log(F.shape[1])
        cur, base = [], evidence_ridge(np.ones((len(y), 1)), y)[2]
        while len(cur) < max_feat:
            best = None
            for j in range(F.shape[1]):
                if j in cur:
                    continue
                le = evidence_ridge(wc(F[:, cur + [j]]), y)[2]
                if best is None or le - base - cost > best[0]:
                    best = (le - base - cost, j, le)
            if best is None or best[0] <= 0:
                break
            cur.append(best[1]); base = best[2]
        self.cur = cur
        self.r = evidence_ridge(wc(F[:, cur]), y)[0]

    def __call__(self, X):
        return wc(self.fmap(X)[:, self.cur]) @ self.r


def kfeat(K, shuffle_rng=None):
    def fmap(X):
        Z = [X] + [k(X)[:, None] for k in K]
        Z = np.hstack(Z)
        if shuffle_rng is not None and len(K):
            p = np.random.default_rng(12345 + len(X)).permutation(len(X))
            Z[:, DX:] = Z[p, DX:]
        return monos(Z, 2)
    return fmap


def nmse(f, X, y):
    return float(((f(X) - y) ** 2).mean() / y.var())


def novelty(sig, basis):
    B = wc(basis)
    coef, *_ = np.linalg.lstsq(B, sig, rcond=None)
    return float(np.linalg.norm(sig - B @ coef) / np.linalg.norm(sig - sig.mean()))


def run(seed, n):
    rng = np.random.default_rng(seed)
    F = chain_fns(0)
    Fw = chain_fns(1)
    Xbig = rng.normal(size=(20000, DX))
    sds = [f(Xbig).std() for f in F]
    distract = []
    for _ in range(3):
        M = rng.normal(size=(DX, DX)); M = (M + M.T) / 4
        distract.append(lambda X, M=M: np.einsum("ni,ij,nj->n", X, M, X))
    Xte = rng.normal(size=(3000, DX))
    P = rng.normal(size=(500, DX))
    store = {"KB": [], "KB_RIDGE": [], "KB_WRONG": [], "ORACLE": []}
    prev_dir3 = None
    out = {}
    wrong_store = []
    for d in range(3):
        X = rng.normal(size=(n, DX))
        y = F[d](X) + 0.1 * sds[d] * rng.normal(size=n)
        yte = F[d](Xte) + 0.1 * sds[d] * rng.normal(size=len(Xte))
        res = {}
        res["DIR2"] = nmse(Ridge(lambda Z: monos(Z, 2), X, y), Xte, yte)
        dir3 = Ridge(lambda Z: monos(Z, 3), X, y)
        res["DIR3"] = nmse(dir3, Xte, yte)
        if d == 2 or n >= 100:
            res["DIR5"] = nmse(Ridge(lambda Z: monos(Z, 5), X, y), Xte, yte)
        res["DIRSEL"] = nmse(Select(lambda Z: monos(Z, 3), X, y), Xte, yte)
        if prev_dir3 is not None:
            res["QPRIOR"] = nmse(Ridge(lambda Z: monos(Z, 3), X, y, m=prev_dir3.r), Xte, yte)
        prev_dir3 = dir3
        # knowledge arms (store = chain items learned so far + distractors)
        kb = Select(kfeat(store["KB"] + distract), X, y)
        res["KB"] = nmse(kb, Xte, yte)
        kbr = Ridge(kfeat(store["KB_RIDGE"] + distract), X, y)
        res["KB_RIDGE"] = nmse(kbr, Xte, yte)
        kbw = Select(kfeat(wrong_store + distract), X, y)
        res["KB_WRONG"] = nmse(kbw, Xte, yte)
        kbs = Select(kfeat(store["KB"] + distract, shuffle_rng=True), X, y)
        res["KB_SHUF"] = nmse(kbs, Xte, yte)
        orc = Select(kfeat(F[:d] + distract), X, y)
        res["ORACLE"] = nmse(orc, Xte, yte)
        res["KB_n_feat"] = len(kb.cur)
        # signature novelty of the new KB item vs earlier store
        basis_lin = np.hstack([P] + [k(P)[:, None] for k in store["KB"]])
        sig = kb(P)
        res["novelty_linear_span"] = novelty(sig, basis_lin)
        res["novelty_deg2_closure"] = novelty(sig, monos(basis_lin, 2))
        store["KB"].append(kb); store["KB_RIDGE"].append(kbr)
        # wrong chain: same learner, other world's targets
        Xw = rng.normal(size=(n, DX))
        yw = Fw[d](Xw) + 0.1 * sds[d] * rng.normal(size=n)
        wrong_store.append(Select(kfeat(list(wrong_store)), Xw, yw))
        out[f"life{d + 1}"] = res
    f1h = store["KB"][0]
    mod = lambda X: f1h(X) + 0.3 * X[:, 2]
    basis = np.hstack([P, f1h(P)[:, None]])
    out["modify_item_novelty_linear_span"] = novelty(mod(P), basis)
    return out


if __name__ == "__main__":
    res = {}
    for n in (30, 100, 300):
        recs = [run(971401 + i, n) for i in range(20)]
        res[str(n)] = {"rows": recs}
        for life in ("life2", "life3"):
            arms = [a for a in recs[0][life] if not a.startswith(("KB_n", "novelty"))]
            med = {a: float(np.median([r[life][a] for r in recs])) for a in arms}
            comps = {}
            for a, b in (("KB", "DIR3"), ("KB", "DIRSEL"), ("KB", "QPRIOR"), ("KB", "KB_RIDGE"), ("KB_WRONG", "KB"),
                         ("KB_SHUF", "KB"), ("KB", "ORACLE"), ("KB_WRONG", "DIRSEL"), ("QPRIOR", "DIR3"), ("KB", "DIR5")):
                if a in recs[0][life] and b in recs[0][life]:
                    c = tci([np.log(r[life][a] / r[life][b]) for r in recs]); c["label"] = label(c); comps[f"{a}/{b}"] = c
            nov = {k: [float(np.min([r[life][k] for r in recs])), float(np.median([r[life][k] for r in recs])),
                       float(np.max([r[life][k] for r in recs]))] for k in ("novelty_linear_span", "novelty_deg2_closure")}
            res[str(n)][life] = {"median_nmse": med, "comparisons": comps, "novelty_min_med_max": nov}
            print(n, life, {k: round(v, 4) for k, v in med.items()}, flush=True)
            print("   ", {k: (round(v["ratio"], 3), round(v["lo"], 3), round(v["hi"], 3), v["wins"], v["label"]) for k, v in comps.items()}, flush=True)
            print("   novelty", nov, flush=True)
        res[str(n)]["modify_novelty_median"] = float(np.median([r["modify_item_novelty_linear_span"] for r in recs]))
        print(n, "life1", {k: round(float(np.median([r['life1'][k] for r in recs])), 4) for k in ("DIR2", "DIR3", "DIRSEL", "KB")},
              "modify novelty", res[str(n)]["modify_novelty_median"], flush=True)
    print("sha", save("V9_KNOWLEDGE_BASIS_RESULTS.json", res))
