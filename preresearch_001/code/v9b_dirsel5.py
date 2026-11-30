"""V9b (rev1, reviewer-requested fair contrast). V9's direct selector DIRSEL used degree<=3 monomials and
could not represent f3 (degree 5). DIRSEL5 selects from all 461 monomials of degree <= 5 (index cost log 461),
so it contains every target. Same seeds and data as V9 (identical rng call order). Exploratory, seeds 971401-971420."""
import numpy as np
from common import lower_priority, tci, label, save
import v9_knowledge_basis as V

lower_priority()


def run(seed, n):
    rng = np.random.default_rng(seed)
    F = V.chain_fns(0); Fw = V.chain_fns(1)
    Xbig = rng.normal(size=(20000, V.DX)); sds = [f(Xbig).std() for f in F]
    distract = []
    for _ in range(3):
        M = rng.normal(size=(V.DX, V.DX)); M = (M + M.T) / 4
        distract.append(lambda X, M=M: np.einsum("ni,ij,nj->n", X, M, X))
    Xte = rng.normal(size=(3000, V.DX)); P = rng.normal(size=(500, V.DX))
    storeKB, wrong_store, out = [], [], {}
    for d in range(3):
        X = rng.normal(size=(n, V.DX))
        y = F[d](X) + 0.1 * sds[d] * rng.normal(size=n)
        yte = F[d](Xte) + 0.1 * sds[d] * rng.normal(size=len(Xte))
        kb = V.Select(V.kfeat(storeKB + distract), X, y)
        res = {"KB": V.nmse(kb, Xte, yte), "KB_n_feat": len(kb.cur)}
        if d >= 1:
            s5 = V.Select(lambda Z: V.monos(Z, 5), X, y, max_feat=10)
            res["DIRSEL5"] = V.nmse(s5, Xte, yte); res["DIRSEL5_n_feat"] = len(s5.cur)
        storeKB.append(kb)
        Xw = rng.normal(size=(n, V.DX)); yw = Fw[d](Xw) + 0.1 * sds[d] * rng.normal(size=n)
        wrong_store.append(V.Select(V.kfeat(list(wrong_store)), Xw, yw))
        out[f"life{d + 1}"] = res
    return out


if __name__ == "__main__":
    res = {}
    for n in (30, 100, 300, 1000):
        recs = [run(971401 + i, n) for i in range(20)]
        res[str(n)] = {"rows": recs}
        for life in ("life2", "life3"):
            med = {a: float(np.median([r[life][a] for r in recs])) for a in ("KB", "DIRSEL5", "DIRSEL5_n_feat", "KB_n_feat")}
            c = tci([np.log(r[life]["KB"] / r[life]["DIRSEL5"]) for r in recs]); c["label"] = label(c)
            res[str(n)][life] = {"median": med, "KB/DIRSEL5": c}
            print(n, life, {k: round(v, 4) for k, v in med.items()}, (round(c["ratio"], 3), round(c["lo"], 3), round(c["hi"], 3), c["wins"], c["label"]), flush=True)
    print("sha", save("V9B_DIRSEL5_RESULTS.json", res))
