"""V7b (rev1). Diagnosis and mitigation of a V7 failure: greedy forward admission picks a proxy first.

In V7 integrator / mixed worlds, forward admission first took leak(~0.96, revealed-y) (a smoothed copy of
past revealed targets). The exact action-gated integrators were then approximated by several near-unit
poles and FORM was 1.1-2.5x the oracle (mixed n=160: 2.0x the fixed bank).
Mitigation tested here: forward admission followed by swap / delete moves (each admitted filter may be
removed or replaced by any grammar filter when the code length, i.e. log evidence minus index costs,
improves), then joint coordinate-wise pole refinement. Same seeds and data as V7 life 1 (paired).

Exploratory, numpy, seeds 971201-971220 (identical to V7 life 1).
"""
import numpy as np
from common import lower_priority, tci, label, save
import v7_temporal_formation as V

lower_priority()


def score(cands, tr, cost):
    return V.logev(cands, tr) - cost * len(cands)


def form_swap(tr, max_feat=6, passes=3):
    G = V.grammar()
    cost = np.log(len(G))
    cur = V.form(tr, max_feat=max_feat)
    best = score(cur, tr, cost)
    for _ in range(passes):
        improved = False
        for i in range(len(cur)):
            if i >= len(cur):
                break
            rest = cur[:i] + cur[i + 1:]
            options = [(score(rest, tr, cost), rest)]
            for c in G:
                if c in rest:
                    continue
                trial = rest[:i] + [c] + rest[i:]
                options.append((score(trial, tr, cost), trial))
            s, cand = max(options, key=lambda t: t[0])
            if s > best + 1e-6:
                cur, best, improved = cand, s, True
                if len(cur) and cur[min(i, len(cur) - 1)][0] == "leak":
                    cur = V.refine(cur, min(i, len(cur) - 1), tr)
                    best = score(cur, tr, cost)
        if not improved:
            break
    for i in range(len(cur)):
        cur = V.refine(cur, i, tr)
    return cur


if __name__ == "__main__":
    res = {}
    for fam in ("integrator", "mixed"):
        res[fam] = {}
        for n in (10, 40, 160):
            recs = []
            for i in range(20):
                tr, te, _ = V.data(971201 + i, fam, n)
                F = V.form(tr)
                S = form_swap(tr)
                r = {"FORM": V.fit_predict(F, tr, te)[0], "SWAP": V.fit_predict(S, tr, te)[0],
                     "BANK": V.fit_predict(V.BANK, tr, te)[0], "ORACLE": V.fit_predict(V.oracle(fam), tr, te)[0],
                     "SWAP_struct_ok": V.struct_match(S, fam), "SWAP_n_feat": len(S),
                     "SWAP_filters": [[v if isinstance(v, str) else float(v) for v in c] for c in S]}
                recs.append(r)
            med = {a: float(np.median([r[a] for r in recs])) for a in ("FORM", "SWAP", "BANK", "ORACLE")}
            comps = {}
            for a, b in (("SWAP", "FORM"), ("SWAP", "BANK"), ("SWAP", "ORACLE")):
                c = tci([np.log(r[a] / r[b]) for r in recs]); c["label"] = label(c); comps[f"{a}/{b}"] = c
            med["SWAP_struct_ok"] = int(sum(r["SWAP_struct_ok"] for r in recs))
            res[fam][str(n)] = {"median_nmse": med, "comparisons": comps, "rows": recs}
            print(fam, n, {k: round(v, 4) for k, v in med.items()},
                  {k: (round(v["ratio"], 3), round(v["lo"], 3), round(v["hi"], 3), v["wins"], v["label"]) for k, v in comps.items()}, flush=True)
            print("   example", recs[0]["SWAP_filters"], flush=True)
    print("sha", save("V7B_SWAP_SEARCH_RESULTS.json", res))
