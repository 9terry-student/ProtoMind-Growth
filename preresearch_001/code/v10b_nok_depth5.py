"""V10b (rev1, reviewer-requested fair contrast). V10's NOK grammar could not express gen4 at all, so
'KB 10/10 vs NOK 0/10' measured a grammar depth cap. NOK-D5 adds the channel-only depth-5 template
prod(leak(p, prod(leak(q, prod(s,t)), u)), v) (9,216 extra candidates) and pays the larger index cost
log|C|. Same seeds and data as V10 (paired). Target y3 only (y0-y2 are formed identically by all arms).
Exploratory, numpy, seeds 971501-971520."""
import itertools, sys
import numpy as np
from common import lower_priority, tci, label, save
import v10_comp8_formation as V

lower_priority()


def candidates_d5(items):
    ch = [("ch", i) for i in range(8)]
    out = V.candidates(items)
    for p in V.GRID:
        for q in V.GRID:
            out += [("prod", ("leak", p, ("prod", ("leak", q, ("prod", s, t)), u)), v)
                    for s, t in itertools.combinations_with_replacement(ch, 2) for u in ch for v in ch]
    return out


def form_d5(ev, j, max_feat=3):
    C = candidates_d5([])
    cost = np.log(len(C))
    feats, base = [], V.logev(ev, [], j)
    while len(feats) < max_feat:
        best = None
        for c in C:
            if any(V.key(c) == V.key(f) for f in feats): continue
            g = V.logev(ev, feats + [c], j) - base - cost
            if best is None or g > best[0]: best = (g, c)
        if best is None or best[0] <= 0: break
        feats = V.refine(ev, feats + [best[1]], len(feats), j)
        base = V.logev(ev, feats, j)
    return feats, len(C)


if __name__ == "__main__":
    hidden = sys.argv[1] == "comp8h"
    base = 971511 if hidden else 971501
    rows = []
    for i in range(10):
        rng = np.random.default_rng(base + i)
        W = V.World(rng, hidden)
        evtr, evte = V.Evaluator(W.episodes(rng, V.NE)), V.Evaluator(W.episodes(rng, V.NTEST))
        F, nC = form_d5(evtr, 3)
        r = {"NOK_D5": V.nmse(evtr, evte, F, 3), "formed": bool(V.contains(F, W.oracle()[3][0])),
             "n_candidates": nC, "feats": repr(F)[:600],
             "ORACLE": V.nmse(evtr, evte, W.oracle()[3], 3)}
        rows.append(r)
        print(sys.argv[1], i, round(r["NOK_D5"], 4), round(r["ORACLE"], 4), r["formed"], nC, flush=True)
    print(sys.argv[1], "formed", sum(r["formed"] for r in rows), "median", float(np.median([r["NOK_D5"] for r in rows])))
    print("sha", save(f"V10B_NOK_D5_{sys.argv[1]}.json", {"rows": rows}))
