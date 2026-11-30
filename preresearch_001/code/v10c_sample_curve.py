"""V10c (rev1). After V10b showed that a channel-only grammar with the depth-5 template (NOK-D5) also forms gen4
at 64 episodes, test where the knowledge vocabulary actually helps: fewer episodes (4, 8, 16) and search cost.
KB = V10 KB pipeline (items from y0, y2, y1 reused for y3); NOK_D5 = V10b. Same world draws as V10 (seeds
971501-971510 comp8, 971511-971520 comp8h); training episodes are the first NE episodes of each root.
Exploratory, numpy."""
import sys
import numpy as np
from common import lower_priority, tci, label, save
import v10_comp8_formation as V
import v10b_nok_depth5 as B

lower_priority()

if __name__ == "__main__":
    tag = sys.argv[1]
    hidden = tag == "comp8h"
    base = 971511 if hidden else 971501
    out = {}
    for ne in (4, 8, 16):
        rows = []
        for i in range(10):
            rng = np.random.default_rng(base + i)
            W = V.World(rng, hidden)
            evtr = V.Evaluator(W.episodes(rng, ne))
            evte = V.Evaluator(W.episodes(rng, V.NTEST))
            kb, _ = V.run_arm("KB", W, evtr, evte, [])
            F, nC = B.form_d5(evtr, 3)
            g4 = W.oracle()[3][0]
            rows.append({"KB": kb[3]["nmse"], "KB_formed": kb[3]["formed"], "NOK_D5": V.nmse(evtr, evte, F, 3),
                         "NOK_D5_formed": bool(V.contains(F, g4)), "ORACLE": V.nmse(evtr, evte, W.oracle()[3], 3),
                         "KB_gen1_formed": kb[0]["formed"] if not hidden else kb[1]["formed"]})
        c = tci([np.log(r["KB"] / r["NOK_D5"]) for r in rows]); c["label"] = label(c)
        summ = {"KB_formed": sum(r["KB_formed"] for r in rows), "NOK_D5_formed": sum(r["NOK_D5_formed"] for r in rows),
                "median": {a: float(np.median([r[a] for r in rows])) for a in ("KB", "NOK_D5", "ORACLE")}, "KB/NOK_D5": c}
        out[str(ne)] = {"summary": summ, "rows": rows}
        print(tag, ne, summ["KB_formed"], summ["NOK_D5_formed"], {k: round(v, 4) for k, v in summ["median"].items()},
              (round(c["ratio"], 3), round(c["lo"], 3), round(c["hi"], 3), c["wins"], c["label"]), flush=True)
    print("sha", save(f"V10C_SAMPLE_CURVE_{tag}.json", out))
