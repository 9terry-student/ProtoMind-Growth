"""EVALUATOR_ONLY post-hoc diagnostic for E4: was the Core's estimated action correspondence the true one?
Regenerates each relabeled lifeline from its seed (same code path as exp_e4.lifeline) and compares the true
relative correspondence between consecutive lives with the estimate recorded at episode 4."""
import json, glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, ".."), HERE]
import exp_e4 as E
out = {}
for fam in ("permcomm", "permpoly"):
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "..", "..", "runs_r006", "E4", f"E4_{fam}_*.json"))):
        d = json.load(open(f, encoding="utf-8")); root = d["job"]["root"]
        ss = np.random.SeedSequence(root).spawn(6); worlds = E.lifeline(fam, np.random.default_rng(ss[0]))
        for li in range(1, 4):
            po, pn = np.array(worlds[li - 1].perm), np.array(worlds[li].perm)
            inv_old = np.argsort(po)
            true = [int(inv_old[pn[a]]) for a in range(len(pn))]          # new action a <-> old action true[a]
            ev = d["result"]["lives"][li]["events"].get("perm", [])
            est = [e for e in ev if e["n"] == 4]
            est = est[0]["perm"] if est else None
            rows.append(dict(root=root, life=li, true=true, est=est, correct=est == true))
    out[fam] = dict(n=len(rows), correct=sum(r["correct"] for r in rows), rows=rows)
    print(fam, f"{out[fam]['correct']}/{out[fam]['n']} correspondences correct")
json.dump(out, open(os.path.join(HERE, "..", "..", "analysis_r006", "E4_PERM_DIAGNOSTIC_EVALUATOR_ONLY.json"), "w", encoding="utf-8", newline="\n"), indent=1)
