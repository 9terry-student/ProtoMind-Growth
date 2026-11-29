"""Analysis of library conditions incl. template_open (same effect definitions as verdict_misc.library)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import boot_ci, jdump
outp, dirs = sys.argv[1], sys.argv[2:]
rows = [json.load(open(f)) for d in dirs for f in sorted(glob.glob(os.path.join(d, "raw_seq__*.json")))]
def eff(a, b, ck, lives, key="nmse"):
    d = []
    for r in rows:
        for k in lives:
            A, B = r["conds"][a][k]["ck"][ck], r["conds"][b][k]["ck"][ck]
            d.append(np.log(A["nmse"]["mean"] + 1e-12) - np.log(B["nmse"]["mean"] + 1e-12) if key == "nmse" else np.log(A["n_full"] + 1) - np.log(B["n_full"] + 1))
    c = boot_ci(d, seed=3); c["geo_ratio"] = float(np.exp(c["mean"])); return c
fc = lambda c, k, r: r["conds"][c][k]["first_correct_ep"] if r["conds"][c][k]["first_correct_ep"] is not None else 21
conds = list(rows[0]["conds"].keys())
res = dict(n_seq=len(rows), conds=conds)
for a in conds:
    for b in conds:
        if a < b or a == b:
            continue
        for ck in ("5", "20"):
            res[f"nmse_{a}_vs_{b}@{ck}_lives2-6"] = eff(a, b, ck, range(1, 6))
            res[f"nmse_{a}_vs_{b}@{ck}_crossprobe"] = eff(a, b, ck, [6])
        res[f"nfull_{a}_vs_{b}@20"] = eff(a, b, "20", range(1, 6), "n_full")
        res[f"firstcorrect_{a}_minus_{b}"] = boot_ci([fc(a, k, r) - fc(b, k, r) for r in rows for k in range(1, 6)], seed=4)
        res[f"firstcorrect_{a}_minus_{b}_crossprobe"] = boot_ci([fc(a, 6, r) - fc(b, 6, r) for r in rows], seed=4)
res["per_life"] = {c: dict(nmse5=[float(np.median([r["conds"][c][k]["ck"]["5"]["nmse"]["mean"] for r in rows])) for k in range(7)],
                          correct5=[float(np.mean([r["conds"][c][k]["ck"]["5"]["correct"] for r in rows])) for k in range(7)],
                          correct20=[float(np.mean([r["conds"][c][k]["ck"]["20"]["correct"] for r in rows])) for k in range(7)]) for c in conds}
jdump(res, outp)
for k, v in res.items():
    if isinstance(v, dict) and "mean" in v:
        print(f"{k:50s} mean {v['mean']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]" + (f" geo {v['geo_ratio']:.3f}" if "geo_ratio" in v else ""))
for c, v in res["per_life"].items():
    print(c, {k: [round(x, 3) for x in vv] for k, vv in v.items()})
