"""Loop-internal statistics from LOOM_full event logs (SHADOW / PROMOTE / REJECT), per env."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import jdump
outp, dirs = sys.argv[1], sys.argv[2:]
rows = [json.load(open(f)) for d in dirs for f in sorted(glob.glob(os.path.join(d, "raw_*.json")))]
res = {}
for env in sorted(set(r["env"] for r in rows)):
    R = [r for r in rows if r["env"] == env]
    sh = pr = rj = 0; fam = {}; sel, pro = [], []; first = []
    for r in R:
        tr = r["loom_trace"]["LOOM_full"]
        f_ep = None
        for e in tr:
            if e["ev"] == "SHADOW":
                sh += 1
            elif e["ev"] in ("PROMOTE", "REJECT"):
                sel.append(e["gain_selection"]); pro.append(e["gain_prospective"])
                if e["ev"] == "PROMOTE":
                    pr += 1; fam[e["fam"]] = fam.get(e["fam"], 0) + 1
                    f_ep = e["ep"] if f_ep is None else f_ep
                else:
                    rj += 1
        first.append(f_ep if f_ep is not None else np.nan)
    sel, pro = np.array(sel), np.array(pro)
    res[env] = dict(roots=len(R), shadows=sh, promoted=pr, rejected=rj, reject_rate=rj / max(1, pr + rj), promoted_by_family=fam,
                    median_first_promotion_ep=float(np.nanmedian(first)) if np.isfinite(first).any() else None,
                    mean_selection_gain=float(sel.mean()) if len(sel) else None, mean_prospective_gain=float(pro.mean()) if len(pro) else None,
                    corr_sel_pro=float(np.corrcoef(sel, pro)[0, 1]) if len(sel) > 2 else None)
jdump(res, outp)
for k, v in res.items():
    print(k, v)
