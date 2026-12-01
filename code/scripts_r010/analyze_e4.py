"""E4 (exploratory, 4 episodes per life) analysis -> analysis_r010/E4.json."""
import os, sys, json, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from stats10 import comp, fmt
REPO = os.path.dirname(os.path.dirname(HERE))
E = collections.defaultdict(dict)
for f in glob.glob(os.path.join(REPO, "runs_r010", "e4", "*.json")):
    if any(s in f for s in ("FAILED", "SOFTCAP", "KILLED")): continue
    r = json.load(open(f)); E[r["arm"]][r["chain"]] = r
H = ("delay", "window", "osc", "hid", "hidprod")
out = dict(label="EXPLORATORY_POST_HOC (D10-10)", arms={}, contrasts={})
for arm, d in E.items():
    out["arms"][arm] = [dict(life=l, n=len(d), nmse_y_med=float(np.median([c["lives"][l]["nmse_y_geo"] for c in d.values()])),
                             formed={h: int(sum(c["lives"][l]["formation"][h]["formed"] for c in d.values())) for h in H},
                             cum_cpu_med=float(np.median([c["lives"][l]["cum_cpu_s"] for c in d.values()]))) for l in range(4)]
g = lambda r: float(np.exp(np.mean([np.log(r["lives"][l]["nmse_y_geo"]) for l in (1, 2, 3)])))
for a, b in (("carry", "fresh"), ("carry", "human"), ("human", "fresh")):
    ks = sorted(set(E.get(a, {})) & set(E.get(b, {})))
    if len(ks) >= 3:
        out["contrasts"][f"{a}/{b} lives1-3"] = comp([g(E[a][k]) for k in ks], [g(E[b][k]) for k in ks])
        for l in (1, 2, 3):
            out["contrasts"][f"{a}/{b} life{l}"] = comp([E[a][k]["lives"][l]["nmse_y_geo"] for k in ks], [E[b][k]["lives"][l]["nmse_y_geo"] for k in ks])
        out["contrasts"][f"{a}/{b} chain CPU"] = comp([E[a][k]["lives"][-1]["cum_cpu_s"] for k in ks], [E[b][k]["lives"][-1]["cum_cpu_s"] for k in ks])
json.dump(out, open(os.path.join(REPO, "analysis_r010", "E4.json"), "w"), indent=1)
for arm, rows in out["arms"].items():
    for r in rows: print(f"  {arm:6s} life{r['life']} n={r['n']} y={r['nmse_y_med']:.4f} formed={r['formed']} cum={r['cum_cpu_med']:.0f}")
for k, v in out["contrasts"].items(): print(f"    {k:24s} {fmt(v)}")
