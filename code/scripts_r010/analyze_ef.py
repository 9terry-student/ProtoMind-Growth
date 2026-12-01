"""E and F analysis -> analysis_r010/E.json, F.json + printed summaries."""
import os, sys, json, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from stats10 import comp, fmt
REPO = os.path.dirname(os.path.dirname(HERE)); RUNS = os.path.join(REPO, "runs_r010")


def load(exp):
    out = []
    for f in glob.glob(os.path.join(RUNS, exp, "*.json")):
        if any(s in f for s in ("FAILED", "SOFTCAP", "KILLED", "prev")): continue
        out.append(json.load(open(f)))
    return out


# ---------------------------------------------------------------- E
E = collections.defaultdict(dict)
for r in load("e"):
    E[r["arm"]][r["chain"]] = r
H = ("delay", "window", "osc", "hid", "hidprod")
eo = dict(arms={}, contrasts={})
for arm, d in E.items():
    rows = []
    for l in range(4):
        L = [c["lives"][l] for c in d.values() if len(c["lives"]) > l]
        rows.append(dict(life=l, n=len(L), nmse_y_med=float(np.median([x["nmse_y_geo"] for x in L])),
                         formed={h: int(sum(x["formation"][h]["formed"] for x in L)) for h in H},
                         cpu_med=float(np.median([x["cpu_s"] for x in L])), cum_cpu_med=float(np.median([x["cum_cpu_s"] for x in L])),
                         ops_offered=float(np.mean([x["n_ops_offered"] for x in L])),
                         carried_used=float(np.mean([any(k in x["used_ops"] for k in x["used_ops"]) and x["n_ops_offered"] > 0 and
                                                     len(set(x["used_ops"]) - set(x["created"])) > 0 for x in L]))))
    eo["arms"][arm] = rows
for a, b in (("carry", "fresh"), ("carry", "human"), ("carry", "rand"), ("carry", "carry_exact"), ("human", "fresh"), ("rand", "fresh")):
    for l in (1, 2, 3):
        ks = sorted(set(E.get(a, {})) & set(E.get(b, {})))
        if len(ks) >= 3:
            eo["contrasts"][f"{a}/{b} life{l}"] = comp([E[a][k]["lives"][l]["nmse_y_geo"] for k in ks], [E[b][k]["lives"][l]["nmse_y_geo"] for k in ks])
    ks = sorted(set(E.get(a, {})) & set(E.get(b, {})))
    if len(ks) >= 3:   # lives 1-3 pooled per chain (geometric mean over lives), and total chain CPU (parents included)
        g = lambda r: float(np.exp(np.mean([np.log(r["lives"][l]["nmse_y_geo"]) for l in (1, 2, 3)])))
        eo["contrasts"][f"{a}/{b} lives1-3"] = comp([g(E[a][k]) for k in ks], [g(E[b][k]) for k in ks])
        eo["contrasts"][f"{a}/{b} chain CPU"] = comp([E[a][k]["lives"][-1]["cum_cpu_s"] for k in ks], [E[b][k]["lives"][-1]["cum_cpu_s"] for k in ks])
json.dump(eo, open(os.path.join(REPO, "analysis_r010", "E.json"), "w"), indent=1)
print("E")
for arm, rows in eo["arms"].items():
    for r in rows: print(f"  {arm:11s} life{r['life']} n={r['n']} y={r['nmse_y_med']:.4f} formed={r['formed']} cpu={r['cpu_med']:.0f} cum={r['cum_cpu_med']:.0f} offered={r['ops_offered']:.0f} carried_used={r['carried_used']:.2f}")
for c, v in eo["contrasts"].items(): print(f"    {c:28s} {fmt(v)}")

# ---------------------------------------------------------------- F
F = collections.defaultdict(dict)
for r in load("f"):
    F[r["arm"]][r["i"]] = r
fo = dict(arms={}, contrasts={})
for arm, d in F.items():
    fo["arms"][arm] = dict(n=len(d), uniform_y1=float(np.median([r["test"]["uniform"]["nmse_y1"] for r in d.values()])),
                           blocked_y1=float(np.median([r["test"]["blocked"]["nmse_y1"] for r in d.values()])),
                           uniform_y=float(np.median([r["test"]["uniform"]["nmse_y_geo"] for r in d.values()])),
                           blocked_y=float(np.median([r["test"]["blocked"]["nmse_y_geo"] for r in d.values()])),
                           own_y1=float(np.median([r["own_nmse_y1"] for r in d.values()])),
                           charge_cover=float(np.median([r["own_charge_frac"] for r in d.values()])),
                           charge_x_formed_blocked=int(sum(r["test"]["blocked"]["formation"]["charge_x"]["formed"] for r in d.values())),
                           charge_x_corr_blocked=float(np.median([r["test"]["blocked"]["formation"]["charge_x"]["corr"] for r in d.values()])),
                           cpu_med=float(np.median([r["core_cpu_s"] for r in d.values()])))
for a, b in (("insuff", "uniform"), ("insuff", "persist"), ("insuff", "diversity"), ("insuff", "xyoked"), ("persist", "uniform"),
             ("diversity", "uniform"), ("xyoked", "uniform")):
    ks = sorted(set(F.get(a, {})) & set(F.get(b, {})))
    if len(ks) < 3: continue
    for test in ("uniform", "blocked"):
        fo["contrasts"][f"{a}/{b} {test} y1"] = comp([F[a][k]["test"][test]["nmse_y1"] for k in ks], [F[b][k]["test"][test]["nmse_y1"] for k in ks])
        fo["contrasts"][f"{a}/{b} {test} y"] = comp([F[a][k]["test"][test]["nmse_y_geo"] for k in ks], [F[b][k]["test"][test]["nmse_y_geo"] for k in ks])
json.dump(fo, open(os.path.join(REPO, "analysis_r010", "F.json"), "w"), indent=1)
print("F")
for arm, r in fo["arms"].items(): print(f"  {arm:9s} " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
for c, v in fo["contrasts"].items(): print(f"    {c:30s} {fmt(v)}")
