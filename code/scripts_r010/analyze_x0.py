"""X0 analysis -> analysis_r010/X0.json + printed table."""
import os, sys, json, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from stats10 import comp, fmt
RUNS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "runs_r010", "x0")
R = collections.defaultdict(dict)
for f in glob.glob(os.path.join(RUNS, "*.json")):
    if any(s in f for s in ("FAILED", "SOFTCAP", "KILLED")): continue
    r = json.load(open(f)); R[(r["world"], r["arm"])][r["root"]] = r
out = {}
for world in ("comp8", "comp8h"):
    rows = {}
    for arm in ("pt", "jd3", "jd24", "jl3", "jl24"):
        d = R.get((world, arm), {})
        if not d: continue
        rows[arm] = dict(n=len(d), formed={k: int(sum(r["formed"][k] for r in d.values())) for k in ("gen1", "gen2", "gen3", "gen4", "side")},
                         nmse_y_med=float(np.median([r["nmse_y_geo"] for r in d.values()])), n_feats=float(np.mean([r["n_feats"] for r in d.values()])),
                         cpu_med=float(np.median([r["core_cpu_s"] for r in d.values()])))
    con = {}
    for a, b, name in (("jd24", "jd3", "capacity (jd24/jd3)"), ("jl24", "jd24", "definition (jl24/jd24)"), ("pt", "jl24", "pooled scoring (pt/jl24)"),
                       ("jl3", "jd3", "definition at k3 (jl3/jd3)"), ("pt", "jd3", "total (pt/jd3)")):
        da, db = R.get((world, a), {}), R.get((world, b), {})
        ks = sorted(set(da) & set(db))
        if len(ks) >= 2:
            c = comp([da[k]["nmse_y_geo"] for k in ks], [db[k]["nmse_y_geo"] for k in ks]); con[name] = c
    out[world] = dict(arms=rows, contrasts=con)
    print(world)
    for a, r in rows.items(): print(f"  {a:5s} n={r['n']} formed={r['formed']} nmse_y_med={r['nmse_y_med']:.4f} feats={r['n_feats']:.1f} cpu={r['cpu_med']:.0f}")
    for k, c in con.items(): print("   ", k, fmt(c))
json.dump(out, open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "analysis_r010", "X0.json"), "w"), indent=1)
