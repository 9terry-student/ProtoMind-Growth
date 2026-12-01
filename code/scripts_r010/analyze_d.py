"""D analysis -> analysis_r010/D.json."""
import os, sys, json, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from stats10 import comp, fmt
REPO = os.path.dirname(os.path.dirname(HERE)); RUNS = os.path.join(REPO, "runs_r010")
R = collections.defaultdict(dict)
for f in glob.glob(os.path.join(RUNS, "d", "d_*.json")):
    if "KILLED" in f or "FAILED" in f or "SOFTCAP" in f: continue
    r = json.load(open(f)); R[r["family"]][r["root"]] = r
out = {}
for fam, d in R.items():
    ks = sorted(d); row = dict(n=len(ks), risk_med={a: float(np.median([d[k]["arms"][a]["risk"] for k in ks])) for a in ("compact", "tt", "cps0", "rkl")})
    row["rkl_admits"] = int(sum(sum(e["outcome"] in ("distilled", "latent") for e in d[k]["arms"]["rkl"]["events"]) for k in ks))
    row["created_ops"] = int(sum(len(d[k]["arms"]["rkl"]["created_ops"]) for k in ks))
    row["contrasts"] = {f"{a}/{b}": comp([d[k]["arms"][a]["risk"] for k in ks], [d[k]["arms"][b]["risk"] for k in ks])
                        for a, b in (("rkl", "cps0"), ("rkl", "tt"), ("rkl", "compact"), ("tt", "cps0"))}
    out[fam] = row
json.dump(out, open(os.path.join(REPO, "analysis_r010", "D.json"), "w"), indent=1)
for fam in ("markov", "short", "delay", "integrator", "variable", "impossible"):
    r = out[fam]; print(fam, r["n"], {a: round(v, 4) for a, v in r["risk_med"].items()}, "admits", r["rkl_admits"], "ops", r["created_ops"])
    for c, v in r["contrasts"].items(): print("    ", c, fmt(v))
