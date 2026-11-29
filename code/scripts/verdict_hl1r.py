"""H-L1R (P3 pre-registration): LOOM_R vs LOOM_full, paired log NMSE ratio at 80 episodes."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import boot_ci, jdump
outp, dirs = sys.argv[1], sys.argv[2:]
rows = [json.load(open(f)) for d in dirs for f in sorted(glob.glob(os.path.join(d, "raw_*.json")))]
rows = [r for r in rows if r.get("status") == "OK" and "LOOM_R" in r["results"]]
res = {}
for env in sorted(set(r["env"] for r in rows)):
    met = "k1" if env == "chaos" else "mean"
    R = [r for r in rows if r["env"] == env]
    for b in ("10", "80"):
        d = [np.log(r["results"]["LOOM_R"][b]["auto_uniform"][met] + 1e-12) - np.log(r["results"]["LOOM_full"][b]["auto_uniform"][met] + 1e-12) for r in R]
        ci = boot_ci(d, seed=11)
        ci["geo_ratio"] = float(np.exp(ci["mean"])); ci["wins_R"] = int(sum(x < 0 for x in d))
        if env in ("mode", "pend"):
            ci["claim"] = "improve"; ci["verdict"] = "지지" if (ci["mean"] <= np.log(0.8) and ci["hi"] < 0) else ("부분 지지" if ci["hi"] < 0 else "미입증")
        else:
            ci["claim"] = "non-inferior (<1.10)"; ci["verdict"] = "지지" if ci["hi"] < np.log(1.10) else "미입증"
        res[f"{env}@{b}"] = ci
        print(env, b, round(ci["geo_ratio"], 3), [round(float(np.exp(ci['lo'])), 3), round(float(np.exp(ci['hi'])), 3)], ci["wins_R"], "/", len(R), ci["claim"], ci["verdict"])
jdump(dict(source_runs=[os.path.basename(d) for d in dirs], rule="P3_PREREGISTRATION.json H-L1R (primary 80)", result=res), outp)
