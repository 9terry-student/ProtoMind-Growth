"""Registered analysis of LUK-INQUIRY-G001."""
import itertools, json, sys
from collections import defaultdict
import numpy as np
from scipy.stats import beta
R = json.load(open(sys.argv[1]))
def sf(x):
    x = np.asarray(x, float); n = len(x); obs = abs(x.mean())
    if n <= 16:
        return sum(abs((x * np.array(s)).mean()) >= obs - 1e-15 for s in itertools.product((1, -1), repeat=n)) / 2 ** n
    rng = np.random.default_rng(0); s = rng.choice((1, -1), size=(100000, n)); return float((np.abs((s * x).mean(1)) >= obs - 1e-15).mean())
res = {"n_units": len(R)}
for p in ("Inquiry", "Random", "Fixed"):
    ep = [r[p]["global"]["episodes"] for r in R]
    acc = [bool(np.sign(r[p]["global"]["decision"]) == np.sign(r["truth"]["global"])) for r in R if abs(r["truth"]["global"]) >= 0.01 and r[p]["global"]["decision"] != 0]
    nul = [r[p]["null"]["decision"] != 0 for r in R]
    loc = []
    for r in R:
        t = r["truth"]
        if r[p]["follow"] and abs(t["neg"]) >= 0.01 and abs(t["pos"]) >= 0.01 and np.sign(t["neg"]) != np.sign(t["pos"]):
            f = r[p]["follow"]
            loc.append(bool(np.sign(f["neg"]["decision"]) == np.sign(t["neg"]) and np.sign(f["pos"]["decision"]) == np.sign(t["pos"])))
    k = int(sum(nul))
    res[p] = {"median_episodes": float(np.median(ep)), "decided": float(np.mean([r[p]["global"]["decision"] != 0 for r in R])),
              "accuracy": float(np.mean(acc)) if acc else None, "n_accuracy_units": len(acc),
              "null_false_decisive": k / len(nul), "null_upper95": float(beta.ppf(0.95, k + 1, len(nul) - k)) if k < len(nul) else 1.0,
              "localized_both_correct": float(np.mean(loc)) if loc else None, "n_localized_followups": len(loc)}
by = defaultdict(list)
for r in R:
    by[(r["family"], r["root"])].append(np.log(r["Inquiry"]["global"]["episodes"]) - np.log(r["Random"]["global"]["episodes"]))
d = [float(np.mean(v)) for v in by.values()]
res["inquiry_minus_random_log_episodes_root"] = {"mean": float(np.mean(d)), "ratio": float(np.exp(np.mean(d))), "p": sf(d), "n_roots": len(d)}
res["units_truth_abs_ge_0.01"] = int(sum(abs(r["truth"]["global"]) >= 0.01 for r in R))
res["units_K_better_global"] = int(sum(r["truth"]["global"] > 0 for r in R))
res["units_with_localized_counterexample"] = int(sum(abs(r["truth"]["neg"]) >= 0.01 and abs(r["truth"]["pos"]) >= 0.01 and np.sign(r["truth"]["neg"]) != np.sign(r["truth"]["pos"]) for r in R))
G1 = res["inquiry_minus_random_log_episodes_root"]["mean"] < 0 and res["inquiry_minus_random_log_episodes_root"]["p"] < 0.05 and (res["Inquiry"]["accuracy"] or 0) >= (res["Random"]["accuracy"] or 0) - 0.05
res["criteria"] = {"G-1": bool(G1), "G-2": bool(res["Inquiry"]["null_false_decisive"] <= 0.10)}
json.dump(res, open(sys.argv[2], "w"), indent=1)
print(json.dumps(res, indent=1))
