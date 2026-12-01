"""Exploratory A-X vs registered A on the same roots -> analysis_f015o/AX_ANALYSIS.json (paired by root)."""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
from stats15 import wilson, sign_test  # noqa: E402
X = {json.load(open(f))["root"]: json.load(open(f)) for f in glob.glob(os.path.join(REPO, "runs_f015o", "ax", "ax_*.json"))}
A = {json.load(open(f))["root"]: json.load(open(f)) for f in glob.glob(os.path.join(REPO, "runs_f015o", "a", "a_*.json"))}
roots = sorted(set(X) & set(A)); out = dict(n=len(roots), scen={})
for key in X[roots[0]]["scen"]:
    for m in ("neighbourhood", "exhaustive", "truthlist", "single"):
        if m not in X[roots[0]]["scen"][key]:
            continue
        x = [X[r]["scen"][key][m]["verdict"] == "exact" for r in roots]; a = [A[r]["scen"][key][m]["verdict"] == "exact" for r in roots]
        out["scen"][f"{key}/{m}"] = dict(registered=wilson(sum(a), len(a)), multistart=wilson(sum(x), len(x)), paired=sign_test(x, a))
fa_x = sum(X[r]["scen"][k]["neighbourhood"]["verdict"] != "exact" for r in roots for k in ("s1_0.0", "s5_0.1"))
fa_a = sum(A[r]["scen"][k]["neighbourhood"]["verdict"] != "exact" for r in roots for k in ("s1_0.0", "s5_0.1"))
out["false_alarm"] = dict(registered=wilson(fa_a, 2 * len(roots)), multistart=wilson(fa_x, 2 * len(roots)))
e = out["scen"]; ok_fa = fa_x < fa_a; ok_ex = e["s1_0.1/neighbourhood"]["multistart"]["k"] > e["s1_0.1/neighbourhood"]["registered"]["k"]
out["verdict"] = "SUPPORTED" if ok_fa and ok_ex else ("PARTIAL" if ok_fa or ok_ex else "NOT_SUPPORTED")
out["evidence"] = (f"20 paired roots: false alarm (s1 d0 + s5) {fa_a}/{2*len(roots)} -> {fa_x}/{2*len(roots)}; s1 d.10 exact "
                   f"{e['s1_0.1/neighbourhood']['registered']['k']} -> {e['s1_0.1/neighbourhood']['multistart']['k']}/{len(roots)}; s1 d.05 "
                   f"{e['s1_0.05/neighbourhood']['registered']['k']} -> {e['s1_0.05/neighbourhood']['multistart']['k']}; s2 {e['s2_0.1/neighbourhood']['registered']['k']} -> {e['s2_0.1/neighbourhood']['multistart']['k']}; "
                   f"truth-list s1 d.10 {e['s1_0.1/truthlist']['registered']['k']} -> {e['s1_0.1/truthlist']['multistart']['k']}")
json.dump(out, open(os.path.join(REPO, "analysis_f015o", "AX_ANALYSIS.json"), "w"), indent=1, default=float)
print(out["verdict"], out["evidence"])
for k, v in e.items():
    print(k, v["registered"]["k"], "->", v["multistart"]["k"], "/", v["multistart"]["n"], v["paired"])
