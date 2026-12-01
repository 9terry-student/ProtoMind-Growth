"""G-PR3-2 and Study D analysis -> analysis_f015o/G2_ANALYSIS.json, D_ANALYSIS.json, G2D_SUMMARY.txt."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
from stats15 import tci, wilson, label_lower_better  # noqa: E402
OUT = os.path.join(REPO, "analysis_f015o"); lines = []
load = lambda pat: [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(REPO, "runs_f015o", pat)))]
F = lambda c: "NA" if c is None or c.get("mean") is None else (f"{c['mean']:.3f} [{c['lo']:.3f},{c['hi']:.3f}]" if c.get("lo") is not None else f"{c['mean']:.3f}")
W = lambda w: f"{w['k']}/{w['n']}" if w["n"] else "0/0"

# ============================================================== G2
R = load("g2/g2_*.json"); G = dict(n=len(R))
if R:
    G["H1"] = dict(spawn=wilson(sum(r["era1"]["cell"]["spawn"] for r in R), len(R)), false_spawn=wilson(sum(r["era1"]["control"]["spawn"] for r in R), len(R)),
                   rf_gain_cell=tci([r["era1"]["cell"]["rf_gain"] for r in R]), rf_gain_control=tci([r["era1"]["control"]["rf_gain"] for r in R]))
    G["H2"] = {nm: wilson(sum(r["era2"]["promoted"][nm] for r in R), len(R)) for nm in ("cell", "contam", "prod")}
    c = lambda k: np.array([np.log(r["era2"]["composition"][k]) for r in R])
    G["H3"] = dict(comp_minus_cf=tci(c("composition") - c("cf_only")), comp_minus_neural=tci(c("composition") - c("neural_only")),
                   comp_minus_cf_head=tci(c("composition") - c("cf_plus_fresh_head")))
    e3 = lambda k: np.array([np.mean([np.log(r["era3"][f]["nmse"][k]) for f in ("f7", "f8")]) for r in R])
    arms = list(R[0]["era3"]["f7"]["nmse"]); G["era3_mean_log"] = {k: tci(e3(k)) for k in arms}
    G["H4"] = {f"{a}_minus_{b}": tci(e3(a) - e3(b)) for a in ("flm", "frozen_reuse") for b in ("fresh_head", "module", "cf_only")}
    G["H5"] = dict(flm_minus_contam=tci(e3("flm") - e3("flm_contam_ungated")), flm_minus_prod=tci(e3("flm") - e3("flm_prod")), contam_minus_cf=tci(e3("flm_contam_ungated") - e3("cf_only")))
    G["H6"] = dict(flm_minus_fkp=tci(e3("flm") - e3("fkp")))
    G["H7"] = dict(flm_minus_128=tci(e3("flm") - e3("flm_128probes")), p128_minus_cf=tci(e3("flm_128probes") - e3("cf_only")))
    gates = lambda nm: [r["era3"][f]["gates"][nm]["accept"] for r in R for f in ("f7", "f8")]
    G["H8"] = {nm: wilson(sum(gates(nm)), len(gates(nm))) for nm in ("cell", "contam", "prod")}
    G["H8"]["tension_fired"] = {nm: wilson(sum(r["era3"][f]["gates"][nm]["tension_fired"] for r in R for f in ("f7", "f8")), 2 * len(R)) for nm in ("cell", "contam", "prod")}
    G["H8"]["gated_minus_ungated_contam"] = tci(e3("flm_contam_gated") - e3("flm_contam_ungated")); G["H8"]["flm_gated_minus_flm"] = tci(e3("flm_gated") - e3("flm"))
    G["H9"] = dict(before=tci([r["era1"]["cell"]["coverage_before"] for r in R]), after=tci([r["era1"]["cell"]["coverage_after"] for r in R]),
                   kappa=tci([r["era1"]["cell"]["kappa"] for r in R]), r2_EV=tci([r["era1"]["cell"]["r2_with_EV"] for r in R]))
    s = lambda k: np.array([np.log(r["era2"]["specialisation"][k]) for r in R])
    G["H10"] = dict(child_minus_fresh=tci(s("child") - s("fresh_cell")), child_minus_frozen=tci(s("child") - s("frozen")), tension_f6=tci([r["era2"]["specialisation"]["tension_log_e"] for r in R]))
    json.dump(G, open(os.path.join(OUT, "G2_ANALYSIS.json"), "w", encoding="utf-8"), indent=1, default=float)
    lines.append(f"== G-PR3-2 (roots {G['n']})")
    for k, v in G.items():
        if k != "n":
            lines.append(f"{k}: " + json.dumps(v, default=lambda o: round(o, 3) if isinstance(o, float) else str(o))[:900])

# ============================================================== D
RD = load("d/d*.json"); D = {}
d1 = [r for r in RD if r["kind"] == "d1"]
if d1:
    pr = lambda r, k: np.mean([r["reps"][k]["probe"][i] for i in (0, 2, 3)])
    D["d1"] = dict(n=len(d1), probe={k: tci([pr(r, k) for r in d1]) for k in ("knowledge", "free_pca4", "multi", "raw")},
                   multi_minus_raw=tci([pr(r, "multi") - pr(r, "raw") for r in d1]), knowledge_minus_multi=tci([pr(r, "knowledge") - pr(r, "multi") for r in d1]),
                   r2_s1={k: tci([r["reps"][k]["r2_s1_first"] for r in d1]) for k in ("knowledge", "free_pca4", "multi")},
                   y2={f"{k}/n{n}": tci([np.log(r["reps"][k][f"y2_n{n}"]) for r in d1]) for k in ("knowledge", "free_pca4", "multi", "raw") for n in (1, 4)},
                   fired={k: wilson(sum(r["falsification"][k]["fired"] for r in d1), len(d1)) for k in d1[0]["falsification"]},
                   choices={k: {c: sum(r["falsification"][k]["choice"] == c for r in d1) for c in ("M0", "Mfunc", "Mcell", "Mboth", "Mfree")} for k in d1[0]["falsification"]})
d2 = {r["cond"]: r["result"] for r in RD if r["kind"] == "d2"}
if d2:
    D["d2"] = {c: {k: dict(err_median=v["err_median"], coverage=v["coverage"]) for k, v in res.items()} for c, res in d2.items()}
    pair = lambda c, a, b: tci(np.array(d2[c][a]["log_err"]) - np.array(d2[c][b]["log_err"]))
    D["d2_pairs"] = {"full flm-known": pair("full", "flm", "known_transform"), "lowfreq flm-known": pair("lowfreq", "flm", "known_transform"),
                     "full flm-own": pair("full", "flm", "own_only"), "full paramwrong-flm": pair("full", "param_msg_wrong_chart", "flm"),
                     "statusB removed-naive": pair("statusB", "prior_removed", "naive_posterior"), "overlap gls-ci": pair("overlap", "fuse_gls", "fuse_ci"),
                     "corr assume_a-select": pair("corr", "assume_a", "select_by_evidence")}
d3 = [r for r in RD if r["kind"] == "d3"]
if d3:
    D["d3"] = d3[0]["result"]
json.dump(D, open(os.path.join(OUT, "D_ANALYSIS.json"), "w", encoding="utf-8"), indent=1, default=float)
lines.append("== D")
for k, v in D.items():
    lines.append(f"{k}: " + json.dumps(v, default=lambda o: round(o, 3) if isinstance(o, float) else str(o))[:2500])
open(os.path.join(OUT, "G2D_SUMMARY.txt"), "w", encoding="utf-8").write("\n".join(lines)); print("\n".join(lines))
