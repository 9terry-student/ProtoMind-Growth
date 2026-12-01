"""Studies A, B, C analysis -> analysis_f015o/{A,B,C}_ANALYSIS.json and ABC_SUMMARY.txt (reads run summaries only)."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from stats15 import tci, wilson, sign_test, label_lower_better  # noqa: E402
OUT = os.path.join(REPO, "analysis_f015o"); os.makedirs(OUT, exist_ok=True); lines = []
load = lambda pat: [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(REPO, "runs_f015o", pat)))]
F = lambda c: "NA" if c is None or c.get("mean") is None else (f"{c['mean']:.3f} [{c['lo']:.3f},{c['hi']:.3f}]" if c.get("lo") is not None else f"{c['mean']:.3f}")
W = lambda w: f"{w['k']}/{w['n']}={w['p']:.2f} [{w['lo']:.2f},{w['hi']:.2f}]" if w["n"] else "0/0"

# ============================================================== A
RA = load("a/a_*.json"); A = dict(n=len(RA), scen={})
for key in RA[0]["scen"]:
    rec = {}
    for m in ("neighbourhood", "exhaustive", "single", "truthlist"):
        rs = [r["scen"][key][m] for r in RA if m in r["scen"][key]]
        if not rs:
            continue
        v = [x["verdict"] for x in rs]; rec[m] = dict(exact=wilson(v.count("exact"), len(v)), counts={k: v.count(k) for k in set(v)},
                                                     fits=tci([x["n_fits"] for x in rs]), abstain=sum(bool(x.get("abstain")) for x in rs),
                                                     residual_fired_after_exact=sum(bool(x.get("residual_fired")) for x in rs if x["verdict"] == "exact"))
        if m == "neighbourhood":
            inq = [x["after_inquiry"] for x in rs if "after_inquiry" in x]
            rec[m]["inquiry"] = dict(n=len(inq), exact_after=sum(x["verdict"] == "exact" for x in inq), exact_before=sum(x["verdict"] == "exact" for x in rs if "after_inquiry" in x))
    # preservation of the innocent function vs the truth-structure fit
    inn = {"s1": 5, "s6": 5, "s4": 4, "s2": 4, "s3": 4}.get(key.split("_")[0])
    if inn:
        ratio = [r["scen"][key]["neighbourhood"]["nmse"][str(inn)] / r["scen"][key]["nmse_truth"][str(inn)] for r in RA]
        rec["innocent_preserved_5pct"] = wilson(sum(x <= 1.05 for x in ratio), len(ratio)); rec["innocent_ratio"] = tci(ratio)
    A["scen"][key] = rec
s13 = [k for k in A["scen"] if k.startswith(("s1_0.05", "s1_0.1", "s3"))]
nb = [r["scen"][k]["neighbourhood"]["verdict"] == "exact" for r in RA for k in s13]; sg = [r["scen"][k]["single"]["verdict"] == "exact" for r in RA for k in s13]
A["H2_neigh_vs_single"] = sign_test(nb, sg)
fa = [r["scen"][k]["neighbourhood"]["verdict"] for r in RA for k in ("s1_0.0", "s5_0.1")]; A["H3_false_alarm"] = wilson(sum(v != "exact" for v in fa), len(fa))
cost = [(r["scen"][k]["neighbourhood"]["n_fits"], r["scen"][k]["exhaustive"]["n_fits"]) for r in RA for k in A["scen"] if not k.startswith(("s1_0.0", "s5"))]
A["H8_fits_neigh_minus_exh"] = tci([a - b for a, b in cost])
json.dump(A, open(os.path.join(OUT, "A_ANALYSIS.json"), "w", encoding="utf-8"), indent=1, default=float)
lines.append(f"== A (roots {A['n']})")
for k, v in A["scen"].items():
    lines.append(f"{k:8s} " + " | ".join(f"{m}: {W(x['exact'])} {x['counts']} fits {x['fits']['mean']:.1f} abst {x['abstain']}" for m, x in v.items() if isinstance(x, dict) and "exact" in x)
                 + (f" | inquiry {v['neighbourhood'].get('inquiry')}" if v.get("neighbourhood", {}).get("inquiry", {}).get("n") else "")
                 + (f" | innocent<=5%: {W(v['innocent_preserved_5pct'])}" if "innocent_preserved_5pct" in v else ""))
lines.append(f"A-H2 sign test neigh vs single (s1>=.05, s3): {A['H2_neigh_vs_single']}; A-H3 false alarm {W(A['H3_false_alarm'])}; A-H8 fits neigh-exh {F(A['H8_fits_neigh_minus_exh'])}")

# ============================================================== B
RB1 = [r for r in load("b/b1_*.json")]; RB2 = [r for r in load("b/b2_*.json")]; Bq = dict(n1=len(RB1), n2=len(RB2), b1={})
POL = ("passive", "random", "eig", "value", "oracle")
for scen in ("same", "coinc", "common", "partial", "unident"):
    rec = {}
    for p in POL:
        rs = [r["result"][scen][p] for r in RB1]
        rec[p] = dict(correct=wilson(sum(x["correct"] for x in rs), len(rs)), wrong_tie=wilson(sum(x["wrong_tie"] for x in rs), len(rs)),
                      spent=tci([x["spent"] for x in rs]), decisions={d: sum(x["decision"] == d for x in rs) for d in ("tie", "untie", "partial", "abstain")},
                      future_mse=tci([np.log(x["future_mse"]) for x in rs]),
                      interv=wilson(sum(any(a in ("do_a", "do_b") for a in x["acts"]) for x in rs), len(rs)))
    Bq["b1"][scen] = rec
ident = ("same", "coinc", "common", "partial")
v = [r["result"][s]["value"]["correct"] for r in RB1 for s in ident]; pz = [r["result"][s]["passive"]["correct"] for r in RB1 for s in ident]
e = [r["result"][s]["eig"]["correct"] for r in RB1 for s in ident]
Bq["H2_value_vs_passive"] = sign_test(v, pz); Bq["H3_value_vs_eig_correct"] = sign_test(v, e)
from lcn1.inquiry import LOSS, D, H  # noqa: E402


def total_cost(x, truth):
    return x["spent"] + LOSS[D.index(x["decision"]), H.index(truth)]
Bq["H3_cost_value_minus_eig"] = tci([total_cost(r["result"][s]["value"], r["result"][s]["truth"]) - total_cost(r["result"][s]["eig"], r["result"][s]["truth"]) for r in RB1 for s in ident])
Bq["H5_future_value_minus_passive"] = tci([np.log(r["result"][s]["value"]["future_mse"]) - np.log(r["result"][s]["passive"]["future_mse"]) for r in RB1 for s in ident])
b2 = {}
for p in ("accept_user", "uniform", "value_global"):
    prs = [x for r in RB2 for x in r["result"][p]["pairs"]]
    b2[p] = dict(acc=wilson(sum(x["correct"] for x in prs), len(prs)), wrong_tie=wilson(sum(x["wrong_tie"] for x in prs), len(prs)),
                 user_wrong_corrected=wilson(sum(x["correct"] for x in prs if not x["user_right"]), sum(not x["user_right"] for x in prs)),
                 spent=tci([r["result"][p]["spent"] for r in RB2]), future=tci([np.log(x["future_mse"]) for x in prs]))
Bq["b2"] = b2
Bq["H6_value_vs_uniform"] = sign_test([x["correct"] for r in RB2 for x in r["result"]["value_global"]["pairs"]], [x["correct"] for r in RB2 for x in r["result"]["uniform"]["pairs"]])
json.dump(Bq, open(os.path.join(OUT, "B_ANALYSIS.json"), "w", encoding="utf-8"), indent=1, default=float)
lines.append(f"== B (B1 roots {Bq['n1']}, B2 roots {Bq['n2']})")
for s, rec in Bq["b1"].items():
    lines.append(f"{s:8s} " + " | ".join(f"{p}: ok {rec[p]['correct']['p']:.2f} wt {rec[p]['wrong_tie']['p']:.2f} cost {rec[p]['spent']['mean']:.1f} int {rec[p]['interv']['p']:.2f} {rec[p]['decisions']}" for p in POL))
lines.append(f"B-H2 value vs passive {Bq['H2_value_vs_passive']}; value vs eig correct {Bq['H3_value_vs_eig_correct']}; cost value-eig {F(Bq['H3_cost_value_minus_eig'])}; future value-passive {F(Bq['H5_future_value_minus_passive'])}")
for p, x in b2.items():
    lines.append(f"B2 {p:12s} acc {W(x['acc'])} wrong_tie {W(x['wrong_tie'])} user-wrong corrected {W(x['user_wrong_corrected'])} spent {F(x['spent'])}")
lines.append(f"B-H6 value_global vs uniform {Bq['H6_value_vs_uniform']}")

# ============================================================== C
RC = load("c/c_*.json"); Cq = dict(n=len(RC), regimes={})
MET = ("fresh", "reuse", "phi_single", "phi_mix", "oracle_phi")
for reg in ("fixed", "recurring", "none"):
    rs = [r for r in RC if r["regime"] == reg]; rec = dict(n=len(rs), era={})
    def perr(r, e, m, n=1):
        return np.mean([np.log(p["m"][f"{m}/{n}"]["err"] + 1e-4) for p in r["eras"][e]["probes"]])
    def pex(r, e, m, n=1):
        return np.mean([np.log(max(p["m"][f"{m}/{n}"]["nmse"] / p["floor"] - 1, 1e-3)) for p in r["eras"][e]["probes"]])
    def nstar(r, e, m):
        out = []
        for p in r["eras"][e]["probes"]:
            ns = [n for n in (1, 2, 4) if p["m"][f"{m}/{n}"]["nmse"] / p["floor"] - 1 <= 0.1]; out.append(ns[0] if ns else 5)
        return np.mean(out)
    for e in range(8):
        rec["era"][e] = {m: dict(logerr=tci([perr(r, e, m) for r in rs])["mean"], logex=tci([pex(r, e, m) for r in rs])["mean"], nstar=tci([nstar(r, e, m) for r in rs])["mean"]) for m in MET}
        rec["era"][e]["phi_cells"] = tci([r["eras"][e]["storage"]["phi_cells"] for r in rs])["mean"]
    late, early = range(4, 8), range(1, 4)
    rec["H1_growth_err"] = tci([np.mean([perr(r, e, "phi_mix") - perr(r, e, "fresh") for e in late]) - np.mean([perr(r, e, "phi_mix") - perr(r, e, "fresh") for e in early]) for r in rs])
    rec["H1_growth_ex"] = tci([np.mean([pex(r, e, "phi_mix") - pex(r, e, "fresh") for e in late]) - np.mean([pex(r, e, "phi_mix") - pex(r, e, "fresh") for e in early]) for r in rs])
    rec["fresh_trend"] = tci([np.polyfit(range(8), [perr(r, e, "fresh") for e in range(8)], 1)[0] for r in rs])
    rec["mix_minus_fresh_err_all"] = tci([np.mean([perr(r, e, "phi_mix") - perr(r, e, "fresh") for e in range(1, 8)]) for r in rs])
    rec["mix_minus_fresh_ex_all"] = tci([np.mean([pex(r, e, "phi_mix") - pex(r, e, "fresh") for e in range(1, 8)]) for r in rs])
    rec["mix_minus_single_err_late"] = tci([np.mean([perr(r, e, "phi_mix") - perr(r, e, "phi_single") for e in late]) for r in rs])
    rec["single_minus_reuse_err_late"] = tci([np.mean([perr(r, e, "phi_single") - perr(r, e, "reuse") for e in late]) for r in rs])
    rec["oracle_minus_fresh_err_all"] = tci([np.mean([perr(r, e, "oracle_phi") - perr(r, e, "fresh") for e in range(8)]) for r in rs])
    rec["nstar_mix_minus_fresh_late"] = tci([np.mean([nstar(r, e, "phi_mix") - nstar(r, e, "fresh") for e in late]) for r in rs])
    law = lambda r, e: r["eras"][e]["single_law"] is not None and any(x in r["eras"][e]["single_law"]["rho"] for x in ("w", "w2"))
    rec["H2_law_by_era3"] = wilson(sum(law(r, 3) for r in rs), len(rs)); rec["H2_law_at_era7"] = wilson(sum(law(r, 7) for r in rs), len(rs))
    rec["H4_cells_era7_ge2"] = wilson(sum(r["eras"][7]["storage"]["phi_cells"] >= 2 for r in rs), len(rs))
    ev = lambda r, m: np.mean([p["m"][f"{m}/1"]["evals"] for e in range(8) for p in r["eras"][e]["probes"]])
    rec["H7_evals_mix_over_fresh"] = tci([ev(r, "phi_mix") / ev(r, "fresh") for r in rs])
    rec["parent_evals"] = tci([np.mean([r["eras"][e]["cost"]["parent_evals"] for e in range(8)]) for r in rs])
    Cq["regimes"][reg] = rec
json.dump(Cq, open(os.path.join(OUT, "C_ANALYSIS.json"), "w", encoding="utf-8"), indent=1, default=float)
lines.append(f"== C (worlds {Cq['n']})")
for reg, rec in Cq["regimes"].items():
    lines.append(f"{reg}: growth(err, late-early mix-fresh) {F(rec['H1_growth_err'])} growth(ex) {F(rec['H1_growth_ex'])} fresh trend {F(rec['fresh_trend'])} mix-fresh err {F(rec['mix_minus_fresh_err_all'])} ex {F(rec['mix_minus_fresh_ex_all'])}")
    lines.append(f"   mix-single late {F(rec['mix_minus_single_err_late'])} single-reuse late {F(rec['single_minus_reuse_err_late'])} oracle-fresh {F(rec['oracle_minus_fresh_err_all'])} n* mix-fresh late {F(rec['nstar_mix_minus_fresh_late'])}")
    lines.append(f"   law era3 {W(rec['H2_law_by_era3'])} era7 {W(rec['H2_law_at_era7'])} cells>=2 at era7 {W(rec['H4_cells_era7_ge2'])} evals mix/fresh {F(rec['H7_evals_mix_over_fresh'])}")
    lines.append("   era logerr fresh/reuse/single/mix/oracle: " + " ".join(f"e{e}:" + "/".join(f"{rec['era'][e][m]['logerr']:.2f}" for m in MET) for e in range(8)))
open(os.path.join(OUT, "ABC_SUMMARY.txt"), "w", encoding="utf-8").write("\n".join(lines)); print("\n".join(lines))
