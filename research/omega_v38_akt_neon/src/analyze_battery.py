"""Battery analysis: registered primary tests and secondary tables (root is the unit)."""
from collections import Counter
import json
import sys

from common_akt import STUDY, dump, holm, paired
import numpy as np
from scipy.stats import spearmanr

PROB = ("recurrence", "variantCommon", "variantRare", "decoy", "noRelated", "outOfScope")
RELATED = ("recurrence", "variantCommon", "variantRare", "decoy", "outOfScope")
B3 = ("16", "32", "64")
ARMS = ("NoParent_true", "TrueParent_true", "Unrelated_true", "RandomNorm_true", "RandomMatched_true", "Oracle_true",
        "Pred_true", "Evidence_true", "Probe_true", "Residual_true", "Recency_true", "Similarity_true", "ProbeEB_true",
        "VerifiedProbe_true", "BMA_true", "ContinuousProbe_true", "Probe20_true", "InquiryProbe_true",
        "NoParent_auto", "Probe_auto", "Pred_auto", "VerifiedProbe_auto", "Oracle_auto", "WindowDirect", "ReplayParent_true", "PooledPrior_true")


def v(r, p, arm):
    vals = [r["problems"][p]["budgets"][b].get(arm) for b in B3]
    return None if any(x is None for x in vals) else float(np.mean(vals))


def rootmean(r, arm, probs):
    vals = [v(r, p, arm) for p in probs]
    vals = [x for x in vals if x is not None]
    return float(np.mean(vals)) if vals else None


def to_target(r, p, arm, target=.004):
    for b in sorted(r["problems"][p]["budgets"], key=int):
        x = r["problems"][p]["budgets"][b].get(arm)
        if x is not None and x <= target:
            return int(b)
    return 999  # censored beyond 192


def summarise(rows):
    s = {"n": len(rows)}
    # primary
    pc = {k: paired({r["root"]: rootmean(r, k, RELATED) - rootmean(r, "TrueParent_true", RELATED) for r in rows})
          for k in ("NoParent_true", "Unrelated_true", "RandomNorm_true")}
    holm(list(pc.values()))
    pc["RandomMatched_true (error-location control)"] = paired({r["root"]: rootmean(r, "RandomMatched_true", RELATED) - rootmean(r, "TrueParent_true", RELATED) for r in rows})
    s["ParentCausality"] = pc
    s["ParentCausality"]["pass"] = all(pc[k]["mean"] >= .004 and pc[k]["holm"] < .05 for k in ("NoParent_true", "Unrelated_true", "RandomNorm_true"))
    realised = {r["root"]: rootmean(r, "NoParent_auto", PROB) - rootmean(r, "Probe_auto", PROB) for r in rows}
    potential = {r["root"]: rootmean(r, "NoParent_true", PROB) - rootmean(r, "Oracle_true", PROB) for r in rows}
    ratio = float(np.mean(list(realised.values())) / np.mean(list(potential.values())))
    rng = np.random.default_rng(114352); keys = list(realised)
    boot = []
    for _ in range(10000):
        k = rng.choice(keys, len(keys))
        boot.append(np.mean([realised[i] for i in k]) / np.mean([potential[i] for i in k]))
    harm = paired({r["root"]: v(r, "noRelated", "Probe_auto") - v(r, "noRelated", "NoParent_auto") for r in rows})
    s["AutonomousRetrieval"] = {"recovery_ratio": ratio, "ci95": np.quantile(boot, [.025, .975]).tolist(),
                                "realised": paired(realised), "potential": paired(potential), "noRelated_harm": harm,
                                "pass": ratio >= .5 and harm["mean"] <= .002}
    for alt in ("VerifiedProbe_auto", "Pred_auto"):
        rr = {r["root"]: rootmean(r, "NoParent_auto", PROB) - rootmean(r, alt, PROB) for r in rows}
        s["AutonomousRetrieval"][f"recovery_{alt}"] = float(np.mean(list(rr.values())) / np.mean(list(potential.values())))
        s["AutonomousRetrieval"][f"noRelated_harm_{alt}"] = paired({r["root"]: v(r, "noRelated", alt) - v(r, "noRelated", "NoParent_auto") for r in rows})["mean"]
    dec = paired({r["root"]: v(r, "decoy", "Pred_true") - v(r, "decoy", "Probe_true") for r in rows})
    allp = paired({r["root"]: rootmean(r, "Probe_true", PROB) - rootmean(r, "Pred_true", PROB) for r in rows})
    s["LearningValue"] = {"decoy_Pred-Probe": dec, "all_Probe-Pred": allp,
                          "pass": dec["mean"] >= .003 and dec["sign_p"] < .05 and allp["mean"] <= .001}
    iq = paired({r["root"]: v(r, "decoy", "Probe20_true") - v(r, "decoy", "InquiryProbe_true") for r in rows})
    iqa = paired({r["root"]: rootmean(r, "InquiryProbe_true", PROB) - rootmean(r, "Probe20_true", PROB) for r in rows})
    gate = s["ParentCausality"]["pass"] and s["AutonomousRetrieval"]["pass"]
    s["InquiryValue"] = {"gate_open": gate, "decoy_Probe20-Inquiry": iq, "all_harm": iqa,
                         "pass": (iq["mean"] >= .003 and iqa["mean"] <= .001) if gate else None,
                         "asked_fraction": float(np.mean([r["problems"][p]["budgets"]["32"]["InquiryProbe_true_asked"] for r in rows for p in PROB]))}
    # secondary tables
    tab = {}
    for p in PROB:
        tab[p] = {a: (float(np.mean([v(r, p, a) for r in rows if v(r, p, a) is not None])) if any(v(r, p, a) is not None for r in rows) else None) for a in ARMS}
        tab[p]["choices_b32"] = {k: dict(Counter(r["problems"][p]["budgets"]["32"].get(k + "_choice") for r in rows))
                                 for k in ("Pred_true", "Evidence_true", "Probe_true", "Residual_true", "Similarity_true", "ContinuousProbe_true", "Probe20_true", "InquiryProbe_true", "Probe_auto")}
        tab[p]["to_target_0.004"] = {a: float(np.mean([to_target(r, p, a) for r in rows])) for a in ("NoParent_true", "TrueParent_true", "Probe_true", "Probe_auto", "Oracle_true", "WindowDirect")}
        tab[p]["censored_NoParent"] = sum(to_target(r, p, "NoParent_true") == 999 for r in rows)
        # V_pred vs V_learn
        cors, dis = [], 0
        for r in rows:
            dg = r["problems"][p]["diagnostics"]
            vp = [d["V_pred_panel"] for d in dg]; vl = [d["V_learn"]["32"] for d in dg]
            if len(set(vp)) > 1:
                cors.append(spearmanr(vp, vl).correlation)
            if int(np.argmax(vp)) != int(np.argmax(vl)):
                dis += 1
        tab[p]["spearman_Vpred_Vlearn32"] = float(np.nanmean(cors)) if cors else None
        tab[p]["argmax_dissociation_roots"] = dis
        al = [r["problems"][p]["alarm"] for r in rows]
        tab[p]["autonomous_change"] = {"alarmed": sum(a is not None for a in al), "false_before": sum(a is not None and a[0] < 96 for a in al),
                                       "delay_median": float(np.median([a[0] - 96 for a in al if a])), "estimate_abs_error_median": float(np.median([abs(a[1] - 96) for a in al if a]))}
        tab[p]["selection_cpu_us"] = {k: float(np.mean([r["problems"][p]["selection_cpu_ns"][k] for r in rows]) / 1e3) for k in rows[0]["problems"][p]["selection_cpu_ns"]}
    s["table"] = tab
    s["secondary_vs_NoParent_true_allproblems"] = {a: paired({r["root"]: rootmean(r, "NoParent_true", PROB) - rootmean(r, a, PROB) for r in rows})
                                                   for a in ("Probe_true", "Pred_true", "Evidence_true", "VerifiedProbe_true", "ProbeEB_true", "BMA_true", "ContinuousProbe_true", "Residual_true", "Similarity_true", "Recency_true", "Oracle_true", "PooledPrior_true", "WindowDirect")}
    return s


if __name__ == "__main__":
    run = sys.argv[1]
    rows = [json.loads(p.read_bytes()) for p in sorted((STUDY / "runs" / run).glob("root_*.json"))]
    s = summarise(rows)
    dump(STUDY / "reports" / f"battery_{run}.json", s)
    f = lambda t: f"{t['mean']:+.5f} [{t['ci95'][0]:+.5f},{t['ci95'][1]:+.5f}] p={t['sign_p']:.4f}" + (f" holm={t['holm']:.4f}" if 'holm' in t else '') + f" {t['positive']}/{t['n']}"
    print("n", s["n"])
    for k, t in s["ParentCausality"].items():
        print("PC", k, t if k == "pass" else f(t))
    a = s["AutonomousRetrieval"]; print("AR ratio", round(a["recovery_ratio"], 3), [round(x, 3) for x in a["ci95"]], "harm", f(a["noRelated_harm"]), "pass", a["pass"])
    print("   alt", {k: round(x, 4) for k, x in a.items() if k.startswith("recovery_") or k.startswith("noRelated_harm_")})
    print("LV decoy", f(s["LearningValue"]["decoy_Pred-Probe"]), "all", f(s["LearningValue"]["all_Probe-Pred"]), "pass", s["LearningValue"]["pass"])
    i = s["InquiryValue"]; print("IQ gate", i["gate_open"], "decoy", f(i["decoy_Probe20-Inquiry"]), "harm", f(i["all_harm"]), "asked", round(i["asked_fraction"], 3))
    for p, t in s["table"].items():
        print(p, {k.replace("_true", ""): round(x, 4) for k, x in t.items() if isinstance(x, float)})
        print("    choices", {k: v_ for k, v_ in t["choices_b32"].items() if k in ("Pred_true", "Probe_true", "ContinuousProbe_true", "InquiryProbe_true", "Probe_auto")})
        print("    target", t["to_target_0.004"], "cens", t["censored_NoParent"], "rho", t["spearman_Vpred_Vlearn32"], "dis", t["argmax_dissociation_roots"], t["autonomous_change"])
    print("sec", {k: (round(t["mean"], 4), round(t["sign_p"], 4)) for k, t in s["secondary_vs_NoParent_true_allproblems"].items()})
