"""Registered battery tests (root is the unit). Usage: python analyze_battery_edi.py <run>"""
from collections import Counter
import json
import sys

from common_edi import STUDY, dump, holm, paired
import numpy as np

from battery_edi import EXT, PROBLEMS, V38

UNNEEDED = ("recurrence", "decoyCommon", "unidentifiable")
NEEDED = ("decoy", "decoyPerm", "variantRare")


def v(r, p, arm):
    return float(np.mean(list(r["problems"][p]["metrics"][arm].values())))


def rm(r, arm, probs):
    return float(np.mean([v(r, p, arm) for p in probs]))


def diff(rows, a, b, probs):
    """paired root means of a - b"""
    return paired({r["root"]: rm(r, a, probs) - rm(r, b, probs) for r in rows})


def summarise(rows):
    s = {"n": len(rows)}
    six = V38
    ai = {"decoy_Probe20_P-EDI4": diff(rows, "Probe20_P", "EDI4", ("decoy",)),
          "six_EDI4-Probe20_P": diff(rows, "EDI4", "Probe20_P", six)}
    ai["pass"] = ai["decoy_Probe20_P-EDI4"]["mean"] >= .003 and ai["decoy_Probe20_P-EDI4"]["sign_p"] < .05 and ai["six_EDI4-Probe20_P"]["mean"] <= .001
    s["ActiveIdentifiability"] = ai
    num = {r["root"]: rm(r, "NoParent_P_a", six) - rm(r, "EDI4_a", six) for r in rows}
    den = {r["root"]: rm(r, "NoParent_P", six) - rm(r, "Oracle_P", six) for r in rows}
    ratio = float(np.mean(list(num.values())) / np.mean(list(den.values())))
    rng = np.random.default_rng(115352); keys = list(num); boot = []
    for _ in range(10000):
        k = rng.choice(keys, len(keys)); boot.append(np.mean([num[i] for i in k]) / np.mean([den[i] for i in k]))
    harm = diff(rows, "EDI4_a", "NoParent_P_a", ("noRelated",))
    ar = {"recovery_ratio": ratio, "ci95": np.quantile(boot, [.025, .975]).tolist(), "numerator": paired(num), "denominator": paired(den),
          "noRelated_harm": harm, "pass": ratio >= .5 and harm["mean"] <= .002}
    an = {r["root"]: rm(r, "EDI4_Yoked0", six) - rm(r, "EDI4", six) for r in rows}
    ad = {r["root"]: rm(r, "EDI4_Yoked0", six) - rm(r, "EDI4_Oracle", six) for r in rows}
    ar["active_conditioned_recovery"] = float(np.mean(list(an.values())) / np.mean(list(ad.values())))
    ar["active_conditioned_numerator"] = paired(an); ar["active_conditioned_denominator"] = paired(ad)
    ar["full_policy_gain_vs_NoParent_P_true"] = diff(rows, "NoParent_P", "EDI4", six)
    ar["v38_style_Probe16_P_a_recovery"] = float(np.mean([rm(r, "NoParent_P_a", six) - rm(r, "Probe16_P_a", six) for r in rows]) / np.mean(list(den.values())))
    ar["noRelated_harm_Probe16_P_a"] = diff(rows, "Probe16_P_a", "NoParent_P_a", ("noRelated",))
    ar["EDIA_a_recovery"] = float(np.mean([rm(r, "NoParent_P_a", six) - rm(r, "EDIA_a", six) for r in rows]) / np.mean(list(den.values())))
    ar["noRelated_harm_EDIA_a"] = diff(rows, "EDIA_a", "NoParent_P_a", ("noRelated",))
    s["AutonomousRetrieval"] = ar
    ks = {"six_Yoked0-EDI4": diff(rows, "EDI4_Yoked0", "EDI4", six), "noRelated_EDI4-Yoked0": diff(rows, "EDI4", "EDI4_Yoked0", ("noRelated",))}
    ks["pass"] = ks["six_Yoked0-EDI4"]["mean"] >= .002 and ks["six_Yoked0-EDI4"]["sign_p"] < .05 and ks["noRelated_EDI4-Yoked0"]["mean"] <= .002
    ks["per_problem_Yoked0-EDI4"] = {p: diff(rows, "EDI4_Yoked0", "EDI4", (p,))["mean"] for p in PROBLEMS}
    ks["Info4_NoParent-EDI4 (natural active no-parent)"] = diff(rows, "Info4_NoParent", "EDI4", six)
    s["KnowledgeSpecificValue"] = ks
    base = ("Random4", "Uniform4", "Least4", "Info4", "Disagree4")
    qu = {b: diff(rows, b, "EDI4", six) for b in base}
    holm(list(qu.values()))
    dq = {b: diff(rows, b, "EDI4", ("decoy",)) for b in base}
    qu["decoy"] = dq
    qu["pass"] = all(qu[b]["mean"] >= .001 and qu[b]["holm"] < .05 and dq[b]["mean"] >= .002 for b in base)
    qu["DisagreeFixed4-EDI4 (panel-free v3.8 analogue)"] = diff(rows, "DisagreeFixed4", "EDI4", six)
    qu["ten_problems"] = {b: diff(rows, b, "EDI4", PROBLEMS)["mean"] for b in base + ("DisagreeFixed4",)}
    s["QuestionUtility"] = qu
    asks = lambda r, p: r["problems"][p]["info"]["EDIA_asks"]
    ad = {"ten_EDIA-EDI8": diff(rows, "EDIA", "EDI8", PROBLEMS),
          "mean_asks": float(np.mean([asks(r, p) for r in rows for p in PROBLEMS])),
          "ask_fraction_unneeded": float(np.mean([asks(r, p) / 8 for r in rows for p in UNNEEDED])),
          "ask_fraction_needed": float(np.mean([asks(r, p) / 8 for r in rows for p in NEEDED])),
          "replanning_EDIPlan8-EDI8": diff(rows, "EDIPlan8", "EDI8", PROBLEMS),
          "asks_by_problem": {p: float(np.mean([asks(r, p) for r in rows])) for p in PROBLEMS}}
    ad["pass"] = ad["ten_EDIA-EDI8"]["mean"] <= .0005 and ad["mean_asks"] <= .7 * 8 and ad["ask_fraction_unneeded"] <= ad["ask_fraction_needed"] - .3
    s["AdaptiveInquiry"] = ad
    # tables
    arms = list(rows[0]["problems"]["decoy"]["metrics"])
    s["table_mse"] = {p: {a: float(np.mean([v(r, p, a) for r in rows])) for a in arms} for p in PROBLEMS}
    s["choices_b32"] = {p: {a: dict(Counter(r["problems"][p]["info"][a + "_choice"]["32"] for r in rows))
                            for a in ("Probe20_P", "EDI4", "Disagree4", "Info4", "Uniform4", "EDIA", "Probe20_P_a", "EDI4_a")} for p in PROBLEMS}
    s["oracle_roles"] = {p: dict(Counter(r["problems"][p]["info"]["Oracle_P_role"] for r in rows)) for p in PROBLEMS}
    s["ask_actions_EDI4"] = {p: dict(Counter(str(a) for r in rows for a in r["problems"][p]["info"]["EDI4_ask_actions"])) for p in PROBLEMS}
    s["acquire_cpu_us_per_question"] = {a: float(np.mean([r["problems"][p]["info"][a + "_cpu_acquire_ns"] / max(1, r["problems"][p]["info"][a + "_asks"]) for r in rows for p in PROBLEMS]) / 1e3)
                                        for a in ("Random4", "Uniform4", "Least4", "Info4", "Disagree4", "DisagreeFixed4", "EDI4", "EDIA")}
    al = [r["problems"][p]["info"]["EDI4_a_alarm"] for r in rows for p in PROBLEMS]
    s["autonomous_change"] = {"units": len(al), "no_alarm": sum(a is None for a in al), "false_before": sum(a is not None and a[0] < 96 for a in al),
                              "estimate_abs_error_median": float(np.median([abs(a[1] - 96) for a in al if a])), "delay_median": float(np.median([a[0] - 96 for a in al if a]))}
    s["extension_vs_NoParent_P"] = {p: {a: diff(rows, "NoParent_P", a, (p,))["mean"] for a in ("Probe20_P", "EDI4", "EDIA", "Uniform4", "Info4", "Oracle_P")} for p in EXT}
    return s


if __name__ == "__main__":
    run = sys.argv[1]
    rows = [json.loads(p.read_bytes()) for p in sorted((STUDY / "runs" / run).glob("root_*.json"))]
    s = summarise(rows)
    dump(STUDY / "reports" / f"battery_{run}.json", s)
    f = lambda t: f"{t['mean']:+.5f} [{t['ci95'][0]:+.5f},{t['ci95'][1]:+.5f}] p={t['sign_p']:.4f} {t['positive']}/{t['n']}"
    for h in ("ActiveIdentifiability", "AutonomousRetrieval", "KnowledgeSpecificValue", "QuestionUtility", "AdaptiveInquiry"):
        print("==", h)
        for k, t in s[h].items():
            print(" ", k, f(t) if isinstance(t, dict) and "ci95" in t and "positive" in t else t)
