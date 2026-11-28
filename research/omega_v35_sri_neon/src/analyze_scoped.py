"""Phase B summary: root-level novel-task contrasts, admission, selection diagnostics, in-life loss, CPU."""
import json
import sys
from statistics import mean

from common_sri import STUDY, beta_upper, dump, holm, paired
import numpy as np

ARMS = ("Direct_ev", "Guard", "Recursive", "CovFull", "CovMix", "MTL", "SRI1", "SRIK_bma", "SRIK_hard", "SRIK_loo",
        "SRIK_nodirect", "SRIK_iso", "RandomBank")


def task_mean(r, arm, n=8, view=0, groups=None):
    v = [t["shots"][str(n)]["mse"].get(arm, t["shots"][str(n)]["mse"]["Direct_ev"])[view] for t in r["assay"]
         if groups is None or t["group"] in groups]
    return float(np.mean(v)) if v else None


def summarise(rows):
    out = {}
    for fam in sorted({r["family"] for r in rows}):
        g = [r for r in rows if r["family"] == fam]
        cell = {"n": len(g), "admission": {}, "mse8_intervention": {}, "mse8_ordinary": {}, "contrasts": {}}
        for arm, key in (("Guard", "frames"), ("Recursive", "frames"), ("SRI1", "frames"), ("SRIK", "frames")):
            lives = sum(bool(r["arms"][arm]["frames"]) for r in g)
            cell["admission"][arm] = {"lives": lives, "rate": lives / len(g), "upper95": beta_upper(lives, len(g))}
        cell["admission"]["SRIK_K"] = [len(r["arms"]["SRIK"]["final"] or []) for r in g]
        for arm in ARMS + ("OracleSelect",):
            vals = [task_mean(r, arm) for r in g if arm != "OracleSelect" or any("OracleSelect" in t["shots"]["8"]["mse"] for t in r["assay"])]
            cell["mse8_intervention"][arm] = float(np.mean([v for v in vals if v is not None])) if vals else None
            if arm != "OracleSelect":
                cell["mse8_ordinary"][arm] = float(np.mean([task_mean(r, arm, view=1) for r in g]))
        ref = "SRIK_bma"
        tests = {}
        for other in ("Guard", "Recursive", "Direct_ev", "CovFull", "CovMix", "MTL", "SRI1", "SRIK_nodirect", "SRIK_iso",
                      "RandomBank", "SRIK_hard", "SRIK_loo"):
            tests[other] = paired({r["root"]: task_mean(r, other) - task_mean(r, ref) for r in g})
        holm([tests[k] for k in ("Guard", "CovFull", "MTL", "Direct_ev")])
        cell["contrasts"] = {k: {kk: v.get(kk) for kk in ("n", "mean", "ci95", "sign_p", "holm", "positive", "negative")}
                             for k, v in tests.items()}
        # group-resolved (evaluator labels) for partial / multi / drift
        groups = sorted({str(t["group"]) for r in g for t in r["assay"]})
        cell["by_group"] = {}
        for gr in groups:
            sel = [t for r in g for t in r["assay"] if str(t["group"]) == gr]
            cell["by_group"][gr] = {arm: float(np.mean([t["shots"]["8"]["mse"].get(arm, t["shots"]["8"]["mse"]["Direct_ev"])[0]
                                                        for t in sel])) for arm in ("Direct_ev", "Guard", "SRI1", "SRIK_bma", "CovMix", "MTL")}
            w = [sum(t["shots"]["8"]["weights"]["SRIK_bma"][:3]) for t in sel if len(t["shots"]["8"]["weights"].get("SRIK_bma", [1])) > 3]
            cell["by_group"][gr]["direct_weight_when_bank"] = float(np.mean(w)) if w else None
        # in-life
        cell["in_life_intervention"] = {a: float(mean(mean(h["mse"] for h in r["arms"][a]["held"]) for r in g))
                                        for a in ("Guard", "Recursive", "CovReplay", "Direct", "SRI1", "SRIK")}
        cell["in_life_contrast_guard_minus_srik"] = paired({r["root"]: mean(h["mse"] for h in r["arms"]["Guard"]["held"]) -
                                                            mean(h["mse"] for h in r["arms"]["SRIK"]["held"]) for r in g})
        cell["cpu"] = {a: float(mean(sum(r["arms"][a]["cpu"].values()) for r in g)) for a in ("Guard", "SRI1", "SRIK", "Direct")}
        cell["comparator_cpu"] = float(mean(r["comparators"]["comparator_selection_cpu"] for r in g))
        out[fam] = cell
    return out


if __name__ == "__main__":
    run = sys.argv[1]
    rows = [json.loads(p.read_bytes()) for p in sorted((STUDY / "runs" / run).glob("*__*.json"))]
    s = summarise(rows)
    dump(STUDY / "reports" / f"scoped_{run}.json", s)
    for fam, c in s.items():
        a = c["admission"]
        print(f"{fam:12s} adm G{a['Guard']['lives']} S1 {a['SRI1']['lives']} SK {a['SRIK']['lives']} K={a['SRIK_K']}")
        print("   mse8", {k: round(v, 4) for k, v in c["mse8_intervention"].items() if v is not None})
        print("   vs SRIK", {k: (round(v["mean"], 4), round(v["sign_p"], 3)) for k, v in c["contrasts"].items()})
        if len(c["by_group"]) > 1:
            print("   groups", {g: {k: (round(v, 4) if v is not None else None) for k, v in d.items()} for g, d in c["by_group"].items()})
        print("   life", {k: round(v, 4) for k, v in c["in_life_intervention"].items()}, "cpu", {k: round(v, 2) for k, v in c["cpu"].items()})
