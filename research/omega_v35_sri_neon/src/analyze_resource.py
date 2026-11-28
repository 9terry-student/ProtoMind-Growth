"""Phase G summary: equal-observation and CPU-matched comparisons; CPU categories; learning curves."""
import json
import sys

from common_sri import STUDY, dump, paired
import numpy as np


def main(brun, grun):
    life = {(r["family"], r["root"]): r for r in (json.loads(p.read_bytes()) for p in (STUDY / "runs" / brun).glob("*__*.json"))}
    res = json.loads((STUDY / "runs" / grun / "raw.json").read_bytes())
    out = {}
    for fam in sorted({r["family"] for r in res}):
        g = [r for r in res if r["family"] == fam]
        L = [life[(fam, r["root"])] for r in g]
        held = lambda l, a: float(np.mean([h["mse"] for h in l["arms"][a]["held"]]))
        cell = {"n": len(g)}
        cell["held_equal_observations"] = {a: float(np.mean([held(l, a) for l in L])) for a in ("Guard", "SRI1", "SRIK", "CovReplay", "Direct", "Recursive")}
        cell["held_equal_observations"]["Reinvest(CPU of SRIK)"] = float(np.mean([np.mean([h["mse"] for h in r["held"]]) for r in g]))
        cell["cpu_seconds"] = {a: float(np.mean([sum(l["arms"][a]["cpu"].values()) for l in L])) for a in ("Guard", "SRI1", "SRIK", "CovReplay", "Direct")}
        cell["cpu_seconds"]["Reinvest"] = float(np.mean([r["cpu"] for r in g]))
        cell["cpu_match_within_10pct"] = int(sum(abs(r["cpu"] / max(r["cpu_target"], 1e-9) - 1) <= .1 for r in g))
        cats = {}
        for l in L:
            for k, v in l["arms"]["SRIK"]["cpu"].items():
                cats[k] = cats.get(k, 0.) + v / len(L)
        cell["srik_cpu_categories"] = cats
        cell["comparator_selection_cpu"] = float(np.mean([l["comparators"]["comparator_selection_cpu"] for l in L]))
        cell["contrast_Reinvest_minus_SRIK_held"] = paired({r["root"]: float(np.mean([h["mse"] for h in r["held"]])) - held(life[(fam, r["root"])], "SRIK") for r in g})
        nov = lambda l, a: float(np.mean([t["shots"]["8"]["mse"].get(a, t["shots"]["8"]["mse"]["Direct_ev"])[0] for t in l["assay"]]))
        cell["novel8"] = {a: float(np.mean([nov(l, a) for l in L])) for a in ("SRIK_bma", "Guard", "CovFull", "CovMix", "MTL", "Direct_ev")}
        cell["novel8"]["Reinvest"] = float(np.mean([np.mean([t["8"] for t in r["novel"]]) for r in g]))
        cell["contrast_novel8"] = {a: paired({r["root"]: (float(np.mean([t["8"] for t in r["novel"]])) if a == "Reinvest" else nov(life[(fam, r["root"])], a))
                                              - nov(life[(fam, r["root"])], "SRIK_bma") for r in g}) for a in ("Reinvest", "CovFull", "CovMix", "MTL")}
        # equal-observation learning curves (held intervention MSE by stream position, averaged over roots)
        curves = {}
        for a in ("Guard", "SRIK", "Direct", "CovReplay"):
            m = min(len(l["arms"][a]["held"]) for l in L)
            curves[a] = np.mean([[h["mse"] for h in l["arms"][a]["held"][:m]] for l in L], 0).tolist()
        m = min(len(r["held"]) for r in g)
        curves["Reinvest"] = np.mean([[h["mse"] for h in r["held"][:m]] for r in g], 0).tolist()
        cell["curves"] = curves
        out[fam] = cell
    dump(STUDY / "reports" / f"resource_{grun}.json", out)
    for fam, c in out.items():
        print(fam, {k: round(v, 4) for k, v in c["held_equal_observations"].items()}, "cpu", {k: round(v, 2) for k, v in c["cpu_seconds"].items()},
              "match", c["cpu_match_within_10pct"], "R-S", round(c["contrast_Reinvest_minus_SRIK_held"]["mean"], 4), round(c["contrast_Reinvest_minus_SRIK_held"]["sign_p"], 3))
        print("    novel8", {k: round(v, 4) for k, v in c["novel8"].items()}, {k: (round(v["mean"], 4), round(v["sign_p"], 3)) for k, v in c["contrast_novel8"].items()})
        print("    cats", {k: round(v, 3) for k, v in c["srik_cpu_categories"].items()}, "comp", round(c["comparator_selection_cpu"], 3))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
