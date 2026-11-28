"""Phase D summary: self-confirmation under injected wrong first structures and natural growth tests."""
import json
import sys

from common_sri import STUDY, dump, holm, paired
import numpy as np


def wr(life):
    """wrong_retained of the final live frame: 1 if the injected frame is still live, 0 if the final frame
    belongs to another dictionary or no frame, else the measured fraction."""
    if life["final_is_injected"]:
        return 1.
    f = life["final_live"]
    if f is None:
        return 0.
    return float(f.get("wrong_retained", 0.))


def nov(life, n="8", key="live"):
    return float(np.mean([t[n][key] for t in life["assay"]]))


def summarise(rows):
    out = {}
    for fam in sorted({r["family"] for r in rows}):
        g = [r for r in rows if r["family"] == fam]
        cell = {"n": len(g), "injected": {}, "natural": {}}
        for h in ("orthogonal", "random", "half"):
            c = {}
            for a in ("Fixed", "Flat", "Recursive", "Combined"):
                L = [r["lives"][f"{h}/{a}"] for r in g]
                c[a] = {"wrong_retained": float(np.mean([wr(l) for l in L])),
                        "final_inside_truth": float(np.mean([l["final_live"]["frame_inside_truth"] for l in L if l["final_live"]])),
                        "final_truth_captured": float(np.mean([l["final_live"]["truth_captured"] for l in L if l["final_live"]])),
                        "still_injected": sum(l["final_is_injected"] for l in L), "novel8": float(np.mean([nov(l) for l in L])),
                        "held": float(np.mean([l["held_mean"] for l in L]))}
            cell["injected"][h] = c
        pool = lambda r, a: np.mean([wr(r["lives"][f"{h}/{a}"]) for h in ("orthogonal", "half")])
        cell["self_confirmation_recursive_minus_flat"] = paired({r["root"]: pool(r, "Recursive") - pool(r, "Flat") for r in g})
        cell["self_confirmation_combined_minus_flat"] = paired({r["root"]: pool(r, "Combined") - pool(r, "Flat") for r in g})
        nv = lambda r, a: np.mean([nov(r["lives"][f"{h}/{a}"]) for h in ("orthogonal", "half")])
        cell["injected_novel8_flat_minus_recursive"] = paired({r["root"]: nv(r, "Flat") - nv(r, "Recursive") for r in g})
        for a in ("Fixed", "Flat", "Recursive", "Combined", "Direct"):
            L = [r["lives"][f"none/{a}"] for r in g]
            cell["natural"][a] = {"novel8": float(np.mean([nov(l) for l in L])), "novel8_iso": float(np.mean([nov(l, key="iso") for l in L])),
                                  "lives_with_frame": sum(l["final_live"] is not None for l in L),
                                  "parent_use_lives": sum(l["parent_use"] > 0 for l in L), "held": float(np.mean([l["held_mean"] for l in L])),
                                  "final_inside_truth": float(np.mean([l["final_live"]["frame_inside_truth"] for l in L if l["final_live"]])) if any(l["final_live"] for l in L) else None}
        t = {"Fixed-Recursive": paired({r["root"]: nov(r["lives"]["none/Fixed"]) - nov(r["lives"]["none/Recursive"]) for r in g}),
             "Flat-Recursive": paired({r["root"]: nov(r["lives"]["none/Flat"]) - nov(r["lives"]["none/Recursive"]) for r in g}),
             "Recursive_iso-Recursive": paired({r["root"]: nov(r["lives"]["none/Recursive"], key="iso") - nov(r["lives"]["none/Recursive"]) for r in g}),
             "Combined-Recursive": paired({r["root"]: nov(r["lives"]["none/Combined"]) - nov(r["lives"]["none/Recursive"]) for r in g})}
        holm([t["Fixed-Recursive"], t["Flat-Recursive"]])
        cell["natural_tests"] = t
        out[fam] = cell
    return out


if __name__ == "__main__":
    run = sys.argv[1]
    rows = [json.loads(p.read_bytes()) for p in sorted((STUDY / "runs" / run).glob("*__*.json"))]
    s = summarise(rows)
    dump(STUDY / "reports" / f"recursive_{run}.json", s)
    for fam, c in s.items():
        print(fam, c["n"])
        for h, v in c["injected"].items():
            print("  ", h, {a: {k: (round(x, 3) if isinstance(x, float) else x) for k, x in d.items()} for a, d in v.items()})
        for k in ("self_confirmation_recursive_minus_flat", "self_confirmation_combined_minus_flat", "injected_novel8_flat_minus_recursive"):
            v = c[k]; print("  ", k, round(v["mean"], 4), [round(z, 4) for z in v["ci95"]], round(v["sign_p"], 4), f'{v["positive"]}/{v["n"]}')
        print("   natural", {a: {k: (round(x, 4) if isinstance(x, float) else x) for k, x in d.items()} for a, d in c["natural"].items()})
        print("   tests", {k: (round(v["mean"], 4), round(v["sign_p"], 4), v.get("holm") and round(v["holm"], 4)) for k, v in c["natural_tests"].items()})
