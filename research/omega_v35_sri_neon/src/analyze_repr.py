"""Phase C summary: 2x2 representation x direction, strong comparators, combinations, dynamic diagnosis."""
import json
import sys

from common_sri import STUDY, dump, holm, paired
import numpy as np


def m(r, arm, n=8, view="intervention", groups=None):
    v = [t["shots"][str(n)][arm][view] for t in r["assay"] if groups is None or t["group"] in groups]
    return float(np.mean(v))


def summarise(rows):
    out = {}
    arms = list(rows[0]["assay"][0]["shots"]["8"].keys())
    for fam in sorted({r["family"] for r in rows}):
        g = [r for r in rows if r["family"] == fam]
        cell = {"n": len(g), "mse8": {a: float(np.mean([m(r, a) for r in g])) for a in arms},
                "mse8_ordinary": {a: float(np.mean([m(r, a, view="ordinary") for r in g])) for a in arms},
                "mse4": {a: float(np.mean([m(r, a, 4) for r in g])) for a in arms},
                "mse16": {a: float(np.mean([m(r, a, 16) for r in g])) for a in arms}}
        c = {}
        for name, (a, b) in {"fixed_dir-learned_dir": ("fixed_dir", "learned_dir"), "random_dir-learned_dir": ("random_dir", "learned_dir"),
                             "random_full-learned_full": ("random_full", "learned_full"), "fixed_full-learned_full": ("fixed_full", "learned_full"),
                             "learned_full-learned_dir": ("learned_full", "learned_dir"), "learned_iso-learned_dir": ("learned_iso", "learned_dir"),
                             "fixed_iso-fixed_dir": ("fixed_iso", "fixed_dir"), "unrelated_dir-learned_dir": ("unrelated_dir", "learned_dir"),
                             "pooled_dir-learned_dir": ("pooled_dir", "learned_dir"), "direct_ev-learned_dir": ("direct_ev", "learned_dir"),
                             "krr-learned_dir": ("krr", "learned_dir"), "fixed_dir-learned_bank": ("fixed_dir", "learned_bank"),
                             "direct_ev-fixed_dir": ("direct_ev", "fixed_dir")}.items():
            c[name] = paired({r["root"]: m(r, a) - m(r, b) for r in g})
        cell["contrasts"] = c
        if fam == "combo":
            cell["combination"] = {}
            for gt in ("novel_pair", "seen_pair"):
                cell["combination"][gt] = {"mse8": {a: float(np.mean([m(r, a, groups=(gt,)) for r in g])) for a in
                                                    ("fixed_dir", "random_dir", "learned_full", "learned_dir", "direct_ev", "pooled_dir")},
                                           "fixed_dir-learned_dir": paired({r["root"]: m(r, "fixed_dir", groups=(gt,)) - m(r, "learned_dir", groups=(gt,)) for r in g})}
        if fam == "dynamic":
            d = {}
            for lab in ("v34_panel", "stream_panel"):
                keys = g[0]["dynamic_diagnosis"][lab].keys()
                d[lab] = {k: float(np.mean([r["dynamic_diagnosis"][lab][k] for r in g])) for k in keys}
            v = lambda r, lab, k: r["dynamic_diagnosis"][lab][k]
            d["tests"] = {
                "orientation_gain_inferred(iso-dir)": paired({r["root"]: v(r, "v34_panel", "iso_inferred") - v(r, "v34_panel", "dir_inferred") for r in g}),
                "orientation_gain_oracle_seg(iso-dir)": paired({r["root"]: v(r, "v34_panel", "iso_oracle_seg") - v(r, "v34_panel", "dir_oracle_seg") for r in g}),
                "segmentation_effect(inferred-oracle)": paired({r["root"]: v(r, "v34_panel", "dir_inferred") - v(r, "v34_panel", "dir_oracle_seg") for r in g}),
                "panel_effect_dir(v34-stream)": paired({r["root"]: v(r, "v34_panel", "dir_inferred") - v(r, "stream_panel", "dir_inferred") for r in g}),
                "history_representation(dict_dir-learned_hist_dir)": paired({r["root"]: v(r, "v34_panel", "dir_inferred") - v(r, "v34_panel", "learned_hist_dir") for r in g}),
                "true_feature_gap(dict_dir-true_feat_dir)": paired({r["root"]: v(r, "v34_panel", "dir_inferred") - v(r, "v34_panel", "true_feat_dir") for r in g})}
            d["segments"] = {"inferred": float(np.mean([r["dynamic_diagnosis"]["inferred_segments"] for r in g])),
                             "oracle": float(np.mean([r["dynamic_diagnosis"]["oracle_segments"] for r in g]))}
            cell["dynamic"] = d
        cell["cpu"] = {k: float(np.mean([r["cpu"][k] for r in g])) for k in g[0]["cpu"]}
        cell["ranks"] = {k: float(np.mean([r["ranks"][k] for r in g])) for k in g[0]["ranks"]}
        out[fam] = cell
    prim = [out[f]["contrasts"][k] for f in ("latent", "combo", "nonlinear") if f in out for k in ("fixed_dir-learned_dir", "random_dir-learned_dir")]
    holm(prim)
    return out


if __name__ == "__main__":
    run = sys.argv[1]
    rows = [json.loads(p.read_bytes()) for p in sorted((STUDY / "runs" / run).glob("*__*.json"))]
    s = summarise(rows)
    dump(STUDY / "reports" / f"repr_{run}.json", s)
    for fam, c in s.items():
        print(fam, c["n"], {k: round(v, 4) for k, v in c["mse8"].items()})
        print("   ", {k: (round(v["mean"], 4), round(v["sign_p"], 4), v.get("holm") and round(v["holm"], 4), f'{v["positive"]}/{v["n"]}') for k, v in c["contrasts"].items()})
        if "combination" in c:
            print("   combo", {k: (v["mse8"], round(v["fixed_dir-learned_dir"]["mean"], 4), round(v["fixed_dir-learned_dir"]["sign_p"], 4)) for k, v in c["combination"].items()})
        if "dynamic" in c:
            print("   dyn", c["dynamic"]["v34_panel"], c["dynamic"]["stream_panel"])
            print("   dyn tests", {k: (round(v["mean"], 4), round(v["sign_p"], 4), f'{v["positive"]}/{v["n"]}') for k, v in c["dynamic"]["tests"].items()}, c["dynamic"]["segments"])
        print("    cpu", c["cpu"], "ranks", c["ranks"])
