"""Life analysis: continuous transfer, recursive acquisition, cumulative costs (root is the unit)."""
import json
import sys

from common_akt import STUDY, dump, holm, paired
import numpy as np

POL = ("NoParent", "Probe", "Similarity", "BMA", "FixedFirst", "FlatBank", "Flat", "OracleParent", "WindowDirect")
CHAIN = (5, 7, 9)       # L3, L4, L5
LATER = tuple(range(2, 10))


def pm(r, key, pol, idx, field="panel_mean"):
    c = r[key][pol]["contexts"]
    return float(np.mean([c[str(i)][field] for i in idx]))


def stop(r, key, pol, idx):
    c = r[key][pol]["contexts"]
    return float(np.mean([c[str(i)]["own_stop"] if c[str(i)]["own_stop"] is not None else 160 for i in idx]))


def summarise(rows):
    s = {"n": len(rows)}
    a = "policies"
    ct = {"WindowDirect-Probe": paired({r["root"]: pm(r, a, "WindowDirect", LATER) - pm(r, a, "Probe", LATER) for r in rows}),
          "Flat-Probe": paired({r["root"]: pm(r, a, "Flat", LATER) - pm(r, a, "Probe", LATER) for r in rows})}
    holm(list(ct.values()))
    ct["pass"] = all(t["mean"] >= .004 and t["holm"] < .05 for t in ct.values() if isinstance(t, dict))
    ct["NoParent-Probe"] = paired({r["root"]: pm(r, a, "NoParent", LATER) - pm(r, a, "Probe", LATER) for r in rows})
    ct["OracleParent-Probe"] = paired({r["root"]: pm(r, a, "OracleParent", LATER) - pm(r, a, "Probe", LATER) for r in rows})
    s["ContinuousTransfer"] = ct
    t = "policies_true"
    rc = {}
    for base in ("FixedFirst", "Flat"):
        rc[f"stop_{base}-Probe_rel"] = paired({r["root"]: (stop(r, t, base, CHAIN) - stop(r, t, "Probe", CHAIN)) / stop(r, t, base, CHAIN) for r in rows})
        rc[f"panel_{base}-Probe"] = paired({r["root"]: pm(r, t, base, CHAIN) - pm(r, t, "Probe", CHAIN) for r in rows})
    holm([rc[k] for k in rc])
    rc["pass"] = (all(rc[f"stop_{b}-Probe_rel"]["mean"] >= .20 for b in ("FixedFirst", "Flat")) and
                  all(rc[f"panel_{b}-Probe"]["mean"] >= .004 for b in ("FixedFirst", "Flat")) and
                  all(rc[k]["holm"] < .05 for k in rc if isinstance(rc[k], dict)))
    rc["inheritance_FlatBank-Probe_panel"] = paired({r["root"]: pm(r, t, "FlatBank", CHAIN) - pm(r, t, "Probe", CHAIN) for r in rows})
    rc["inheritance_FlatBank-Probe_stop"] = paired({r["root"]: stop(r, t, "FlatBank", CHAIN) - stop(r, t, "Probe", CHAIN) for r in rows})
    rc["NoParent-Probe_panel"] = paired({r["root"]: pm(r, t, "NoParent", CHAIN) - pm(r, t, "Probe", CHAIN) for r in rows})
    rc["OracleParent-Probe_panel"] = paired({r["root"]: pm(r, t, "OracleParent", CHAIN) - pm(r, t, "Probe", CHAIN) for r in rows})
    # chain parent choices (true boundaries)
    choice = {}
    for i, lab in zip(CHAIN, ("L3", "L4", "L5")):
        from collections import Counter
        choice[lab] = dict(Counter(r[t]["Probe"]["contexts"][str(i)]["parent_label"] for r in rows))
    rc["Probe_parent_choice_true_boundary"] = choice
    s["RecursiveAcquisition"] = rc
    cum = {}
    for key in ("policies", "policies_true"):
        cum[key] = {}
        for pol in POL:
            if pol not in rows[0][key]:
                continue
            cum[key][pol] = {"experience_to_stop": float(np.mean([stop(r, key, pol, LATER) * len(LATER) for r in rows])),
                             "cpu_ms": float(np.mean([r[key][pol]["cpu_total_ns"] for r in rows]) / 1e6),
                             "cpu_by_category_ms": {k: float(np.mean([r[key][pol]["cpu_ns"][k] for r in rows]) / 1e6) for k in rows[0][key][pol]["cpu_ns"]},
                             "solves": float(np.mean([r[key][pol]["solves"] for r in rows])),
                             "panel_later": float(np.mean([pm(r, key, pol, LATER) for r in rows])),
                             "panel_at_stop_ok": float(np.mean([np.mean([(c["panel_at_stop"] or 1) <= .004 for k_, c in r[key][pol]["contexts"].items() if int(k_) in LATER]) for r in rows])),
                             "censored_contexts": float(np.mean([sum(r[key][pol]["contexts"][str(i)]["own_stop"] is None for i in LATER) for r in rows]))}
    base = min(("NoParent", "Flat", "WindowDirect"), key=lambda p: cum["policies"][p]["experience_to_stop"])
    rel = paired({r["root"]: (stop(r, a, base, LATER) - stop(r, a, "Probe", LATER)) / stop(r, a, base, LATER) for r in rows})
    s["CumulativeGrowth"] = {"strongest_baseline": base, "experience_rel_saving": rel, "table": cum,
                             "cpu_probe_ms": cum["policies"]["Probe"]["cpu_ms"], "cpu_base_ms": cum["policies"][base]["cpu_ms"],
                             "pass": rel["mean"] >= .10 and cum["policies"]["Probe"]["cpu_ms"] <= cum["policies"][base]["cpu_ms"]}
    al = [len(r["policies"]["Probe"]["events"]) for r in rows]
    s["detection"] = {"alarms_per_life_Probe": float(np.mean(al)), "true_changes": 9}
    return s


if __name__ == "__main__":
    run = sys.argv[1]
    rows = [json.loads(p.read_bytes()) for p in sorted((STUDY / "runs" / run).glob("root_*.json"))]
    s = summarise(rows)
    dump(STUDY / "reports" / f"life_{run}.json", s)
    f = lambda t: f"{t['mean']:+.5f} [{t['ci95'][0]:+.5f},{t['ci95'][1]:+.5f}] p={t['sign_p']:.4f}" + (f" holm={t['holm']:.4f}" if 'holm' in t else '') + f" {t['positive']}/{t['n']}"
    print("n", s["n"])
    for k, v in s["ContinuousTransfer"].items():
        print("CT", k, v if k == "pass" else f(v))
    for k, v in s["RecursiveAcquisition"].items():
        print("RA", k, v if not isinstance(v, dict) or "mean" not in v else f(v))
    c = s["CumulativeGrowth"]; print("CG base", c["strongest_baseline"], f(c["experience_rel_saving"]), "cpu", round(c["cpu_probe_ms"], 1), round(c["cpu_base_ms"], 1), "pass", c["pass"])
    for key in c["table"]:
        for p, v in c["table"][key].items():
            print("  ", key[-4:], f"{p:12s}", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k != "cpu_by_category_ms"})
    print(s["detection"])
