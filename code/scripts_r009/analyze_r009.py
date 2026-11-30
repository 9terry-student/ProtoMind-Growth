"""R009 analysis: X2-0 (formation + cause diagnosis), X2-1 (units/items/grammars across lives), X3 (inquiry).
Writes analysis_r009/X20_ANALYSIS.json, X21_ANALYSIS.json, X3_ANALYSIS.json and prints compact tables."""
import json, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats9 import comp, fmt

R = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs_r009")
A = os.path.join(os.path.dirname(R), "analysis_r009")
GENS = ("gen1", "gen2", "gen3", "gen4", "side")


def load(sub):
    return [json.load(open(f, encoding="utf-8")) for f in glob.glob(os.path.join(R, sub, "*.json"))
            if "FAILED" not in f and "life1_" not in f and not f.endswith(".tmp")]


def x20():
    rows = load("X20"); out = {}
    for world in ("comp8", "comp8h"):
        W = [r for r in rows if r["world"] == world]; out[world] = {}
        base = {r["root"]: r for r in W if r["config"] == "base"}
        for cfg in sorted({r["config"] for r in W}):
            rr = sorted([r for r in W if r["config"] == cfg], key=lambda r: r["root"])
            d = dict(n=len(rr), formed={g: sum(r["formed"][g] for r in rr) for g in GENS},
                     nmse_y_geo_median=float(np.median([r["nmse_y_geo"] for r in rr])) if rr else None,
                     cpu_s_median=float(np.median([r["cpu_s"] for r in rr])) if rr else None,
                     cand_evals_median=float(np.median([r["n_cand_evals"] for r in rr])) if rr else None)
            pair = [(r, base[r["root"]]) for r in rr if r["root"] in base]
            if cfg != "base" and len(pair) >= 5:
                d["nmse_vs_base"] = comp([a["nmse_y_geo"] for a, b in pair], [b["nmse_y_geo"] for a, b in pair])
            out[world][cfg] = d
            print(world, f"{cfg:13s}", d["n"], d["formed"], f"{d['nmse_y_geo_median']:.4f}" if rr else "-",
                  f"cpu {d['cpu_s_median']:.0f}s" if rr else "", fmt(d["nmse_vs_base"]) if "nmse_vs_base" in d else "")
    json.dump(out, open(os.path.join(A, "X20_ANALYSIS.json"), "w"), indent=1)


def x21():
    rows = load("X21"); out = {}
    for world in ("comp8h", "comp8"):
        out[world] = {}
        for ne in (4, 8, 16, 64):
            W = [r for r in rows if r["world"] == world and r["ne"] == ne]
            base = {r["i"]: r for r in W if r["arm"] == "base"}; out[world][str(ne)] = {}
            for arm in ("base", "units", "shuf", "items", "g3", "tailored"):
                rr = sorted([r for r in W if r["arm"] == arm], key=lambda r: r["i"])
                if not rr: continue
                d = dict(n=len(rr), formed={g: sum(r["formed"][g] for r in rr) for g in GENS},
                         nmse=float(np.median([r["nmse_y_geo"] for r in rr])), cpu=float(np.median([r["cpu_s"] for r in rr])),
                         cand0=float(np.median([r["n_candidates_initial"] for r in rr])), evals=float(np.median([r["n_cand_evals"] for r in rr])),
                         unit_used=sum(r["unit_used"] for r in rr), life1_cpu=float(np.median([r["life1_cpu_s"] for r in rr])))
                pair = [(r, base[r["i"]]) for r in rr if r["i"] in base]
                if arm != "base" and len(pair) >= 5:
                    d["nmse_vs_base"] = comp([a["nmse_y_geo"] for a, b in pair], [b["nmse_y_geo"] for a, b in pair])
                    d["cpu_vs_base"] = comp([a["cpu_s"] for a, b in pair], [b["cpu_s"] for a, b in pair])
                out[world][str(ne)][arm] = d
                print(world, ne, f"{arm:9s}", d["formed"], f"nmse {d['nmse']:.4f}", f"cpu {d['cpu']:.0f}s", f"C0 {d['cand0']:.0f}",
                      f"used {d['unit_used']}", fmt(d["nmse_vs_base"]) if "nmse_vs_base" in d else "")
    json.dump(out, open(os.path.join(A, "X21_ANALYSIS.json"), "w"), indent=1)


def x3():
    rows = load("X3"); out = {}
    for world in ("comp8", "comp8h"):
        out[world] = {}
        for k in ("8", "12", "16"):
            P = {r["root"]: r for r in rows if r["world"] == world and r["policy"] == "passive" and k in r["checks"]}
            Q = {r["root"]: r for r in rows if r["world"] == world and r["policy"] == "inquiry" and k in r["checks"]}
            d = {}
            for name, S in (("passive", P), ("inquiry", Q)):
                d[name] = dict(n=len(S), formed={g: sum(r["checks"][k]["formed"][g] for r in S.values()) for g in GENS},
                               nmse=float(np.median([r["checks"][k]["nmse_y_geo"] for r in S.values()])) if S else None)
            pair = [(Q[i], P[i - 0]) for i in Q if i in P]
            if len(pair) >= 5:
                d["inquiry_vs_passive"] = comp([a["checks"][k]["nmse_y_geo"] for a, b in pair], [b["checks"][k]["nmse_y_geo"] for a, b in pair])
            out[world][k] = d
            print(world, k, d["passive"], d["inquiry"], fmt(d["inquiry_vs_passive"]) if "inquiry_vs_passive" in d else "")
    json.dump(out, open(os.path.join(A, "X3_ANALYSIS.json"), "w"), indent=1)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("x20", "x21", "x3"):
        globals()[name]()
