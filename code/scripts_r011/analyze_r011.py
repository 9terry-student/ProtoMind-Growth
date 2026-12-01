"""R011 analysis: tables and contrasts from runs_r011 (reads metrics only). python scripts_r011/analyze_r011.py OUT_DIR"""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common11 import verdict, geo
RUNS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "runs_r011")
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)


def load(exp):
    out = []
    for f in glob.glob(os.path.join(RUNS, exp, "*.json")):
        if any(s in f for s in (".FAILED", ".SOFTCAP", ".KILLED")):
            continue
        out.append(json.load(open(f, encoding="utf-8")))
    return out


def contrast(rows, key_unit, val, a, b):
    """per-unit log ratio val(a)/val(b) over units present in both."""
    A = {key_unit(r): val(r) for r in rows if r["arm"] == a}; Bv = {key_unit(r): val(r) for r in rows if r["arm"] == b}
    u = sorted(set(A) & set(Bv))
    if len(u) < 2:
        return None
    return verdict([np.log(A[k] / Bv[k]) for k in u])


res = {}
# ---------------- AB
ab = load("ab") + load("abx")
if ab:
    T = {}
    for w in ("lw", "sw"):
        for ne in (16, 32):
            rows = [r for r in ab if r["world"] == w and r["ne"] == ne]
            if not rows:
                continue
            arms = sorted({r["arm"] for r in rows})
            tab = {a: dict(n=sum(1 for r in rows if r["arm"] == a), nmse_y_geo=geo(r["nmse_y_geo"] for r in rows if r["arm"] == a),
                           cpu_med=float(np.median([r["cpu_s"] for r in rows if r["arm"] == a]))) for a in arms}
            for a in arms:
                fs = [r["formation"] for r in rows if r["arm"] == a and r.get("formation")]
                if fs:
                    tab[a]["formation"] = {h: f"{sum(f[h]['formed'] for f in fs)}/{len(fs)}" for h in fs[0]}
                ls = [r["lineage"] for r in rows if r["arm"] == a and r.get("lineage")]
                if ls:
                    tab[a]["lineage"] = {k: float(np.mean([l[k] for l in ls])) for k in ls[0]}
            con = {}
            for a, b in [("rkl1", "rkl0"), ("rkl1", "fixed"), ("rkl1", "rand"), ("rkl1", "nosel"), ("rkl1", "mix"), ("rkl1", "direct"),
                         ("fixed", "rkl0"), ("mix", "rkl0"), ("rkl0", "direct")]:
                v = contrast(rows, lambda r: r["root"], lambda r: r["nmse_y_geo"], a, b)
                if v:
                    con[f"{a}/{b}"] = v
            T[f"{w}_ne{ne}"] = dict(arms=tab, contrasts=con)
    res["AB"] = T
# ---------------- OM
om = load("om")
if om:
    fams = ("markov", "short", "delay", "integrator", "variable", "impossible")
    arms = sorted({a for r in om for a in r["arms"]})
    T = {}
    for f in fams:
        rows = [r for r in om if r["family"] == f]
        if not rows:
            continue
        tab = {a: dict(risk=geo(r["arms"][a]["risk"] for r in rows), pair_risk=geo(r["arms"][a]["pair_risk"] for r in rows)) for a in arms}
        flat = [dict(arm=a, root=r["root"], risk=r["arms"][a]["risk"]) for r in rows for a in arms]
        con = {}
        for a, b in [("rkl0m", "rkl0"), ("rkl0mk1", "rkl0m"), ("rkl1", "rkl0m"), ("rkl1", "tt"), ("rkl1", "compact"), ("rkl1", "rkl1_nob"),
                     ("rkl1", "rkl1_nosel"), ("rkl1_mix", "rkl1"), ("rkl1", "rkl0")]:
            v = contrast(flat, lambda r: r["root"], lambda r: r["risk"], a, b)
            if v:
                con[f"{a}/{b}"] = v
        adm = {a: int(sum(1 for r in rows for e in r["arms"][a].get("events", []) if e.get("outcome") in ("latent", "distilled")))
               for a in arms if a.startswith("rkl")}
        T[f] = dict(arms=tab, contrasts=con, representation_admissions=adm, n=len(rows),
                    rkl1_structures=[r["arms"]["rkl1"]["structures"] for r in rows][:8])
    res["OM"] = T
# ---------------- E
E = load("e")
if E:
    T = {}
    for kind in ("same", "changed"):
        rows = [r for r in E if r["kind"] == kind]
        if not rows:
            continue
        val = lambda r: geo(l["nmse_y_geo"] for l in r["lives"][1:])
        cpu = lambda r: r["lives"][-1]["cum_cpu"]
        arms = sorted({r["arm"] for r in rows})
        tab = {a: dict(n=sum(1 for r in rows if r["arm"] == a), lives13_nmse_y=geo(val(r) for r in rows if r["arm"] == a),
                       life0=geo(r["lives"][0]["nmse_y_geo"] for r in rows if r["arm"] == a),
                       cum_cpu_med=float(np.median([cpu(r) for r in rows if r["arm"] == a])),
                       carried_used_frac=float(np.mean([len(l["used_carried"]) / max(len(l["carried"]), 1) for r in rows if r["arm"] == a for l in r["lives"][1:]] or [0])),
                       lives_using_carried=f"{sum(1 for r in rows if r['arm'] == a for l in r['lives'][1:] if l['used_carried'])}/{sum(1 for r in rows if r['arm'] == a for l in r['lives'][1:])}")
               for a in arms}
        for a in arms:
            fs = [l["formation"] for r in rows if r["arm"] == a for l in r["lives"][1:] if l["world"] == "lw"]
            if fs:
                tab[a]["formation_lw_lives13"] = {h: f"{sum(f[h]['formed'] for f in fs)}/{len(fs)}" for h in fs[0]}
        con = {}
        for a, b in [("carry", "fresh"), ("carry_uni", "fresh"), ("rand", "fresh"), ("carry", "carry_uni"), ("carry", "rand")]:
            v = contrast(rows, lambda r: r["chain"], val, a, b)
            if v:
                con[f"{a}/{b}"] = v
            v = contrast(rows, lambda r: r["chain"], cpu, a, b)
            if v:
                con[f"cpu {a}/{b}"] = v
        per_life = {}
        for l in range(1, 3):
            v = contrast(rows, lambda r: r["chain"], lambda r, l=l: r["lives"][l]["nmse_y_geo"], "carry", "fresh")
            if v:
                per_life[f"life{l} carry/fresh"] = v
        T[kind] = dict(arms=tab, contrasts=con, per_life=per_life)
    res["E"] = T
json.dump(res, open(os.path.join(OUT, "R011_ANALYSIS.json"), "w"), indent=1, default=float)
print("written", list(res))
