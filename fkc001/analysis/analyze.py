"""Deterministic analysis of FKC-001 runs -> fkc001/results/{analysis.json,TABLES.md}.
Unit = independent seed run.  95% t-intervals.  Labels follow the pre-registration."""
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats as sst

from fkc001.experiments.common import ALIAS
from fkc001.experiments.runner import RUNS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
HELD = {2: [6, 7], 3: [4]}


def load(exp):
    res, fails = {}, []
    for p in sorted(glob.glob(os.path.join(RUNS, exp, "*.json"))):
        name = os.path.basename(p)[:-5]
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if name.endswith(".FAILED"):
            fails.append(dict(id=name, error=d["error"][-600:]))
        else:
            res[name] = d
    return res, fails


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean()) if n else None
    if n < 2:
        return dict(n=n, mean=m, lo=None, hi=None)
    sd = float(x.std(ddof=1))
    h = float(sst.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return dict(n=n, mean=m, sd=sd, lo=m - h, hi=m + h)


def label(c, direction):
    """direction: -1 predicted decrease, +1 increase, 0 none (two-sided)."""
    if c["n"] < 2:
        return "UNRESOLVED"
    if c["sd"] == 0 and c["mean"] == 0:
        return "IDENTICAL"
    if c["lo"] > 0:
        side = 1
    elif c["hi"] < 0:
        side = -1
    else:
        return "UNRESOLVED"
    if direction == 0:
        return "DIFF_UP" if side > 0 else "DIFF_DOWN"
    return "SUPPORT" if side == direction else "CONTRARY"


def overall(labels, n_inst):
    if n_inst == 0:
        return "NO_DATA"
    s = sum(1 for v in labels.values() if v == "SUPPORT")
    c = sum(1 for v in labels.values() if v == "CONTRARY")
    if s >= 0.75 * n_inst:
        return "SUPPORT"
    if s > 0:
        return "PARTIAL"
    if c > 0:
        return "NOT_SUPPORTED"
    return "UNRESOLVED"


def k_of(world):
    return 3 if world.startswith(("T3_", "R3_")) else 2


def metrics(run):
    """Metrics of the final (frac=1.0) evaluation of a develop() result."""
    ev = [e for e in run["evals"] if e["frac"] == 1.0][0]
    s = run["summary"]
    k = k_of(ev["world"])
    pcs = {int(m): c["PC"] for m, c in ev["canon"].items()}
    rho = {int(m): c["rho"] for m, c in ev["canon"].items()}
    st = s["stats"]
    out = dict(
        laws_false=ev["soundness"]["laws_false"], concepts_false=ev["soundness"]["concept_tables_false"],
        n_laws=ev["n_laws"], n_axioms=ev["n_axioms"], n_axioms_nondef=ev["n_axioms_nondef"],
        n_concepts=ev["n_concepts"], concept_names=ev["concept_names"],
        PC=pcs, rho=rho,
        PC_grid=float(np.mean([v for v in pcs.values() if v is not None])),
        PC_held=float(np.mean([pcs[m] for m in HELD[k] if pcs.get(m) is not None])),
        rho_held=float(np.mean([rho[m] for m in HELD[k]])),
        certified=sorted(ev["certified_levels"]), n_cert=len(ev["certified_levels"]),
        p0=ev["p0_cert_canonical"],
        false_cert=[m for m in ev["certified_levels"] if pcs.get(m) not in (None, 1.0)],
        states={int(m): L["state"] for m, L in s["levels"].items()},
        max_level=max(int(m) for m in s["levels"]) if s["levels"] else 0,
        saturated_t=s["saturated_t"], t=s["t"],
        gaps=st.get("gaps", 0), unclosed=st.get("unclosed_gaps", 0), demoted=st.get("axioms_demoted", 0),
        eg_calls=st.get("eg_calls", 0), eg_proved=st.get("eg_proved", 0),
        unrepresentable=st.get("unrepresentable_laws", 0),
        schema_laws=sum(v for kk, v in st.items() if kk.endswith("_schema")),
        lemmas=sum(v for kk, v in st.items() if kk.startswith("lemma_")),
        gen_accept=st.get("gen_accept", 0), gen_refuted=st.get("gen_refuted", 0),
        tstat=s.get("tstat", {}),
    )
    out["gaps_per_axiom"] = out["gaps"] / max(out["n_axioms_nondef"], 1)
    out["basis_nf"] = ev.get("basis_nf")
    out["basis_ded"] = ev.get("basis_deductive")
    out["cap"] = ev.get("capability_m3")
    return out


# ------------------------------------------------------------------ E1
def analyze_e1():
    res, fails = load("e1")
    per = defaultdict(list)
    for name, r in res.items():
        per[r["job"]["world"]].append(metrics(r))
    rows = {}
    for w, ms in per.items():
        rows[w] = dict(
            n=len(ms), laws_false=sum(m["laws_false"] + m["concepts_false"] for m in ms),
            n_cert=[m["n_cert"] for m in ms], max_level=[m["max_level"] for m in ms],
            all_cert=[m["n_cert"] == m["max_level"] for m in ms],
            axioms_nondef=[m["n_axioms_nondef"] for m in ms], n_laws=[m["n_laws"] for m in ms],
            lemmas=[m["lemmas"] for m in ms], demoted=[m["demoted"] for m in ms],
            gaps_per_axiom=[round(m["gaps_per_axiom"], 2) for m in ms],
            PC=ci([m["PC_grid"] for m in ms]), PC_held=ci([m["PC_held"] for m in ms]),
            rho_held=ci([m["rho_held"] for m in ms]),
            PC_by_m={mm: [m["PC"][mm] for m in ms] for mm in ms[0]["PC"]},
            saturated_t=[m["saturated_t"] for m in ms], false_cert=[m["false_cert"] for m in ms],
            states=[m["states"] for m in ms], concepts=[m["concept_names"] for m in ms],
            schema_laws=[m["schema_laws"] for m in ms],
            eg_proved_frac=[round(m["eg_proved"] / max(m["eg_calls"], 1), 3) for m in ms],
            basis_nf=[m["basis_nf"] for m in ms], basis_ded=[m["basis_ded"] for m in ms],
            cap=[m["cap"] for m in ms], tstat=[m["tstat"] for m in ms])
    return rows, fails


# ------------------------------------------------------------------ E2
PRED = {"NO_GEN": [("PC_held", -1)], "NO_EGRAPH": [("n_axioms_nondef", +1)],
        "NONNEG": [("PC_grid", -1), ("n_cert", -1)], "FIXED_CURR": [("PC_grid", -1)],
        "NO_CONCEPT": [("PC_grid", 0)], "NO_SCHEMA": [("PC_grid", 0), ("n_axioms_nondef", 0)],
        "NO_INHERIT": [("PC_grid", 0)]}
E2_METRICS = ["PC_grid", "PC_held", "n_axioms_nondef", "n_cert", "n_laws", "gaps"]


def analyze_e2():
    res, fails = load("e2")
    tab = defaultdict(dict)   # (world, cond) -> seed -> metrics
    for name, r in res.items():
        j = r["job"]
        tab[(j["world"], j["cond"])][j["seed"]] = metrics(r)
    worlds = sorted({w for w, _ in tab})
    conds = sorted({c for _, c in tab})
    raw = {f"{w}|{c}": {mt: ci([m[mt] for m in tab[(w, c)].values()]) for mt in E2_METRICS}
           for (w, c) in tab}
    contrasts = {}
    for c in conds:
        if c == "FULL":
            continue
        for mt, d in PRED.get(c, []) + [(x, 0) for x in E2_METRICS if x not in dict(PRED.get(c, []))]:
            per_w = {}
            labs = {}
            for w in worlds:
                full, cond = tab.get((w, "FULL"), {}), tab.get((w, c), {})
                seeds = sorted(set(full) & set(cond))
                diffs = [cond[s][mt] - full[s][mt] for s in seeds]
                cc = ci(diffs)
                cc["label"] = label(cc, d)
                per_w[w] = cc
                labs[w] = cc["label"]
            contrasts[f"{c}:{mt}"] = dict(direction=d, per_world=per_w,
                                          overall=overall(labs, len(worlds)) if d != 0 else None,
                                          predicted=mt in dict(PRED.get(c, [])))
    return dict(raw=raw, contrasts=contrasts, false_cert=sum(len(m["false_cert"]) for v in tab.values()
                                                             for m in v.values()),
                laws_false=sum(m["laws_false"] + m["concepts_false"] for v in tab.values() for m in v.values()),
                n_runs=len(res)), fails


# ------------------------------------------------------------------ E3
def analyze_e3():
    res, fails = load("e3")
    tab = defaultdict(dict)   # world -> (state, sidx) -> row
    for name, r in res.items():
        j = r["job"]
        tr = r["probe"]["trace"]
        terms = tr[-1][1] if tr else 0
        gaps = sum(x[2] for x in tr)
        lev = r["probe"]["level"]
        row = dict(PC_before=r["before"]["PC"], PC_after=r["after"]["PC"], rho_after=r["after"]["rho"],
                   gaps=gaps, terms=terms, gap_rate=gaps / max(terms, 1),
                   laws_added=sum(x[3] for x in tr), certified=lev["certified"],
                   t_cert=tr[-1][0] if lev["certified"] else j["budget"], state=lev["state"],
                   axioms_before=r["axioms_before"], axioms_after=r["probe"]["axioms"],
                   laws_false=r["soundness"]["laws_false"])
        tab[j["world"]][(str(j["state"]), j["e1_seed_idx"])] = row
    out = {}
    for w, d in tab.items():
        states = sorted({s for s, _ in d}, key=lambda x: -1 if x == "cold" else float(x))
        summ = {}
        for s in states:
            rows = [v for (ss, _), v in d.items() if ss == s]
            summ[s] = {mt: ci([r[mt] for r in rows]) for mt in
                       ("PC_before", "PC_after", "gap_rate", "laws_added", "t_cert", "axioms_after")}
            summ[s]["certified"] = sum(r["certified"] for r in rows)
            summ[s]["laws_false"] = sum(r["laws_false"] for r in rows)
        con = {}
        for mt, dr in (("PC_after", +1), ("gap_rate", -1), ("t_cert", -1)):
            diffs = [d[("1.0", i)][mt] - d[("cold", i)][mt] for i in range(3)
                     if ("1.0", i) in d and ("cold", i) in d]
            cc = ci(diffs)
            cc["label"] = label(cc, dr)
            con[mt] = cc
        out[w] = dict(states=summ, warm_minus_cold=con)
    ov = {mt: overall({w: out[w]["warm_minus_cold"][mt]["label"] for w in out}, len(out))
          for mt in ("PC_after", "gap_rate", "t_cert")}
    return dict(per_world=out, overall=ov), fails


# ------------------------------------------------------------------ E4
def analyze_e4():
    res, fails = load("e4")
    tab = defaultdict(list)
    for name, r in res.items():
        j = r["job"]
        m = metrics(r)
        tab[(j["world"], str(j["law_vmax"]))].append(dict(
            n_cert=m["n_cert"], certified=m["certified"], max_level=m["max_level"],
            states=m["states"], unrep=m["unrepresentable"], PC_grid=m["PC_grid"],
            false_cert=m["false_cert"], laws_false=m["laws_false"], saturated_t=m["saturated_t"]))
    out = {f"{w}|{lv}": v for (w, lv), v in tab.items()}
    lv2 = [x for (w, lv), v in tab.items() if lv == "2" for x in v]
    lvn = [x for (w, lv), v in tab.items() if lv == "None" for x in v]
    if not lv2 or not lvn:
        return dict(cells=out, h8="NO_DATA"), fails
    h8 = dict(
        lv2_never_cert_ge3=all(all(c < 3 for c in x["certified"]) for x in lv2),
        lv2_reports_limit=all(any(s == "REPRESENTATION_LIMITED" for s in x["states"].values()) or x["unrep"] > 0
                              for x in lv2),
        lv2_reports_REPRESENTATION_LIMITED_state=sum(any(s == "REPRESENTATION_LIMITED" for s in x["states"].values())
                                                     for x in lv2),
        lvNone_cert_all=sum(x["n_cert"] == x["max_level"] for x in lvn), n_lv2=len(lv2), n_lvNone=len(lvn),
        false_cert=sum(len(x["false_cert"]) for x in lv2 + lvn))
    return dict(cells=out, h8=h8), fails


def main():
    os.makedirs(OUT, exist_ok=True)
    allres = {}
    for name, fn in (("e1", analyze_e1), ("e2", analyze_e2), ("e3", analyze_e3), ("e4", analyze_e4)):
        try:
            r, f = fn()
            allres[name] = dict(result=r, failures=f)
        except Exception as e:  # keep partial analyses
            import traceback
            allres[name] = dict(error=traceback.format_exc()[-1500:])
    with open(os.path.join(OUT, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(allres, f, indent=1, default=str)
    print("wrote", os.path.join(OUT, "analysis.json"))


if __name__ == "__main__":
    main()
