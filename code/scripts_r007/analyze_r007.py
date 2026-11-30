"""R007 analysis: registered experiments -> analysis_r007/R007_ANALYSIS.json (+ digest printed per experiment).
Unit = independent root / lifeline. Comparison = per-unit log ratio, t95 interval (kcloom.common.paired_log_ratio):
ratio < 1 means the first system has the lower error. Prequential metrics are Core-side (recorded before use).
usage: python scripts_r007/analyze_r007.py [EXP ...]   (default: every experiment with results)"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..")]
from kcloom.common import paired_log_ratio

RUNS = os.environ.get("R007_RUNS", os.path.join(HERE, "..", "..", "runs_r007"))
OUT = os.path.join(HERE, "..", "..", "analysis_r007")


def load(exp):
    R = []
    for f in sorted(glob.glob(os.path.join(RUNS, exp, "*.json"))):
        if not f.endswith(".FAILED.json"):
            R.append(json.load(open(f, encoding="utf-8")))
    return R


def plr(x, c):
    r = paired_log_ratio(x, c)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}


# ------------------------------------------------------------------ E1
def e1():
    R = load("E1"); out = {}
    modes = ("fresh", "fresh_adm1", "functional_h1", "functional_h10", "functional_mh", "functional_adapt")
    comps = [("functional_h10", "functional_h1"), ("functional_mh", "functional_h1"), ("functional_adapt", "functional_h1"),
             ("functional_h1", "fresh"), ("functional_h10", "fresh"), ("functional_adapt", "fresh"), ("fresh_adm1", "fresh")]
    for fam in ("pendfam", "polyfam", "permcomm", "permpoly"):
        rs = [r["result"] for r in R if r["job"]["fam"] == fam]
        if not rs:
            continue
        o = {}
        for part, lives in (("reuse", (1, 2, 3)), ("probe", (4,))):
            # prequential: per lifeline mean over lives and episodes of exp(log loss) at each horizon
            for hi, h in enumerate((1, 3, 10)):
                vals = {md: [np.mean([np.exp(np.mean([row[1 + hi] for row in r["lives"][li]["prequential"][md]])) for li in lives
                                      if r["lives"][li]["prequential"][md]]) for r in rs] for md in modes}
                o[f"{part}_preq_h{h}"] = {f"{a}/{b}": plr(vals[a], vals[b]) for a, b in comps}
            for ck in ("5", "20"):
                vals = {md: [np.mean([r["lives"][li]["ck"][ck][md]["mean"] for li in lives if md in r["lives"][li]["ck"].get(ck, {})]) for r in rs] for md in modes}
                o[f"{part}_nmse@{ck}"] = {f"{a}/{b}": plr(vals[a], vals[b]) for a, b in comps}
        lam = {}
        for r in rs:
            for li in (1, 2, 3):
                for h in r["lives"][li]["events"].get("prior", {}).get("rule_hist", []):
                    for rule in ("h1", "h10", "mh", "adapt"):
                        lam.setdefault(rule, []).append(h[rule])
        o["lambda_mean"] = {k: round(float(np.mean(v)), 3) for k, v in lam.items()}
        o["n"] = len(rs); o["wall_mean_s"] = round(float(np.mean([r["wall"] for r in rs])), 1)
        out[fam] = o
    return out


def _m(d, k, field="mean"):
    v = d.get(k)
    return v.get(field) if isinstance(v, dict) and field in v else np.nan


def _cmp(rows, pairs, field="mean"):
    """rows: list of dicts name -> score dict; pairs: (a, b) -> paired log ratio a/b over units."""
    return {f"{a}/{b}": plr([_m(r, a, field) for r in rows], [_m(r, b, field) for r in rows]) for a, b in pairs}


def _gm(v):
    v = np.asarray(v, float); v = v[np.isfinite(v) & (v > 0)]
    return float(np.exp(np.mean(np.log(v)))) if len(v) else None


# ------------------------------------------------------------------ E2a
def e2a():
    R = load("E2A"); out = {}
    pairs = [("kc:support", "kc:mpp"), ("kc:local_win", "kc:mpp"), ("kc:local_win_hard", "kc:mpp"), ("kc:local_step", "kc:mpp"),
             ("kcl:mpp", "kc:mpp"), ("kcl:LOC", "kc:mpp"), ("kc:mpp", "ESN_L"), ("kc:support", "ESN_L"), ("R005_sel", "kc:mpp"),
             ("R005_bma", "kc:mpp"), ("kc:K", "kc:mpp")]
    for w in ("pend", "poly", "hidden"):
        rs = [r["result"] for r in R if r["job"]["world"] == w]
        if not rs:
            continue
        o = {"n": len(rs)}
        for ck in ("20", "40"):
            for ev in ("u", "shift"):
                rows = [{k[: -len(ev) - 1]: v for k, v in r["checkpoints"][ck].items() if k.endswith("_" + ev)} for r in rs]
                o[f"nmse@{ck}_{ev}"] = _cmp(rows, pairs)
                o[f"p90@{ck}_{ev}"] = _cmp(rows, pairs, "p90")
                o[f"gmean@{ck}_{ev}"] = {k: _gm([_m(rw, k) for rw in rows]) for k in sorted({a for p in pairs for a in p})}
        out[w] = o
    return out


# ------------------------------------------------------------------ E2b
E2B_SYS = ("library:inf", "library:mix", "library:hard", "library_fs:inf", "restart:active", "pool1:active", "window10:active",
           "forget:active", "shared_resid:inf", "shared_resid:mix", "branch:inf", "branch:mix", "embed:active", "oracle_ctx")


def e2b():
    R = load("E2B"); out = {}; ref = "library:inf"
    for scen in ("ABA", "ABC", "drift", "rdrift", "partial"):
        for w in ("noncomm", "poly", "pend"):
            rs = [r["result"] for r in R if r["job"]["scen"] == scen and r["job"]["world"] == w]
            if not rs:
                continue
            o = {"n": len(rs)}
            for grp, cks in (("after_change", ("21", "22", "25", "41", "42", "45")), ("stable", ("30", "40", "50", "60"))):
                rows = []
                for r in rs:
                    row = {}
                    for s_ in E2B_SYS:
                        v = [_m(r["checkpoints"].get(c, {}), s_) for c in cks]; v = [x for x in v if np.isfinite(x) and x > 0]
                        row[s_] = dict(mean=float(np.exp(np.mean(np.log(v)))) if v else np.nan)
                    rows.append(row)
                o[grp] = _cmp(rows, [(s_, ref) for s_ in E2B_SYS if s_ != ref])
                o[grp + "_gmean"] = {s_: _gm([_m(rw, s_) for rw in rows]) for s_ in E2B_SYS}
            pq = {s_: _gm([np.mean([x[s_] for x in r["prequential"] if x.get(s_) is not None] or [np.nan]) for r in rs])
                  for s_ in ("library", "library:inf", "pool1", "restart", "window10", "forget", "shared_resid", "shared_resid:inf", "branch", "branch:inf", "embed")}
            o["prequential_gmean"] = pq
            out[f"{scen}_{w}"] = o
    return out


# ------------------------------------------------------------------ E3
POL_A = ("uniform", "info", "hcd_op", "hcd", "kfv_op", "kfv_hcd", "diverse")


def e3():
    R = load("E3"); out = {}
    A = [r for r in R if r["job"]["part"] == "a"]; B = [r for r in R if r["job"]["part"] == "b"]
    pairs = [("kfv_op", "hcd_op"), ("kfv_op", "uniform"), ("kfv_hcd", "hcd"), ("kfv_hcd", "uniform"), ("hcd", "uniform"),
             ("diverse", "uniform"), ("kfv_op", "diverse"), ("info", "uniform"), ("hcd_op", "uniform")]
    getters = (("mpp_u", lambda x: x["models"]["KCon"]["mpp_u"]["mean"]),
               ("mpp_shift", lambda x: x["models"]["KCon"]["mpp_shift"]["mean"]),
               ("later_final_u", lambda x: x["later"]["KCon_final_u"]["mean"]),
               ("later_preq", lambda x: float(np.exp(np.mean([d["mpp"] for d in x["later"]["KCon"] if d["mpp"] is not None])))),
               ("KCy_mpp_u", lambda x: x["models"]["KCy"]["mpp_u"]["mean"]),
               ("interaction_KCon/KCy_u", lambda x: x["models"]["KCon"]["mpp_u"]["mean"] / x["models"]["KCy"]["mpp_u"]["mean"]))
    for w in ("modek", "gate", "pend"):
        by = {}
        for r in A:
            if r["job"]["world"] == w:
                by.setdefault(r["job"]["root"], {})[r["job"]["policy"]] = r["result"]
        roots = sorted(by)
        if not roots:
            continue
        o = {"n_roots": len(roots)}
        for metric, get in getters:
            vals = {}
            for p in POL_A:
                v = []
                for rt in roots:
                    try:
                        v.append(get(by[rt][p]))
                    except Exception:
                        v.append(np.nan)
                vals[p] = v
            o[metric] = {f"{a}/{b}": plr(vals[a], vals[b]) for a, b in pairs}
            o[metric + "_gmean"] = {p: _gm(v) for p, v in vals.items()}
        o["ctrl"] = {p: [by[rt][p]["models"]["KCon"]["ctrl_mpp"] for rt in roots if p in by[rt]][:8] for p in POL_A}
        form = {}
        for p in POL_A:
            X = [by[rt][p]["acquisition"]["formation"] for rt in roots if p in by[rt]]
            fl = [min([a["live_since"] for a in f["admissions"]]) for f in X if f["admissions"]]
            form[p] = dict(n_admitted=float(np.mean([len(f["admissions"]) for f in X])), first_admission=float(np.mean(fl)) if fl else None,
                           alarms=float(np.mean([f["alarms"] for f in X])), modes=[f["modes"][-1] if f["modes"] else None for f in X])
        o["formation"] = form
        if w in ("modek", "gate"):
            o["state_id_acc"] = {p: float(np.mean([by[rt][p]["models"]["KCon"]["state_id"]["acc"] for rt in roots if p in by[rt]])) for p in POL_A}
        out["a_" + w] = o
    for w in ("conserve", "condconserve", "nonconserve"):
        rs = [r for r in B if r["job"]["world"] == w]
        if rs:
            out["b_" + w] = {p: dict(correct=float(np.mean([r["result"]["correct"] for r in rs if r["job"]["policy"] == p])),
                                     false_common=float(np.mean([r["result"]["false_common"] for r in rs if r["job"]["policy"] == p])),
                                     n=int(sum(r["job"]["policy"] == p for r in rs)))
                             for p in ("uniform", "r005_active", "hcd_law", "kfv_joint", "diverse_law")}
    return out


# ------------------------------------------------------------------ E4 / E6 (single lives with lineage)
def _life_summary(rs, key, levels, ref, cks):
    out = {}; by = {}
    for r in rs:
        by.setdefault(r["job"]["root"], {})[r["job"][key]] = r["result"]
    roots = sorted(by)
    for ck in cks:
        vals = {g: [by[rt][g]["checkpoints"][ck]["mean"] if g in by[rt] else np.nan for rt in roots] for g in levels}
        out[f"nmse@{ck}"] = {f"{g}/{ref}": plr(vals[g], vals[ref]) for g in levels if g != ref}
        out[f"nmse@{ck}_gmean"] = {g: _gm(vals[g]) for g in levels}
    vals = {g: [float(np.exp(np.mean([v for _, v in by[rt][g]["prequential"]]))) if g in by[rt] else np.nan for rt in roots] for g in levels}
    out["prequential"] = {f"{g}/{ref}": plr(vals[g], vals[ref]) for g in levels if g != ref}
    out["formation"] = {}
    for g in levels:
        X = [by[rt][g] for rt in roots if g in by[rt]]
        if not X:
            continue
        f = dict(n=len(X), n_admitted=float(np.mean([x["n_admitted"] for x in X])), max_depth=float(np.mean([x["max_depth_admitted"] for x in X])),
                 max_gen=float(np.mean([x["max_gen_admitted"] for x in X])), n_screened=float(np.mean([x["n_screened"] for x in X])),
                 wall_s=float(np.mean([x["wall"] for x in X])),
                 lives_depth_ge3=int(sum(any(y["depth"] >= 3 and y["live_since"] is not None for y in x["lineage"]) for x in X)),
                 lives_gen_ge2=int(sum(any((y["gen"] or 0) >= 2 and y["live_since"] is not None for y in x["lineage"]) for x in X)))
        for name in ("gen1", "gen2", "gen3"):
            hits = [x["formed_EVALUATOR_ONLY"][name] for x in X if name in x.get("formed_EVALUATOR_ONLY", {})]
            if hits:
                fl = [h["first_live"] for h in hits if h.get("first_live") is not None]
                f[name + "_formed"] = int(sum(h["formed"] for h in hits)); f[name + "_first_live_mean"] = float(np.mean(fl)) if fl else None
        out["formation"][g] = f
    return out


def e4():
    R = load("E4"); out = {}
    for w in ("chain", "memsq", "poly"):
        rs = [r for r in R if r["job"]["world"] == w]
        if rs:
            out[w] = _life_summary(rs, "gen", ("enum", "random", "enum_resid", "knowledge", "knowledge_resid", "knowledge_d2"), "knowledge", ("16", "32", "48", "64"))
    return out


def e6():
    R = load("E6"); P = ("all", "none", "half", "wrongbind", "random_deep")
    if not R:
        return {}
    o = _life_summary(R, "parents", P, "all", ("32", "64"))
    o["edges_mean"] = {p: float(np.mean([len(r["result"]["edges"]) for r in R if r["job"]["parents"] == p])) for p in P}
    return o


# ------------------------------------------------------------------ E5
def e5():
    R = load("E5"); out = {}; by = {}
    for r in R:
        by.setdefault(r["job"]["root"], {})[r["job"]["variant"]] = r["result"]
    roots = sorted(by); V = ("fresh", "template", "abstract", "abstract_lineage")
    for part, lives in (("transfer", (1, 2, 3)), ("probe", (4,))):
        o = {}
        for ck in ("16", "48"):
            vals = {v: [float(np.exp(np.mean([np.log(by[rt][v]["lives"][li]["checkpoints"][ck]["mean"]) for li in lives]))) if v in by[rt] else np.nan for rt in roots] for v in V}
            o[f"nmse@{ck}"] = {f"{v}/fresh": plr(vals[v], vals["fresh"]) for v in V if v != "fresh"}
            o[f"nmse@{ck}_gmean"] = {v: _gm(vals[v]) for v in V}
        vals = {v: [float(np.exp(np.mean([np.mean([x for _, x in by[rt][v]["lives"][li]["prequential"]]) for li in lives]))) if v in by[rt] else np.nan for rt in roots] for v in V}
        o["prequential"] = {f"{v}/fresh": plr(vals[v], vals["fresh"]) for v in V if v != "fresh"}
        o["reused_admitted_mean"] = {v: float(np.mean([np.mean([len(by[rt][v]["lives"][li]["reused_admitted"]) for li in lives]) for rt in roots if v in by[rt]])) for v in V}
        o["n_admitted_mean"] = {v: float(np.mean([np.mean([by[rt][v]["lives"][li]["n_admitted"] for li in lives]) for rt in roots if v in by[rt]])) for v in V}
        out[part] = o
    out["n_lifelines"] = len(roots)
    return out


# ------------------------------------------------------------------ E7
def e7():
    R = load("E7"); out = {}; by = {}
    for r in R:
        by.setdefault(r["job"]["root"], {})[r["job"]["variant"]] = r["result"]
    roots = sorted(by); V = ("passive_human", "passive_learned", "kfv_human", "kfv_learned", "diverse_learned")
    pairs = [("kfv_learned", "passive_human"), ("passive_learned", "passive_human"), ("kfv_human", "passive_human"),
             ("kfv_learned", "kfv_human"), ("kfv_learned", "passive_learned"), ("diverse_learned", "passive_learned"), ("kfv_learned", "diverse_learned")]
    for name, get in (("nmse@32", lambda x: x["checkpoints"]["32"]["mean"]), ("nmse@64", lambda x: x["checkpoints"]["64"]["mean"]),
                      ("final_after_later", lambda x: x["final_after_later"]["mean"]), ("later_preq", lambda x: float(np.exp(np.mean(x["later"]))))):
        vals = {v: [get(by[rt][v]) if v in by[rt] else np.nan for rt in roots] for v in V}
        out[name] = {f"{a}/{b}": plr(vals[a], vals[b]) for a, b in pairs}
        out[name + "_gmean"] = {v: _gm(vals[v]) for v in V}
    out["formation"] = {v: dict(max_depth=float(np.mean([by[rt][v]["max_depth_admitted"] for rt in roots if v in by[rt]])),
                                max_gen=float(np.mean([by[rt][v]["max_gen_admitted"] for rt in roots if v in by[rt]])),
                                n_admitted=float(np.mean([len(by[rt][v]["lineage_record"]) for rt in roots if v in by[rt]])),
                                children_admitted=float(np.mean([sum(len(x["hypotheses_from_it"]["admitted"]) for x in by[rt][v]["lineage_record"]) for rt in roots if v in by[rt]])),
                                gen1_formed=int(sum(by[rt][v]["formed_EVALUATOR_ONLY"]["gen1"]["formed"] for rt in roots if v in by[rt])))
                        for v in V if any(v in by[rt] for rt in roots)}
    out["n_roots"] = len(roots)
    return out


# ------------------------------------------------------------------ GC
def gc():
    R = load("GC"); out = {}
    arms = ("KCD_knowledge", "KCD_enum", "KCD_random", "KCD_knowledge_wide", "KCD_enum_wide", "KC_AF_L", "KC_AF", "KC_ledger", "window32", "full_prefix")
    for fam in ("markov", "short", "delay", "integrator", "variable", "impossible"):
        rs = [r["result"] for r in R if r["job"]["family"] == fam]
        if not rs:
            continue
        o = {"n": len(rs)}
        for met in ("risk", "pair_risk"):
            ref = [r["arms"]["learned"][met] for r in rs]
            o[met] = {f"{a}/learned": plr([r["arms"].get(a, {}).get(met, np.nan) for r in rs], ref) for a in arms}
            o[met + "_gmean"] = {a: _gm([r["arms"].get(a, {}).get(met, np.nan) for r in rs]) for a in arms + ("learned",)}
            o[met + "_knowledge/enum"] = plr([r["arms"]["KCD_knowledge"][met] for r in rs], [r["arms"]["KCD_enum"][met] for r in rs])
            o[met + "_knowledge_wide/enum_wide"] = plr([r["arms"]["KCD_knowledge_wide"][met] for r in rs], [r["arms"]["KCD_enum_wide"][met] for r in rs])
        o["depth"] = {a: float(np.mean([r["arms"][a]["max_depth"] for r in rs])) for a in arms if a.startswith("KCD")}
        o["gen"] = {a: float(np.mean([r["arms"][a]["max_gen"] for r in rs])) for a in arms if a.startswith("KCD")}
        o["chosen"] = [r["chosen"] for r in rs]
        out[fam] = o
    return out


EXPS = dict(E1=e1, E2A=e2a, E2B=e2b, E3=e3, E4=e4, E5=e5, E6=e6, E7=e7, GC=gc)


def lineage_records():
    """Knowledge-formation lineage: which experience -> which knowledge -> which hypotheses -> which follow-up
    experience -> which new knowledge. Every admitted tree with generation >= 1 (built on admitted knowledge) from
    E4 / E6 / E7, with its parents' admission times, its birth and admission, and the children built from it."""
    out = {}
    for exp, key in (("E4", "gen"), ("E6", "parents"), ("E7", "variant")):
        rows = []
        for r in load(exp):
            res = r["result"]; lin = res["lineage"]; live = {x["sig"]: x for x in lin if x["live_since"] is not None}
            for x in live.values():
                if (x["gen"] or 0) < 1:
                    continue
                kids = [y for y in lin if x["sig"] in (y["parents"] or [])]
                rows.append(dict(job=r["job"]["id"], arm=r["job"][key], knowledge=x["sig"], gen=x["gen"], depth=x["depth"],
                                 parents=[dict(sig=p, admitted_at=live[p]["live_since"] if p in live else None) for p in (x["parents"] or [])],
                                 born=x["born"], admitted=x["live_since"], state=x["state"], screen_gain=x["screen_gain"],
                                 children_born=[(y["sig"], y["born"]) for y in kids],
                                 children_admitted=[(y["sig"], y["live_since"]) for y in kids if y["live_since"] is not None],
                                 experience=(next((z["experience_before"] for z in res.get("lineage_record", []) if z["knowledge"] == x["sig"]), None)),
                                 follow_up=(next((z["experience_after"] for z in res.get("lineage_record", []) if z["knowledge"] == x["sig"]), None))))
        out[exp] = dict(n_records=len(rows), max_gen=max([x["gen"] for x in rows] or [0]), records=rows)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    P = os.path.join(OUT, "R007_ANALYSIS.json")
    A = json.load(open(P, encoding="utf-8")) if os.path.exists(P) else {}
    for exp in [e for e in (sys.argv[1:] or list(EXPS)) if e in EXPS]:
        if glob.glob(os.path.join(RUNS, exp, "*.json")):
            A[exp] = EXPS[exp](); print(exp, "analysed")
    json.dump(A, open(P, "w", encoding="utf-8"), indent=1, default=float)
    if not sys.argv[1:] or "LINEAGE" in sys.argv[1:]:
        json.dump(lineage_records(), open(os.path.join(OUT, "R007_LINEAGE_RECORDS.json"), "w", encoding="utf-8"), indent=1, default=float)
        print("lineage written")


if __name__ == "__main__":
    main()
