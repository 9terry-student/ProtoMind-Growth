"""R008 analysis: registered experiments -> analysis_r008/R008_ANALYSIS.json.
Unit = independent root / lifeline. Comparison = per-unit log ratio with t95 interval (kcloom.common.paired_log_ratio):
ratio < 1 means the first system has the lower error. usage: python scripts_r008/analyze_r008.py [EXP ...]"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..")]
from kcloom.common import paired_log_ratio
from scipy.stats import spearmanr

RUNS = os.environ.get("R008_RUNS", os.path.join(HERE, "..", "..", "runs_r008"))
OUT = os.path.join(HERE, "..", "..", "analysis_r008")


def load(exp):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(RUNS, exp, "*.json"))) if not f.endswith(".FAILED.json")]


def plr(x, c):
    x, c = np.asarray(x, float), np.asarray(c, float); k = np.isfinite(x) & np.isfinite(c) & (x > 0) & (c > 0)
    if k.sum() < 2:
        return dict(n=int(k.sum()), verdict="UNRESOLVED")
    r = paired_log_ratio(x[k], c[k])
    return {a: (round(v, 4) if isinstance(v, float) else v) for a, v in r.items()}


def gm(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x) and x > 0], float)
    return float(np.exp(np.mean(np.log(v)))) if len(v) else None


def ck(r, n, key="mean"):
    c = r.get("checkpoints", {}).get(str(n)) or r.get("checkpoints", {}).get(n)
    return None if c is None else c.get(key)


def preq_late(r, lo=33):
    v = [x for n, x in r.get("prequential", []) if n >= lo]
    return float(np.exp(np.mean(v))) if v else None


def later(r):
    v = [x for x in r.get("later", []) if x is not None]
    return float(np.exp(np.mean(v))) if v else None


def form(rs, key="formed_EVALUATOR_ONLY"):
    out = {}
    names = sorted({k for r in rs for k in (r.get(key) or {})})
    for k in names:
        f = [r[key][k] for r in rs if k in (r.get(key) or {})]
        fl = [x.get("first_live") for x in f if x.get("formed")]
        out[k] = dict(formed=f"{sum(1 for x in f if x.get('formed'))}/{len(f)}", first_live_mean=float(np.mean(fl)) if fl else None)
    return out


METRICS = dict(nmse32=lambda r: ck(r, 32), nmse64=lambda r: ck(r, 64), preq_late=preq_late)


def compare(table, pairs, metrics):
    """table: dict arm -> dict unit -> result."""
    out = {}
    for a, b in pairs:
        if a not in table or b not in table:
            continue
        units = sorted(set(table[a]) & set(table[b])); o = {}
        for mn, f in metrics.items():
            o[mn] = plr([f(table[a][u]) for u in units], [f(table[b][u]) for u in units])
        out[f"{a}/{b}"] = o
    return out


# ------------------------------------------------------------------ E1
def e1():
    R = load("E1"); D = load("E1D"); T = {}
    own = dict(Dkn="kn", Dleaf="leaf", Dg="g")
    for x in R:
        j = x["job"]; T.setdefault(f"{j['src']}:{j['cons']}", {})[j["root"]] = x["result"]
    for x in D:
        j = x["job"]; T.setdefault(f"{j['driver']}:{own[j['driver']]}", {})[j["root"]] = x["result"]
    M = dict(nmse64=lambda r: ck(r, 64), final=lambda r: r["final_after_later"]["mean"], final_alt=lambda r: r["final_alt"]["mean"], later_preq=later)
    pairs = []
    for c in ("leaf", "kn", "g"):
        pairs += [(f"{d}:{c}", f"P:{c}") for d in ("Dkn", "Dleaf", "Dg")]
    for s in ("P", "Dkn", "Dleaf", "Dg"):
        pairs += [(f"{s}:kn", f"{s}:leaf"), (f"{s}:g", f"{s}:leaf"), (f"{s}:g", f"{s}:kn")]
    pairs += [("Dkn:kn", "Dleaf:kn"), ("Dkn:kn", "Dg:kn"), ("Dg:g", "Dkn:g"), ("Dg:g", "Dleaf:g"), ("Dleaf:leaf", "Dkn:leaf"), ("replayDkn:kn", "Dkn:kn"), ("replayDkn:kn", "P:kn")]
    out = dict(comparisons=compare(T, pairs, M), cells={k: dict(n=len(v), nmse64_gmean=gm([ck(r, 64) for r in v.values()]), final_gmean=gm([r["final_after_later"]["mean"] for r in v.values()]),
                                                               formed=form(list(v.values())), functional=form(list(v.values()), "functional_EVALUATOR_ONLY"),
                                                               max_gen=float(np.mean([r["max_gen_admitted"] for r in v.values()])), cpu=float(np.mean([r["cpu"] for r in v.values()])))
                                                       for k, v in sorted(T.items())})
    return out


# ------------------------------------------------------------------ E2
def e2():
    R = load("E2"); out = {}
    for w in ("comp8", "comp8h"):
        T = {}
        for x in R:
            j = x["job"]
            if j["world"] == w:
                T.setdefault(f"{j['gen']}:{j['ctrl']}", {})[j["root"]] = x["result"]
        ref = "kfunc_gkc:normal"
        pairs = [(k, ref) for k in T if k != ref] + [("kfunc_gkc:normal", "enum_resid:normal"), ("kfunc:normal", "enum_resid:normal"),
                                                      ("knowledge:normal", "enum_resid:normal"), ("beam:normal", "enum_resid:normal"),
                                                      ("kfunc_shadow:normal", "kfunc:normal"), ("kfunc_cpred:normal", "kfunc:normal")]
        out[w] = dict(comparisons=compare(T, pairs, METRICS),
                      arms={k: dict(n=len(v), nmse64_gmean=gm([ck(r, 64) for r in v.values()]), formed=form(list(v.values())),
                                    functional=form(list(v.values()), "functional_EVALUATOR_ONLY"),
                                    n_admitted=float(np.mean([r["n_admitted"] for r in v.values()])), max_depth=float(np.mean([r["max_depth_admitted"] for r in v.values()])),
                                    max_gen=float(np.mean([r["max_gen_admitted"] for r in v.values()])), cpu=float(np.mean([r["cpu"] for r in v.values()])))
                            for k, v in sorted(T.items())})
    return out


# ------------------------------------------------------------------ E3
def e3():
    R = load("E3"); out = {}
    for w in ("comp8", "comp8h", "all"):
        items = [it for x in R if w == "all" or x["job"]["world"] == w for it in x["result"]["items"]]
        if len(items) < 4:
            continue
        o = dict(n_items=len(items), n_lives=sum(1 for x in R if w == "all" or x["job"]["world"] == w))
        for tgt in ("C_gen_true", "C_gen_preq"):
            y = np.array([it[tgt] for it in items], float)
            for pred in ("C_pred_t0", "GKC_t0", "rate_t0", "GKC_64_base", "Cg_64_base", "C_pred_64_base"):
                xv = np.array([np.nan if it.get(pred) is None else it[pred] for it in items], float); k = np.isfinite(xv) & np.isfinite(y)
                if k.sum() >= 4 and np.std(xv[k]) > 0:
                    rho, p = spearmanr(xv[k], y[k]); o[f"spearman({pred},{tgt})"] = dict(rho=round(float(rho), 3), p=round(float(p), 4), n=int(k.sum()))
            o[f"{tgt}_mean"] = float(np.mean(y)); o[f"{tgt}_positive"] = f"{int((y > 0.02).sum())}/{len(y)}"
        cp = np.array([it["C_pred_t0"] or 0 for it in items]); cg = np.array([it["C_gen_true"] for it in items])
        o["low_pred_high_gen"] = [dict(sig=it["sig"], C_pred=it["C_pred_t0"], C_gen=round(it["C_gen_true"], 4), role=it["role_EVALUATOR_ONLY"])
                                  for it in items if (it["C_pred_t0"] or 0) <= np.median(cp) and it["C_gen_true"] > 0.05]
        o["high_pred_low_gen"] = [dict(sig=it["sig"], C_pred=it["C_pred_t0"], C_gen=round(it["C_gen_true"], 4), role=it["role_EVALUATOR_ONLY"])
                                  for it in items if (it["C_pred_t0"] or 0) > np.median(cp) and it["C_gen_true"] <= 0.0]
        roles = {}
        for it in items:
            for rl in (it["role_EVALUATOR_ONLY"] or ["none"]):
                roles.setdefault(rl, []).append(it["C_gen_true"])
        o["C_gen_by_role"] = {k: dict(n=len(v), mean=round(float(np.mean(v)), 4)) for k, v in roles.items()}
        xs = [x["result"]["runs"] for x in R if w == "all" or x["job"]["world"] == w]
        o["remove_all_vs_base"] = plr([r["all"]["nmse64"]["mean"] for r in xs], [r["base"]["nmse64"]["mean"] for r in xs])
        out[w] = o
    return out


# ------------------------------------------------------------------ E4
def e4():
    R = load("E4"); out = {}
    A = [x for x in R if x["job"]["part"] == "a"]
    M = dict(u=lambda r: r["models"]["mpp_u"]["mean"], shift=lambda r: r["models"]["mpp_shift"]["mean"], final_u=lambda r: r["models"]["final_u"]["mean"],
             later=lambda r: float(np.exp(np.mean([v for v in r["later"] if v is not None]))) if any(v is not None for v in r["later"]) else None)
    for w in ("modek", "gate"):
        T = {}
        for x in A:
            if x["job"]["world"] == w:
                T.setdefault(x["job"]["policy"], {})[x["job"]["root"]] = x["result"]
        pairs = [(p, "uniform") for p in T if p != "uniform"] + [(p, "kfv_op") for p in T if p not in ("kfv_op", "uniform")]
        out[f"a_{w}"] = dict(comparisons=compare(T, pairs, M),
                             state_id={p: float(np.mean([r["models"]["state_id"]["acc"] for r in v.values() if r["models"].get("state_id")])) for p, v in T.items()},
                             adapt_uniform_eps=[r.get("n_uniform_eps") for r in T.get("kfv_adapt", {}).values()])
    B = [x for x in R if x["job"]["part"] == "b"]
    if B:
        T = {}
        for x in B:
            T.setdefault(x["job"]["policy"], {})[x["job"]["root"]] = x["result"]
        models = ("K2_meta", "K2_init", "EM2", "POLY")
        def mm(m, key="mse"):
            return lambda r: float(np.mean([l[m][key] for l in r["laws"] if m in l])) if any(m in l for l in r["laws"]) else None
        o = {}
        for pol, v in T.items():
            o[pol] = {m: dict(mse=gm([mm(m)(r) for r in v.values()]), ll=float(np.mean([mm(m, "ll")(r) for r in v.values() if mm(m, "ll")(r) is not None])) if any(mm(m, "ll")(r) is not None for r in v.values()) else None,
                              z_corr=float(np.mean([mm(m, "z_corr")(r) for r in v.values() if m != "POLY" and mm(m, "z_corr")(r) is not None])) if m != "POLY" else None) for m in models}
            for a, b in (("K2_meta", "EM2"), ("K2_init", "EM2"), ("K2_meta", "K2_init"), ("K2_meta", "POLY"), ("EM2", "POLY")):
                us = sorted(v); o[pol][f"{a}/{b}"] = plr([mm(a)(v[u]) for u in us], [mm(b)(v[u]) for u in us])
        for p in T:
            if p != "uniform":
                us = sorted(set(T[p]) & set(T["uniform"]))
                for m in models:
                    o[f"{p}/uniform:{m}"] = plr([mm(m)(T[p][u]) for u in us], [mm(m)(T["uniform"][u]) for u in us])
        out["b_w2"] = o
    Mt = load("E4M")
    if Mt:
        r = Mt[0]["result"]; out["meta_training"] = dict(steps=r["steps"], init_val=r["init_val"], best_val=r["best_val"], cpu=r["cpu"], log_tail=r["log"][-3:])
    return out


# ------------------------------------------------------------------ E5
def e5():
    R = load("E5"); out = {}
    for fam in ("markov", "short", "delay", "integrator", "variable", "impossible"):
        rs = {x["job"]["root"]: x["result"]["arms"] for x in R if x["job"]["family"] == fam}
        if not rs:
            continue
        arms = sorted(next(iter(rs.values())).keys()); us = sorted(rs); o = dict(risk_gmean={a: gm([rs[u][a]["risk"] for u in us]) for a in arms})
        for k in ("risk", "pair_risk"):
            for a, b in [(a, "learned") for a in arms if a.startswith(("TT_", "TK_")) or a in ("history_gru", "full_prefix", "kernel")] + \
                        [("TT_temporal_knowledge", "TT_r7_knowledge"), ("TT_temporal_enum", "TT_r7_enum"),
                         ("TT_temporal_knowledge", "TT_temporal_enum"), ("TT_r7_knowledge", "TT_r7_enum"), ("TT_temporal_knowledge", "TK_direct")]:
                o[f"{k}:{a}/{b}"] = plr([rs[u][a][k] for u in us], [rs[u][b][k] for u in us])
        o["selected_examples"] = {a: [s["sig"] for s in rs[us[0]][a].get("selected", [])] for a in arms if a.startswith("TT_temporal")}
        o["max_gen"] = {a: float(np.mean([rs[u][a].get("max_gen", 0) for u in us])) for a in arms if a.startswith("TT_")}
        out[fam] = o
    return out


# ------------------------------------------------------------------ E6
def e6():
    R = load("E6"); T = {}
    for x in R:
        T.setdefault(x["job"]["variant"], {})[x["job"]["root"]] = x["result"]["lives"]
    out = {}
    for li, name in enumerate(("base", "perm+rename", "perm+rename+timescale", "perm+rename+partial", "probe")):
        Tl = {v: {u: L[li] for u, L in d.items() if len(L) > li} for v, d in T.items()}
        M = dict(nmse16=lambda r: ck(r, 16), nmse48=lambda r: ck(r, 48), preq=lambda r: preq_late(r, 1))
        out[name] = dict(comparisons=compare(Tl, [(v, "fresh") for v in Tl if v != "fresh"] + [("schema_mod", "schema"), ("schema_gkc", "schema")], M),
                         formed={v: form(list(d.values())) for v, d in Tl.items()},
                         reused={v: float(np.mean([len(r["reused_admitted"]) for r in d.values()])) for v, d in Tl.items()})
    return out


# ------------------------------------------------------------------ E7
def e7():
    R = load("E7"); out = {}
    AFTER = dict(ABA=(21, 22, 25, 41, 42, 45), ABC=(21, 22, 25, 41, 42, 45), partial=(21, 22, 25, 41, 42, 45), drift=(20, 30, 40, 50, 60),
                 rdrift=(20, 30, 40, 50, 60), mixed=(16, 17, 20, 40, 50, 60))
    for s in AFTER:
        for w in ("noncomm", "poly"):
            rs = {x["job"]["root"]: x["result"] for x in R if x["job"]["scen"] == s and x["job"]["world"] == w}
            if not rs:
                continue
            def af(nm):
                return lambda r: gm([(r["checkpoints"].get(str(n)) or {}).get(nm, {}).get("mean") for n in AFTER[s]])
            us = sorted(rs); o = {}
            for a, b in (("select", "library"), ("select", "embed"), ("select", "forget"), ("mix", "library"), ("mix", "embed"), ("embed", "library")):
                o[f"{a}/{b}"] = plr([af(a)(rs[u]) for u in us], [af(b)(rs[u]) for u in us])
            o["best_fixed_per_root"] = plr([af("select")(rs[u]) for u in us], [min(v for v in (af("library")(rs[u]), af("embed")(rs[u]), af("forget")(rs[u])) if v) for u in us])
            ch = [c for u in us for _, c in rs[u]["used"]]
            o["chosen_share"] = {k: round(ch.count(k) / len(ch), 3) for k in ("library", "embed", "forget")} if ch else None
            o["cpu_per_structure"] = {k: float(np.mean([rs[u]["cpu_per_structure"].get(k, 0) for u in us])) for k in ("library", "embed", "forget")}
            out[f"{s}_{w}"] = o
    return out


# ------------------------------------------------------------------ E8
def e8():
    R = load("E8"); T = {}
    for x in R:
        T.setdefault(x["job"]["variant"], {})[x["job"]["root"]] = x["result"]
    M = dict(nmse64=lambda r: ck(r, 64), final=lambda r: r["final_after_later"]["mean"], final_alt=lambda r: r["final_alt"]["mean"], later_preq=later)
    pairs = [(v, "passive_g") for v in T if v != "passive_g"] + [(v, "kfv_r7") for v in T if v not in ("kfv_r7", "passive_g")] + [("kfvgen_g", "kfv_g")]
    return dict(comparisons=compare(T, pairs, M),
                variants={k: dict(n=len(v), formed=form(list(v.values())), functional=form(list(v.values()), "functional_EVALUATOR_ONLY"),
                                  max_gen=float(np.mean([r["max_gen_admitted"] for r in v.values()])), max_depth=float(np.mean([r["max_depth_admitted"] for r in v.values()])),
                                  lineage_depth={k2: float(np.mean([r["lineage_depth"][k2] for r in v.values()])) for k2 in ("n_admitted", "with_children", "with_grandchildren")},
                                  cpu=float(np.mean([r["cpu"] for r in v.values()]))) for k, v in sorted(T.items())})


EXPS = dict(E1=e1, E2=e2, E3=e3, E4=e4, E5=e5, E6=e6, E7=e7, E8=e8)


def main():
    os.makedirs(OUT, exist_ok=True); p = os.path.join(OUT, "R008_ANALYSIS.json")
    A = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    for e in (sys.argv[1:] or list(EXPS)):
        try:
            A[e] = EXPS[e](); print(e, "analysed")
        except Exception as ex:
            print(e, "skipped:", repr(ex)[:200])
    json.dump(A, open(p, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
