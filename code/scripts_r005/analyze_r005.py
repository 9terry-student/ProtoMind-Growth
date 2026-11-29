"""R005 analysis: verdict tables for E1/E1b, E3, E4, E5, E6, GC from raw job files (works on partial results).
Unit = root (lifeline for E5). Paired log ratio, t 95% CI (kcloom.common.paired_log_ratio), vocabulary in
EXECUTION_CONTRACT_R005.json. Output: analysis_r005/R005_ANALYSIS.json + printed digest."""
import glob, json, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, CODE)
import numpy as np
from kcloom.common import RUNS_ROOT, jdump, paired_log_ratio, gmean

OUT = os.path.abspath(os.path.join(CODE, "..", "analysis_r005"))


def load(exp):
    R = {}
    for p in glob.glob(os.path.join(RUNS_ROOT, exp, "*.json")):
        if p.endswith(".FAILED.json"):
            continue
        d = json.load(open(p, encoding="utf-8")); R[d["job"]["id"]] = d
    return R


def m_(r, key):
    v = r.get(key)
    return v["mean"] if isinstance(v, dict) and "mean" in v else np.nan


# ------------------------------------------------------------------------------------------- E1
def e1(R):
    out = {}
    tab = defaultdict(lambda: defaultdict(dict))        # (tag, world, ck, ev) -> model -> root -> value
    for jid, d in R.items():
        j = dict(d["job"]); j.setdefault("policy", "uniform"); j.setdefault("ck", [20, 80]); j.setdefault("model", j.get("cfg"))
        tag = "E1" if j["policy"] == "uniform" else "E1b"
        res = d["result"]["results"]
        for ck in j["ck"]:
            r = res.get(str(ck)) or res.get(ck)
            if r is None:
                continue
            evs = [k.split("_", 1)[1] for k in r if k.startswith("full_")]
            main = d["result"].get("kc_mode") or ("gated" if any(k.startswith("gated_") for k in r) else "full")
            for ev in evs:
                key = (tag, j["world"], ck, ev)
                for md in ("gated", "full", "ind", "cf", "bma", "cfx", "sel"):
                    if f"{md}_{ev}" in r:
                        name = j["model"] if md == main else f"{j['model']}/{md}"
                        tab[key][name][j["root"]] = m_(r, f"{md}_{ev}")
    gm = {}; comps = {}
    for key, models in tab.items():
        k = "|".join(map(str, key))
        gm[k] = {mn: dict(gmean=gmean(list(v.values())), n=len(v)) for mn, v in models.items()}
        def pair(a, b):
            if a not in models or b not in models:
                return None
            roots = sorted(set(models[a]) & set(models[b]))
            return paired_log_ratio([models[a][r] for r in roots], [models[b][r] for r in roots])
        def pair_best(a, bs):
            if a not in models or not all(b in models for b in bs):
                return None
            roots = sorted(set(models[a]).intersection(*[set(models[b]) for b in bs]))
            return paired_log_ratio([models[a][r] for r in roots], [min(models[b][r] for b in bs) for r in roots])
        c = {}
        c["KC_vs_bestR004(LOOM_full,J)"] = pair_best("KC", ["LOOM_full", "J"])
        c["KC_vs_best(ESN_L,GRU)"] = pair_best("KC", ["ESN_L", "GRU"])
        c["KC_vs_GRU"] = pair("KC", "GRU"); c["KC_vs_J"] = pair("KC", "J"); c["KC_vs_LOOM_full"] = pair("KC", "LOOM_full")
        c["KC_gated_vs_full(always-on knowledge)"] = pair("KC", "KC/full")
        c["KC_gated_vs_ind"] = pair("KC", "KC/ind")
        c["KCaf0_vs_J (AF vs GRU recurrence, no grammar)"] = pair("KCaf0", "J")
        c["KC_vs_KCgru (AF vs GRU recurrence, with grammar)"] = pair("KC", "KCgru")
        c["KC_vs_KCaf0 (grammar knowledge value)"] = pair("KC", "KCaf0")
        c["KCgru_vs_best(ESN_L,GRU)"] = pair_best("KCgru", ["ESN_L", "GRU"])
        c["KCaf0_vs_GRU"] = pair("KCaf0", "GRU"); c["J_vs_GRU"] = pair("J", "GRU")
        c["KC2_vs_bestR004(LOOM_full,J)"] = pair_best("KC2", ["LOOM_full", "J"])
        c["KC2_vs_best(ESN_L,GRU)"] = pair_best("KC2", ["ESN_L", "GRU"])
        c["KC2_vs_GRU"] = pair("KC2", "GRU"); c["KC2_vs_J"] = pair("KC2", "J"); c["KC2_vs_LOOM_full"] = pair("KC2", "LOOM_full")
        c["KC2_vs_KC2/gated (v2 combination vs v1 gate)"] = pair("KC2", "KC2/gated")
        c["KC2_vs_KC2/full"] = pair("KC2", "KC2/full")
        c["KC2_vs_KC2/cfx (knowledge-only expert)"] = pair("KC2", "KC2/cfx")
        comps[k] = {a: b for a, b in c.items() if b}
    out["gmean"] = gm; out["comparisons"] = comps
    return out


# ------------------------------------------------------------------------------------------- E3
def e3(R):
    tab = defaultdict(lambda: defaultdict(dict)); extra = defaultdict(lambda: defaultdict(dict))
    for jid, d in R.items():
        j = d["job"]; res = d["result"]; mods = res["models"]
        for mn, r in mods.items():
            keys = [k for k in r if isinstance(r[k], dict) and "mean" in r[k]]
            main = res.get("kc_mode") if mn.startswith("KC") else None
            pref = (main + "_") if main and any(k.startswith(main + "_") for k in keys) else ("gated_" if any(k.startswith("gated_") for k in keys) else "full_")
            vals = [r[k]["mean"] for k in keys if k.startswith(pref)]
            tab[(j["world"], mn)][j["policy"]][j["root"]] = gmean(vals)
            for k in keys:
                if k.startswith(pref):
                    extra[(j["world"], mn, k[len(pref):])][j["policy"]][j["root"]] = r[k]["mean"]
            cfv = [r[k]["mean"] for k in r if k.startswith("cf_")]
            if cfv:
                tab[(j["world"], mn + "/cf")][j["policy"]][j["root"]] = gmean(cfv)
        extra[(j["world"], "regime_frac", "-")][j["policy"]][j["root"]] = res.get("regime_frac", np.nan)
        extra[(j["world"], "questions", "-")][j["policy"]][j["root"]] = res["acq"]["questions"]
    out = dict(gmean={}, comparisons={}, per_eval={})
    for (w, mn), pols in tab.items():
        out["gmean"][f"{w}|{mn}"] = {p: dict(gmean=gmean(list(v.values())), n=len(v)) for p, v in pols.items()}
        def pair(a, b, pa=pols, pb=pols):
            if a not in pa or b not in pb:
                return None
            roots = sorted(set(pa[a]) & set(pb[b]))
            return paired_log_ratio([pa[a][r] for r in roots], [pb[b][r] for r in roots])
        c = {f"{p}_vs_uniform": pair(p, "uniform") for p in ("blocked", "info", "inquiry")}
        c["inquiry_vs_info"] = pair("inquiry", "info")
        out["comparisons"][f"{w}|{mn}"] = {k: v for k, v in c.items() if v}
    # structure effect (same data) and online-loop effect
    worlds = sorted(set(w for (w, _) in tab))
    for w in worlds:
        for p in ("uniform", "blocked", "info", "inquiry"):
            a = tab.get((w, "KCon"), {}).get(p); g = tab.get((w, "GRUy"), {}).get(p); y = tab.get((w, "KCy"), {}).get(p)
            if a and g:
                roots = sorted(set(a) & set(g))
                out["comparisons"].setdefault(f"{w}|structure_same_data", {})[f"KCon_vs_GRUy@{p}"] = paired_log_ratio([a[r] for r in roots], [g[r] for r in roots])
            if a and y:
                roots = sorted(set(a) & set(y))
                out["comparisons"].setdefault(f"{w}|online_loop", {})[f"KCon_vs_KCy@{p}"] = paired_log_ratio([a[r] for r in roots], [y[r] for r in roots])
    for key, pols in extra.items():
        if key[1] in ("regime_frac",):
            out["per_eval"]["|".join(key)] = {p: float(np.nanmean(list(v.values()))) for p, v in pols.items()}
        elif key[1] == "questions":
            agg = {}
            for p, v in pols.items():
                tot = defaultdict(int)
                for q in v.values():
                    for kk, vv in q.items():
                        tot[kk] += vv
                agg[p] = dict(tot)
            out["per_eval"]["|".join(key)] = agg
        else:
            out["per_eval"]["|".join(key)] = {p: gmean(list(v.values())) for p, v in pols.items()}
    return out


# ------------------------------------------------------------------------------------------- E4
def e4(R):
    agg = defaultdict(lambda: defaultdict(list))
    for jid, d in R.items():
        j = d["job"]; res = d["result"]
        for dn in ("poly2", "poly2add"):
            r = res.get(dn)
            if not r:
                continue
            k = f"{j['world']}|{j['policy']}|{dn}"
            agg[k]["correct"].append(r["correct"]); agg[k]["false_common"].append(r["false_common"])
            agg[k]["n_revisions"].append(len(r["revisions"]))
            agg[k]["open_hypothesis"].append(r.get("open_hypothesis") is not None)
            agg[k]["approx_detected"].append(r["n_approx"] > 0)
            if "abs_corr_true_invariant" in r:
                agg[k]["corr"].append(r["abs_corr_true_invariant"])
            pj = r.get("projection")
            if pj:
                helped = pj["eval_with"] < pj["eval_without"]
                agg[k]["proj_adopted"].append(pj["adopted"]); agg[k]["proj_helped"].append(helped)
                agg[k]["proj_decision_correct"].append(pj["adopted"] == helped)
    out = {}
    for k, v in agg.items():
        out[k] = {kk: (float(np.mean(vv)) if len(vv) else None) for kk, vv in v.items()}
        out[k]["n"] = len(v["correct"])
    return out


# ------------------------------------------------------------------------------------------- E5
def e5(R):
    tab = defaultdict(lambda: defaultdict(dict)); info = defaultdict(lambda: defaultdict(list))
    for jid, d in R.items():
        j = d["job"]
        for w in d["result"]["worlds"]:
            for ck, c in w["ck"].items():
                tab[(w["world"], int(ck))][j["mode"]][j["root"]] = c["score"]["mean"]
                info[(w["world"], int(ck), j["mode"])]["steps"].append(c["steps_done"])
                if "used" in c:
                    info[(w["world"], int(ck), j["mode"])]["used_warm"].append(c["used"] == "warm")
            info[(w["world"], 0, j["mode"])]["first_live_ep"].append(w["first_live_ep"] if w["first_live_ep"] is not None else 21)
            info[(w["world"], 0, j["mode"])]["reused_admitted"].append(len(w["reused_admitted"]))
    out = dict(gmean={}, vs_fresh={}, info={})
    for (wk, ck), modes in tab.items():
        k = f"world{wk}|n{ck}"
        out["gmean"][k] = {mo: gmean(list(v.values())) for mo, v in modes.items()}
        if "fresh" in modes:
            out["vs_fresh"][k] = {}
            for mo in modes:
                if mo == "fresh":
                    continue
                roots = sorted(set(modes[mo]) & set(modes["fresh"]))
                out["vs_fresh"][k][mo] = paired_log_ratio([modes[mo][r] for r in roots], [modes["fresh"][r] for r in roots])
    for key, v in info.items():
        out["info"]["|".join(map(str, key))] = {kk: float(np.mean(vv)) for kk, vv in v.items()}
    return out


# ------------------------------------------------------------------------------------------- E6
def e6(R):
    tab = defaultdict(lambda: defaultdict(dict)); steps = defaultdict(lambda: defaultdict(dict)); trig = defaultdict(lambda: defaultdict(int))
    for jid, d in R.items():
        j = d["job"]; ev = d["result"]["evals"]
        pts = {int(n): v["gated"]["mean"] for n, v in ev.items()}
        pre = [v for n, v in pts.items() if 16 <= n <= 40]; post = [v for n, v in pts.items() if n >= 48]
        tab[(j["world"], "all")][j["sched"]][j["root"]] = gmean(pre + post)
        tab[(j["world"], "pre")][j["sched"]][j["root"]] = gmean(pre)
        tab[(j["world"], "post")][j["sched"]][j["root"]] = gmean(post)
        steps[j["world"]][j["sched"]][j["root"]] = d["result"]["steps_used"]
        for c in d["result"]["cycles"]:
            if "trigger" in c and "steps" in c:
                trig[(j["world"], j["sched"])][c["trigger"]] += 1
    out = dict(gmean={}, vs_fixed={}, steps={}, triggers={})
    for (w, seg), sc in tab.items():
        k = f"{w}|{seg}"
        out["gmean"][k] = {s: gmean(list(v.values())) for s, v in sc.items()}
        if "fixed" in sc:
            out["vs_fixed"][k] = {}
            for s in sc:
                if s != "fixed":
                    roots = sorted(set(sc[s]) & set(sc["fixed"]))
                    out["vs_fixed"][k][s] = paired_log_ratio([sc[s][r] for r in roots], [sc["fixed"][r] for r in roots])
    for w, sc in steps.items():
        out["steps"][w] = {s: float(np.mean(list(v.values()))) for s, v in sc.items()}
    out["triggers"] = {f"{w}|{s}": dict(v) for (w, s), v in trig.items()}
    return out


# ------------------------------------------------------------------------------------------- GC
def gc(R):
    tab = defaultdict(lambda: defaultdict(dict)); chosen = defaultdict(list); gc1 = []
    for jid, d in R.items():
        j = d["job"]; r = d["result"]; gc1.append(r["gc1_rel_diff"])
        for arm, v in r["arms"].items():
            tab[(j["family"], "risk")][arm][j["root"]] = v["risk"]
            tab[(j["family"], "pair_risk")][arm][j["root"]] = v["pair_risk"]
        chosen[j["family"]].append(r["chosen"])
    out = dict(gmean={}, comparisons={}, chosen={k: {c: v.count(c) for c in set(v)} for k, v in chosen.items()},
               gc1_max_rel_diff=float(np.max(gc1)) if gc1 else None)
    for (f, met), arms in tab.items():
        k = f"{f}|{met}"
        out["gmean"][k] = {a: float(np.mean(list(v.values()))) for a, v in arms.items()}
        c = {}
        for a in ("KC_AF", "KC_AF_L", "KC_ledger"):
            if a in arms and "learned" in arms:
                roots = sorted(set(arms[a]) & set(arms["learned"]))
                c[f"{a}_vs_OMEGA_Compact"] = paired_log_ratio([arms[a][r] for r in roots], [arms["learned"][r] for r in roots])
            if a in arms and "history_gru" in arms:
                roots = sorted(set(arms[a]) & set(arms["history_gru"]))
                c[f"{a}_vs_OMEGA_GRU"] = paired_log_ratio([arms[a][r] for r in roots], [arms["history_gru"][r] for r in roots])
        out["comparisons"][k] = c
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    A = {}
    for exp, fn in (("E1", e1), ("E1V2", e1), ("P1", e1), ("E3", e3), ("E4", e4), ("E5", e5), ("E6", e6), ("GC", gc)):
        R = load(exp)
        A[exp] = dict(n_jobs=len(R), **(fn(R) if R else {}))
    jdump(A, os.path.join(OUT, "R005_ANALYSIS.json"))
    print({k: v["n_jobs"] for k, v in A.items()})
    return A


if __name__ == "__main__":
    main()
