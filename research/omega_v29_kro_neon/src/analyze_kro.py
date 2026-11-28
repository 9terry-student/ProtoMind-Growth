"""Analysis for v2.9 KRO. python analyze_kro.py calibrate kroCalib001 | python analyze_kro.py main kroMain001"""
from __future__ import annotations

import gzip
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent.parent
CONTRACT = json.loads((STUDY / "OMEGA_V29_KRO_DEV_CONTRACT.json").read_text(encoding="utf-8"))
K1 = "K1_recursive_chain_matched"
CONDS = ["K1X_related", "K1X_unrelated", "K1X_invalid", "K1X_null"]
LEARNABLE = ["K1X_related", "K1X_unrelated", "K1X_invalid"]
OPEN = 48
PRACTICAL = 0.03


def load(run):
    out = {}
    for f in sorted((STUDY / "runs" / run).glob("*.json.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            d = json.load(fh)
        out[(d["arm"], d["root"])] = d
    return out


# ------------------------------------------------------------------------------------ statistics
def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def signflip(x, seed=0):
    x = np.asarray(x, float)
    x = x[x != 0]
    n = len(x)
    if n == 0:
        return 1.0
    obs = abs(x.sum())
    if n <= 20:
        tot = 0
        cnt = 0
        for s in itertools.product((1, -1), repeat=n):
            tot += 1
            cnt += abs((np.array(s) * x).sum()) >= obs - 1e-12
        return cnt / tot
    rng = np.random.default_rng(seed)
    s = rng.choice((1, -1), size=(200000, n))
    return float((np.abs((s * x).sum(1)) >= obs - 1e-12).mean())


def summary(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not x:
        return {"n": 0}
    a = np.asarray(x, float)
    return {"n": len(a), "mean": float(a.mean()), "ci95": boot(a), "favorable": int((a > 0).sum()),
            "unfavorable": int((a < 0).sum()), "p_signflip": signflip(a)}


def holm(ps):
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    m = len(items)
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ------------------------------------------------------------------------------------ targets
def hit_time(curve, tau):
    for b in range(1, len(curve)):
        if curve[b - 1] <= tau and curve[b] <= tau:
            return b
    return None


def calibrate(run):
    data = load(run)
    out = {"run": run, "conditions": {}}
    for c in LEARNABLE:
        init, final = [], []
        curves = []
        for (arm, root), d in data.items():
            if "error" in d:
                continue
            v = d["conditions"][c]["valnew"]
            curves.append(v)
            init.append(v[0]); final.append(float(np.mean(v[-5:])))
        mi, mf = float(np.median(init)), float(np.median(final))
        th, ts = 0.5 * (mi + mf), mf + 0.25 * (mi - mf)
        rows = {}
        for name, tau in (("tau_half", th), ("tau_strict", ts)):
            hits = [hit_time(v, tau) for v in curves]
            rows[name] = {"tau": tau, "saturated_at_first_update": float(np.mean([h == 1 for h in hits])),
                          "initially_below": float(np.mean([v[0] <= tau for v in curves])),
                          "reach_rate": float(np.mean([h is not None for h in hits]))}
        out["conditions"][c] = {"median_initial": mi, "median_final": mf, **rows, "n_runs": len(curves)}
    return out


# ------------------------------------------------------------------------------------ main analyses
def births(events, lo, hi, parents=None):
    rows = [e for e in events if e["action"] == "SPAWN_REVISION" and lo < e["block"] <= hi and e["reason"] != "COUNTEREXAMPLE_REVISION"]
    if parents is True:
        rows = [e for e in rows if e["parents"]]
    return rows


def certs(events, lo, hi):
    return [e for e in events if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE" and lo < e["block"] <= hi]


def opportunity(data, roots):
    res = {}
    win = (OPEN, OPEN + 24)
    for arm in ("CRG", "NoComposition"):
        per = {}
        for c in [K1] + CONDS:
            rows = []
            for r in roots:
                d = data.get((arm, r))
                if d is None or "error" in d:
                    continue
                ev = d["conditions"][c]["events"]
                rows.append({"root": r, "comp_birth": int(bool(births(ev, *win, True))),
                             "any_birth": int(bool(births(ev, *win))), "n_births": len(births(ev, *win)),
                             "n_comp_births": len(births(ev, *win, True)), "n_births_full": len(births(ev, OPEN, 96)),
                             "n_comp_full": len(births(ev, OPEN, 96, True)),
                             "cert_full": len(certs(ev, OPEN, 96)),
                             "cert_comp_full": sum(1 for e in certs(ev, OPEN, 96) if e.get("parents")),
                             "cert_depth2plus": sum(1 for e in certs(ev, OPEN, 96) if e["depth"] >= 2),
                             "last_birth": max([e["block"] for e in births(ev, 0, 96)], default=None)})
            per[c] = rows
        res[arm] = per
    # ITT contrasts vs K1 control
    itt = {}
    for c in CONDS:
        for key in ("comp_birth", "any_birth"):
            a = {x["root"]: x[key] for x in res["CRG"][c]}
            b = {x["root"]: x[key] for x in res["CRG"][K1]}
            diff = [a[r] - b[r] for r in a if r in b]
            itt[f"{c}:{key}"] = {"opened": float(np.mean(list(a.values()))), "control": float(np.mean(list(b.values()))),
                                 "net": float(np.mean(diff)), "favorable_discordant": sum(1 for x in diff if x > 0),
                                 "unfavorable_discordant": sum(1 for x in diff if x < 0), "p_signflip": signflip(diff)}
    res["itt"] = itt
    return res


def gate_mechanism(data, roots):
    """Which gate component closes in late stationary K1 (pre 36..48 + K1 control 49..96) vs opened conditions."""
    out = {}
    for c in [K1] + CONDS:
        rows = defaultdict(list)
        aud = defaultdict(list)
        for r in roots:
            d = data.get(("CRG", r))
            if d is None or "error" in d:
                continue
            for g in d["conditions"][c]["gate_log"]:
                phase = "early_post(49-60)" if g["block"] <= 60 else "late_post(61-96)"
                rows[phase].append(g)
            for a in d["conditions"][c]["audit"]:
                phase = "early_post(49-60)" if a["block"] <= 60 else "late_post(61-96)"
                aud[phase].append(a)
        summ = {}
        for ph, gs in rows.items():
            free = [g for g in gs if g["holds"] == 0]
            summ[ph] = {"blocks": len(gs), "hold_free_blocks": len(free),
                        "pass_ex": float(np.mean([g["pass_ex"] for g in free])) if free else None,
                        "pass_rel": float(np.mean([g["pass_rel"] for g in free])) if free else None,
                        "pass_q": float(np.mean([g["pass_q"] for g in free])) if free else None,
                        "pass_all": float(np.mean([g["pass_ex"] and g["pass_rel"] and g["pass_q"] for g in free])) if free else None,
                        "slot_free": float(np.mean([g["slot_free"] for g in gs])),
                        "pass_parent_given_archive": float(np.mean([g.get("pass_parent", False) for g in gs if g["n_archive"]])) if any(g["n_archive"] for g in gs) else None,
                        "median_mean_ex": float(np.median([g["mean_ex"] for g in gs])),
                        "median_rel_ratio": float(np.median([g["rel_ratio"] for g in gs])),
                        "median_q_ratio": float(np.median([g["q_ratio"] for g in gs])),
                        "median_mse_over_pvar": float(np.median([g["mse"] / max(g["pvar"], 1e-9) for g in gs]))}
            au = aud.get(ph, [])
            if au:
                closed = [a for a in au if not (a["gate"]["pass_ex"] and a["gate"]["pass_rel"] and a["gate"]["pass_q"])]
                summ[ph]["audit_blocks"] = len(au)
                summ[ph]["audit_none_pass_rate"] = float(np.mean([a["none"]["pass"] for a in au]))
                summ[ph]["audit_none_pass_when_gate_closed"] = float(np.mean([a["none"]["pass"] for a in closed])) if closed else None
                summ[ph]["audit_none_gain_median"] = float(np.median([a["none"]["loc_gain"] for a in au]))
                withp = [a for a in au if "rel" in a]
                summ[ph]["audit_rel_available"] = len(withp)
                if withp:
                    summ[ph]["audit_rel_pass_rate"] = float(np.mean([a["rel"]["pass"] for a in withp]))
                    summ[ph]["audit_parent_minus_none_gain"] = summary([a["rel"]["loc_gain"] - a["none"]["loc_gain"] for a in withp])
        out[c] = summ
    # pre-opening K1 late window
    pre = defaultdict(list)
    for r in roots:
        d = data.get(("CRG", r))
        if d is None or "error" in d:
            continue
        for g in d["pre"]["gate_log"]:
            pre["early(2-24)" if g["block"] <= 24 else ("mid(25-36)" if g["block"] <= 36 else "late(37-48)")].append(g)
    out["pre_K1"] = {ph: {"pass_ex": float(np.mean([g["pass_ex"] for g in gs if g["holds"] == 0] or [np.nan])),
                          "pass_rel": float(np.mean([g["pass_rel"] for g in gs if g["holds"] == 0] or [np.nan])),
                          "pass_q": float(np.mean([g["pass_q"] for g in gs if g["holds"] == 0] or [np.nan])),
                          "median_rel_ratio": float(np.median([g["rel_ratio"] for g in gs])),
                          "median_mean_ex": float(np.median([g["mean_ex"] for g in gs]))} for ph, gs in pre.items()}
    return out


def fork_effects(data, roots):
    out = {}
    for c in [K1] + CONDS:
        per_arm = defaultdict(list)
        common = defaultdict(list)
        cert = defaultdict(list)
        preq = defaultdict(list)
        elig = []
        deep2 = []
        crit_rho = defaultdict(list)
        crit_rows = []
        for r in roots:
            d = data.get(("CRG", r))
            if d is None or "error" in d:
                continue
            f = d["conditions"][c].get("forks")
            if not f:
                continue
            b = d["conditions"][c]["birth"]
            elig.append({"root": r, "block": b["block"], "parents": b["parents"], "depths": b["parent_depths"],
                         "restore_ok": f["restore_check"], "normal_replicates_main": b.get("normal_main_state_u4") ==
                         f["arms"]["Normal"]["curve"]["4"].get("state") if "4" in f["arms"]["Normal"]["curve"] else None})
            def m18(arm_res):
                cv = arm_res["curve"]
                return float(np.mean([cv[str(u)]["focal"] for u in range(1, 9) if str(u) in cv]))
            normal = m18(f["arms"]["Normal"])
            npre = np.mean([p["new_fixed"] for p in f["arms"]["Normal"]["prequential"]])
            for arm, ar in f["arms"].items():
                per_arm[arm].append((r, m18(ar) - normal))
                cert[arm].append(int(ar["certified_32"]))
                preq[arm].append((r, float(np.mean([p["new_fixed"] for p in ar["prequential"]]) - npre)))
                if ar.get("common_real"):
                    common[arm].append((r, float(np.mean(list(ar["common_real"].values()))) - normal))
            if max(b["parent_depths"]) >= 1:
                deep2.append((r, max(b["parent_depths"]), m18(f["arms"]["DeepBlocked"]) - normal))
            # criterion validity
            sp = f["single_parent"]
            nop = m18(f["arms"]["NoParent"])
            U, rows = [], []
            for row in f["criteria"]["rows"]:
                name = f"Single:{row['key'][0]}_{row['key'][1]}"
                if name in sp:
                    u = nop - m18(sp[name])
                    U.append(u); rows.append(row)
                    crit_rows.append({"root": r, "key": row["key"], "depth": row["depth"], "U": u, **{k: row[k] for k in ("relevance", "conditional", "trial")}})
            for k in ("relevance", "conditional", "trial"):
                rho = spearman([x[k] for x in rows], U)
                if rho is not None:
                    crit_rho[k].append(rho)
        res = {"eligible": elig, "n_eligible": len(elig),
               "focal_u1_8_minus_normal": {a: summary([v for _, v in xs]) for a, xs in per_arm.items()},
               "common_real_minus_normal": {a: summary([v for _, v in xs]) for a, xs in common.items()},
               "prequential16_minus_normal": {a: summary([v for _, v in xs]) for a, xs in preq.items()},
               "certified_32_rate": {a: float(np.mean(v)) for a, v in cert.items()},
               "deep_blocked_by_depth": deep2,
               "criterion_spearman_vs_realized": {k: {"n": len(v), "mean": float(np.mean(v)) if v else None,
                                                      "positive": int(sum(x > 0 for x in v)), "negative": int(sum(x < 0 for x in v))}
                                                  for k, v in crit_rho.items()},
               "criterion_rows": crit_rows}
        if crit_rows:
            Us = np.array([x["U"] for x in crit_rows])
            res["single_parent_U"] = {"mean": float(Us.mean()), "max": float(Us.max()), "frac_above_practical": float((Us >= PRACTICAL).mean()),
                                      "n": len(Us)}
        out[c] = res
    return out


def efficiency(data, roots, targets):
    arms = sorted({a for a, _ in data})
    out = {}
    for c in CONDS + [K1]:
        rows = {}
        for a in arms:
            vals = {}
            for r in roots:
                d = data.get((a, r))
                if d is None or "error" in d or c not in d["conditions"]:
                    continue
                rc = d["conditions"][c]
                pq = [p["new_fixed"] for p in rc["prequential"]]
                item = {"preq48": float(np.mean(pq)), "preq16": float(np.mean(pq[:16])),
                        "preq_all48": float(np.mean([p["all_fixed"] for p in rc["prequential"]])),
                        "old_end": rc["testold"][str(len(rc["prequential"]))]["fixed_nll"],
                        "pre_end": rc["testpre_end"]["fixed_nll"], "cpu": rc["cpu"], "active_params": rc["active_params"],
                        "flops": rc["flops"]}
                if rc.get("valnew"):
                    item["new_end"] = rc["testnew"][str(len(rc["prequential"]))]["fixed_nll"]
                    item["new_start"] = rc["valnew"][0]
                    item["intervention_mse"] = rc.get("intervention_mse")
                    if targets and c in targets["conditions"]:
                        for tn in ("tau_half", "tau_strict"):
                            h = hit_time(rc["valnew"], targets["conditions"][c][tn]["tau"])
                            item[f"cost_{tn}"] = 48 if h is None else h
                            item[f"censored_{tn}"] = h is None
                            item[f"first_update_{tn}"] = h == 1
                vals[r] = item
            rows[a] = vals
        means = {a: {k: float(np.mean([v[k] for v in vs.values() if v.get(k) is not None]))
                     for k in next(iter(vs.values())).keys() if isinstance(next(iter(vs.values()))[k], (int, float))}
                 for a, vs in rows.items() if vs}
        contrasts = {}
        if "CRG" in rows:
            for b in arms:
                if b == "CRG" or b not in rows:
                    continue
                for k in ("preq48", "preq16", "new_end", "old_end", "cost_tau_half", "cost_tau_strict", "intervention_mse"):
                    diff = [rows[b][r][k] - rows["CRG"][r][k] for r in rows["CRG"] if r in rows[b]
                            and rows[b][r].get(k) is not None and rows["CRG"][r].get(k) is not None]
                    if diff:
                        contrasts[f"{b}_minus_CRG:{k}"] = summary(diff)
        out[c] = {"means": means, "contrasts": contrasts,
                  "censoring": {a: {tn: float(np.mean([v.get(f"censored_{tn}", False) for v in vs.values()]))
                                    for tn in ("tau_half", "tau_strict")} for a, vs in rows.items() if vs}}
    return out


def rejection(data, roots):
    out = {}
    for c in [K1] + CONDS:
        rows = []
        for r in roots:
            d = data.get(("CRG", r))
            if d is None or "error" in d:
                continue
            ev = d["conditions"][c]["events"]
            rows.append({"root": r, "post_certs": len(certs(ev, OPEN, 96)),
                         "post_root_certs": sum(1 for e in certs(ev, OPEN, 96) if e["depth"] == 0),
                         "demotions": sum(1 for e in ev if e["action"] == "DEMOTE_SUPERSEDED"),
                         "demoted_certified": sum(1 for e in ev if e["action"] == "DEMOTE_SUPERSEDED" and e.get("from_status") == "CERTIFIED"),
                         "counterexample_spawns": sum(1 for e in ev if e["action"] == "SPAWN_REVISION" and e["reason"] == "COUNTEREXAMPLE_REVISION"),
                         "counterexample_certified": sum(1 for e in ev if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE" and e["rev"] > 1),
                         "retired": sum(1 for e in ev if e["action"] == "RETIRE_SHADOW_HOLD")})
        agg = {k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "root"} if rows else {}
        agg["roots_with_post_cert"] = sum(1 for x in rows if x["post_certs"] > 0)
        agg["roots_with_demotion"] = sum(1 for x in rows if x["demotions"] > 0)
        out[c] = {"mean": agg, "rows": rows}
    return out


def structure(data, roots):
    rows = []
    for r in roots:
        d = data.get(("CRG", r))
        if d is None or "error" in d:
            continue
        s = d["pre"].get("structure", {})
        if s.get("n", 0) >= 2:
            rows.append({"root": r, "n": s["n"], "mean_r2": float(np.mean([x["r2"] for x in s["redundancy"]])),
                         "mean_r2_null": float(np.mean([x["r2_null"] for x in s["redundancy"]])),
                         "max_r2": float(np.max([x["r2"] for x in s["redundancy"]])),
                         "pca_top4": s["pca_top4_frac"], "participation": s["pca_participation"]})
    return {"rows": rows, "redundancy_minus_null": summary([x["mean_r2"] - x["mean_r2_null"] for x in rows]),
            "mean_n_revisions": float(np.mean([x["n"] for x in rows])) if rows else None}


def pre_summary(data, roots):
    rows = []
    for r in roots:
        d = data.get(("CRG", r))
        if d is None or "error" in d:
            continue
        ev = d["pre"]["events"]
        rows.append({"root": r, "certs": len(certs(ev, 0, 48)), "depth1": sum(1 for e in certs(ev, 0, 48) if e["depth"] == 1),
                     "depth2": sum(1 for e in certs(ev, 0, 48) if e["depth"] == 2),
                     "last_birth": max([e["block"] for e in births(ev, 0, 48)], default=None)})
    return {"rows": rows, "mean_certs": float(np.mean([x["certs"] for x in rows])),
            "roots_depth1": sum(1 for x in rows if x["depth1"]), "roots_depth2": sum(1 for x in rows if x["depth2"])}


def main():
    mode, run = sys.argv[1], sys.argv[2]
    rep = STUDY / "reports"
    rep.mkdir(exist_ok=True)
    if mode == "calibrate":
        t = calibrate(run)
        (STUDY / "TARGETS_FROZEN.json").write_text(json.dumps(t, indent=1))
        print(json.dumps(t, indent=1))
        return
    data = load(run)
    roots = CONTRACT["roots"]["main_dev"]
    targets = json.loads((STUDY / "TARGETS_FROZEN.json").read_text())
    res = {"run": run, "jobs": len(data), "errors": [k for k, d in data.items() if "error" in d]}
    res["pre"] = pre_summary(data, roots)
    res["opportunity"] = opportunity(data, roots)
    res["gate_mechanism"] = gate_mechanism(data, roots)
    res["forks"] = fork_effects(data, roots)
    res["efficiency"] = efficiency(data, roots, targets)
    res["rejection"] = rejection(data, roots)
    res["structure"] = structure(data, roots)
    fr = res["forks"]["K1X_related"]["focal_u1_8_minus_normal"]
    eff = res["efficiency"]["K1X_related"]
    best = min(("MonoActive", "MonoMax", "MonoReplay"), key=lambda a: eff["means"].get(a, {}).get("preq48", 9))
    res["best_monolith_related"] = best
    prim = {
        "Opportunity": res["opportunity"]["itt"]["K1X_related:comp_birth"]["p_signflip"],
        "ParentUtility": fr.get("BusBlocked", {}).get("p_signflip", 1.0),
        "Selection": (lambda s: s.get("p_signflip", 1.0))(fr.get("TrialSel", {})),
        "Reorganization": (lambda s: s.get("p_signflip", 1.0))(fr.get("Reorg", {})),
        "RecursiveEfficiency": eff["contrasts"].get(f"{best}_minus_CRG:preq48", {}).get("p_signflip", 1.0),
    }
    res["primary_p"] = prim
    res["holm"] = holm(prim)
    (rep / "summary_v29.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("jobs", "errors", "primary_p", "holm", "best_monolith_related")}, indent=1))


if __name__ == "__main__":
    main()
