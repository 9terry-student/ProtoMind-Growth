"""Registered analysis for LUK-UTILITY-C001: cheap predictors vs oracle utility; offline policies."""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

PRED = ["early1", "early2", "early4", "early8", "late12", "extrap", "probe_dR2", "train_drop4", "history"]
COST = {"early1": 1, "early2": 2, "early4": 4, "early8": 8, "late12": 12, "extrap": 4, "probe_dR2": 0, "train_drop4": 4, "history": 0}


def feats(p):
    g = {int(k): v for k, v in p["gains"].items()}
    h = p.get("history_children") or []
    hist = (sum(x["outcome"] == "certified" for x in h) + 0.5) / (len(h) + 1) if p["parent"] else 0.5
    return {"early1": g[1], "early2": g[2], "early4": g[4], "early8": g[8], "late12": g[12],
            "extrap": g[4] + (g[4] - g[2]), "probe_dR2": p["probe_dR2"], "train_drop4": p["train_drop4"], "history": hist}


def proposals(D):
    out = []
    for life in D:
        for rec in life["records"]:
            progs = rec["programs"]
            base = next(p for p in progs if p["kind"] == "state" and p["parent"] is None)
            rows = []
            for k, p in enumerate(progs):
                f = feats(p)
                rows.append({"k": k, "kind": p["kind"], "parent": p["parent"], "depth": p["depth"], **f,
                             "U": p["oracle12"]["U"], "U4": p["oracle4"]["U"], "streak": p["oracle12"]["first_streak"] is not None,
                             "dU": p["oracle12"]["U"] - base["oracle12"]["U"] if p["parent"] else 0.0})
            out.append({"family": life["family"], "root": life["root"], "block": rec["block"], "rows": rows,
                        "natural_winner": rec["winner"], "accepted": rec["accepted"]})
    return out


def choose(rows, key, depth_pen=True):
    return max(rows, key=lambda r: r[key] - (0.001 * r["depth"] if depth_pen else 0.))


def policy(rows, name):
    n = len(rows)
    base = next(r for r in rows if r["kind"] == "state" and r["parent"] is None)
    if name == "LateRank":
        c = choose(rows, "late12")
        return c, 12 * n, c["late12"]
    if name == "EarlyCheap":
        c = choose(rows, "early4")
        return c, 4 * n + 8, c["late12"]
    if name.startswith("SH_"):
        m = int(name[3:])
        others = sorted([r for r in rows if r is not base], key=lambda r: r["early4"], reverse=True)[:m]
        surv = [base] + others
        c = choose(surv, "late12")
        return c, 4 * n + 8 * len(surv), c["late12"]
    if name == "ProbeGate":
        surv = [r for r in rows if r["parent"] is None or r["probe_dR2"] > 0]
        c = choose(surv, "late12")
        return c, 12 * len(surv), c["late12"]
    raise ValueError(name)


def evaluate(P):
    res = {}
    by_root = defaultdict(lambda: defaultdict(list))
    for pr in P:
        rows = pr["rows"]
        best = max(r["U"] for r in rows)
        base = next(r for r in rows if r["kind"] == "state" and r["parent"] is None)
        key = (pr["family"], pr["root"])
        for pk in PRED:
            sc = [r[pk] for r in rows]
            if len(rows) >= 3 and len(set(sc)) > 1:
                by_root[key][pk + ":rho"].append(spearmanr(sc, [r["U"] for r in rows]).correlation)
            c = max(rows, key=lambda r: r[pk])
            by_root[key][pk + ":top1"].append(float(c["U"] == best))
            by_root[key][pk + ":regret"].append(best - c["U"])
            useful = [r for r in rows if r["parent"] and r["dU"] >= 0.012]
            for r in useful:
                by_root[key][pk + ":drop"].append(float(r[pk] <= base[pk]))
        for name in ("LateRank", "EarlyCheap", "SH_1", "SH_2", "ProbeGate"):
            c, cost, adm_score = policy(rows, name)
            by_root[key][name + ":regret"].append(best - c["U"])
            by_root[key][name + ":cost"].append(cost)
            by_root[key][name + ":admit"].append(float(adm_score >= 0.004))
            by_root[key][name + ":admitU"].append(c["U"] if adm_score >= 0.004 else 0.0)
            by_root[key][name + ":parented_chosen"].append(float(c["parent"] is not None))
            useful = [r for r in rows if r["parent"] and r["dU"] >= 0.012]
            if useful:
                by_root[key][name + ":useful_parent_chosen"].append(float(c["parent"] is not None and c["dU"] >= 0.012))
            by_root[key][name + ":useless_cont"].append(float(c["U"] < 0.012))
    keys = sorted({k for d in by_root.values() for k in d})
    for k in keys:
        vals = [np.mean(d[k]) for d in by_root.values() if d.get(k)]
        if vals:
            rng = np.random.default_rng(0)
            bs = [np.mean(rng.choice(vals, len(vals))) for _ in range(5000)]
            res[k] = {"mean": float(np.mean(vals)), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_roots": len(vals)}
    # paired predictor comparisons vs early4 (root-level)
    comp = {}
    for pk in PRED:
        for met in ("rho", "top1"):
            a = [np.mean(d[f"{pk}:{met}"]) - np.mean(d[f"early4:{met}"]) for d in by_root.values() if d.get(f"{pk}:{met}") and d.get(f"early4:{met}")]
            if a:
                rng = np.random.default_rng(1)
                bs = [np.mean(rng.choice(a, len(a))) for _ in range(5000)]
                comp[f"{pk}-early4:{met}"] = {"mean": float(np.mean(a)), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return res, comp


def main(path, out):
    D = json.load(open(path))
    P = proposals(D)
    res, comp = evaluate(P)
    lr_reg, lr_drop = res["LateRank:regret"]["mean"], None
    # drop rate per policy: useful parent not chosen when available
    sel = {}
    for name in ("EarlyCheap", "SH_1", "SH_2", "ProbeGate"):
        ok = (res[name + ":regret"]["mean"] <= lr_reg + 0.002 and
              res.get(name + ":useful_parent_chosen", {"mean": 0})["mean"] >= res.get("LateRank:useful_parent_chosen", {"mean": 0})["mean"] - 0.05)
        sel[name] = {"meets": bool(ok), "cost": res[name + ":cost"]["mean"], "regret": res[name + ":regret"]["mean"]}
    cands = [k for k, v in sel.items() if v["meets"]]
    adv = min(cands, key=lambda k: sel[k]["cost"]) if cands else None
    util = {pk: (comp.get(f"{pk}-early4:rho", {}).get("ci", [0, 0])[0] > 0 and comp[f"{pk}-early4:rho"]["mean"] >= 0.10) or
            (comp.get(f"{pk}-early4:top1", {}).get("ci", [0, 0])[0] > 0 and comp[f"{pk}-early4:top1"]["mean"] >= 0.15)
            for pk in PRED if COST[pk] <= 4 and pk != "early4"}
    o = {"n_lives": len(D), "n_proposals": len(P), "events_match": [l["events_match_plain_replay"] for l in D],
         "n_programs": sum(len(p["rows"]) for p in P), "metrics": res, "vs_early4": comp,
         "policy_selection": sel, "advance": adv, "H32-UtilityPrediction_cheap_predictor_meets": util,
         "oracle_cpu_total": sum(r["oracle_cpu"] for l in D for r in l["records"])}
    json.dump(o, open(out, "w"), indent=1)
    return o


if __name__ == "__main__":
    o = main(sys.argv[1], sys.argv[2])
    m = o["metrics"]
    for k in sorted(m):
        print(k.ljust(34), "%.4f" % m[k]["mean"], [round(x, 4) for x in m[k]["ci"]], m[k]["n_roots"])
    print(json.dumps({k: v for k, v in o.items() if k not in ("metrics",)}, indent=1))
