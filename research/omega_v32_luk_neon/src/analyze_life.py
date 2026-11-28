"""Registered analysis of LUK-LIFE-E001 (contracts/LIFETIME_CONTRACT.json)."""
from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict

import numpy as np

from world_luk import PHASE

BASELINES = ["WarmGRU", "Window32", "Window32Exp", "MonoReplay", "WideTrace"]


def signflip(x):
    x = np.asarray(x, float)
    n = len(x)
    if n == 0 or np.allclose(x, 0):
        return 1.0
    obs = abs(x.mean())
    if n <= 18:
        cnt = sum(abs((x * np.array(s)).mean()) >= obs - 1e-15 for s in itertools.product((1, -1), repeat=n))
        return cnt / 2 ** n
    rng = np.random.default_rng(0)
    s = rng.choice((1, -1), size=(200000, n))
    return float((np.abs((s * x).mean(1)) >= obs - 1e-15).mean())


def boot(x, B=5000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(0)
    v = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def target_cost(curve, targets):
    out = []
    for ph, spec in enumerate(targets):
        s, e = ph * PHASE, (ph + 1) * PHASE
        tau = spec["target"]
        if tau is None:
            out.append(None)
            continue
        hit = next((i for i in range(s + 1, e) if curve[i - 1]["nll"] <= tau and curve[i]["nll"] <= tau), None)
        stop = e if hit is None else hit
        prior = curve[s - 1] if s else {"cpu": 0., "exposure": 0, "updates": 0}
        out.append({"phase": ph, "censored": hit is None, "blocks": stop - s,
                    "exposure": curve[stop - 1]["exposure"] - prior["exposure"], "cpu": curve[stop - 1]["cpu"] - prior["cpu"]})
    return out


def summarize(r, targets):
    useful = [v for v in r["revisions"] if v["depth"] >= 1 and v["independent_anchor_gain"] >= 0.012]
    lu = [e for e in r["events"] if e.get("event") == "learnuse_test"]
    adopt = next((e for e in lu if e["adopt"] and e["key"] is not None), None)
    s = {"nll": r["mean_nll"], "exposure": r["curve"][-1]["exposure"], "cpu": r["resources"]["cpu"],
         "updates": r["curve"][-1]["updates"], "trial_updates": r["resources"]["trial_updates"],
         "certified": len(r["revisions"]), "parented_certified": sum(v["depth"] >= 1 for v in r["revisions"]),
         "useful_parented": len(useful), "max_depth": max([v["depth"] for v in r["revisions"]], default=-1),
         "depth2plus": sum(v["depth"] >= 2 for v in r["revisions"]),
         "parented_births": sum(1 for e in r["events"] if e.get("event") == "proposal" and e.get("accepted") and e["trials"][e["winner"]]["depth"] >= 1),
         "lu_tests": len(lu), "lu_adopt": sum(e["adopt"] and e["key"] is not None for e in lu),
         "lu_revoke": sum(e["adopt"] and e["key"] is None for e in lu), "first_adopt_block": adopt["block"] if adopt else None,
         "route_blocks": sum(c["route"] for c in r["curve"]), "action_mse": float(np.mean([x["effect_mse"] for x in r["intervention"]])),
         "target": target_cost(r["curve"], targets) if targets else None, "costs": r["costs"]}
    return s


def main(path, targets_path, out, null_path=None):
    D = json.load(open(path))["results"]
    T = json.load(open(targets_path))["thresholds"]
    S = defaultdict(dict)
    curves = defaultdict(dict)
    for r in D:
        S[(r["family"], r["root"])][r["arm"]] = summarize(r, T.get(r["family"]))
        curves[(r["family"], r["root"])][r["arm"]] = r["curve"]
    arms = sorted({a for d in S.values() for a in d})
    fams = sorted({f for f, _ in S})
    table = {}
    for f in fams + ["ALL"]:
        units = [u for u in S if f == "ALL" or u[0] == f]
        table[f] = {a: {k: float(np.mean([S[u][a][k] for u in units])) for k in
                        ("nll", "exposure", "cpu", "updates", "trial_updates", "certified", "parented_certified", "useful_parented",
                         "depth2plus", "parented_births", "lu_adopt", "lu_revoke", "route_blocks", "action_mse")} for a in arms if all(a in S[u] for u in units)}
    res = {"n_units": len(S), "arms": arms, "table": table}
    units = list(S)

    def paired(a, b, key):
        d = [S[u][a][key] - S[u][b][key] for u in units if a in S[u] and b in S[u]]
        return {"mean": float(np.mean(d)), "ci": boot(d), "p": signflip(d), "n": len(d), "neg": int(sum(x < 0 for x in d)), "pos": int(sum(x > 0 for x in d))}
    crit = {}
    sel_arm = "ProbeGate" if "ProbeGate" in arms else ("ProbeChoose" if "ProbeChoose" in arms else None)
    if sel_arm:
        tu = paired(sel_arm, "LateRank", "trial_updates")
        rel = np.mean([S[u][sel_arm]["trial_updates"] for u in units]) / max(np.mean([S[u]["LateRank"]["trial_updates"] for u in units]), 1e-9) - 1
        up = paired(sel_arm, "LateRank", "useful_parented")
        nll = paired(sel_arm, "LateRank", "nll")
        per_f = {f: float(np.mean([S[u][sel_arm]["trial_updates"] for u in units if u[0] == f]) / max(np.mean([S[u]["LateRank"]["trial_updates"] for u in units if u[0] == f]), 1e-9) - 1) for f in fams}
        crit["H32-EfficientSelection"] = {"arm": sel_arm, "trial_updates_rel_change": float(rel), "per_family_rel_change": per_f, "trial_updates": tu,
                                          "useful_parented": up, "nll": nll, "cpu": paired(sel_arm, "LateRank", "cpu"),
                                          "parented_certified": paired(sel_arm, "LateRank", "parented_certified"),
                                          "met": bool(rel <= -0.15 and up["mean"] >= -0.1 and nll["mean"] <= 0.005)}
    if "LearnUse" in arms:
        nll = paired("LearnUse", "LateRank", "nll")
        # cross-context: blocks after first adoption that lie in a later phase than the permitted revision's birth phase
        cc = []
        for u in units:
            r = next(x for x in D if (x["family"], x["root"]) == u and x["arm"] == "LearnUse")
            lu = [e for e in r["events"] if e.get("event") == "learnuse_test" and e["adopt"] and e["key"] is not None]
            if not lu:
                continue
            e = lu[0]
            rev = next((v for v in r["revisions"] if v["key"] == e["key"][:16]), None)
            bp = (rev["birth"] // PHASE) if rev else e["block"] // PHASE
            start = max(e["block"] + 1, (bp + 1) * PHASE)
            if start >= len(r["curve"]):
                continue
            a = np.mean([c["nll"] for c in curves[u]["LearnUse"][start:]])
            b = np.mean([c["nll"] for c in curves[u]["LateRank"][start:]])
            cc.append(a - b)
        ps = [nll["p"], signflip(cc) if cc else 1.0]
        hol = sorted(range(2), key=lambda i: ps[i])
        adj = [0, 0]
        run = 0
        for k, i in enumerate(hol):
            run = max(run, min(1, (2 - k) * ps[i]))
            adj[i] = run
        crit["H32-SeparateValidation"] = {"nll": nll, "p_holm": adj[0], "met": bool(nll["mean"] <= -0.01 and adj[0] < 0.05),
                                          "adoptions_per_life": float(np.mean([S[u]["LearnUse"]["lu_adopt"] for u in units])),
                                          "lives_with_adoption": int(sum(S[u]["LearnUse"]["lu_adopt"] > 0 for u in units)),
                                          "revocations": int(sum(S[u]["LearnUse"]["lu_revoke"] for u in units)),
                                          "cpu": paired("LearnUse", "LateRank", "cpu"), "per_family_nll": {f: float(np.mean([S[u]["LearnUse"]["nll"] - S[u]["LateRank"]["nll"] for u in units if u[0] == f])) for f in fams}}
        crit["H32-CrossContext"] = {"n": len(cc), "mean": float(np.mean(cc)) if cc else None, "ci": boot(cc) if len(cc) > 1 else None,
                                    "p_holm": adj[1], "met": bool(cc and np.mean(cc) <= -0.01 and adj[1] < 0.05)}
    # cumulative efficiency: Pareto vs strongest baseline per family
    ce = {}
    for f in fams:
        tf = table[f]
        bl = min((b for b in BASELINES if b in tf), key=lambda b: tf[b]["nll"])
        ce[f] = {"strongest_baseline": bl, "baseline": tf[bl]}
        for a in ("LateRank", "ProbeGate", "LearnUse", "NoComposition"):
            if a in tf:
                uu = [u for u in units if u[0] == f]
                d = [S[u][a]["nll"] - S[u][bl]["nll"] for u in uu]
                ce[f][a] = {"nll_minus_baseline": float(np.mean(d)), "p": signflip(d), "exposure_ratio": tf[a]["exposure"] / tf[bl]["exposure"],
                            "cpu_ratio": tf[a]["cpu"] / tf[bl]["cpu"],
                            "pareto_efficient": bool(tf[a]["nll"] < tf[bl]["nll"] and tf[a]["exposure"] <= tf[bl]["exposure"] and tf[a]["cpu"] <= tf[bl]["cpu"]),
                            "dominated": bool(tf[a]["nll"] >= tf[bl]["nll"] and tf[a]["exposure"] >= tf[bl]["exposure"] and tf[a]["cpu"] >= tf[bl]["cpu"])}
    crit["H32-CumulativeEfficiency"] = ce
    # target costs (phase-level, descriptive)
    tc = defaultdict(lambda: defaultdict(list))
    for u in units:
        for a in arms:
            t = S[u][a]["target"]
            if not t:
                continue
            for ph, x in enumerate(t):
                if x is not None:
                    tc[(u[0], ph)][a].append(x)
    res["target_costs"] = {f"{f}|{ph}": {a: {"reached": sum(not x["censored"] for x in v), "n": len(v),
                                             "blocks": float(np.mean([x["blocks"] for x in v])), "exposure": float(np.mean([x["exposure"] for x in v])),
                                             "cpu": float(np.mean([x["cpu"] for x in v]))} for a, v in d.items()} for (f, ph), d in tc.items()}
    res["criteria"] = crit
    res["cost_share"] = {a: {k: float(np.mean([S[u][a]["costs"].get(k, 0) / max(S[u][a]["cpu"], 1e-9) for u in units])) for k in S[units[0]][a]["costs"]} for a in arms}
    if null_path:
        N = json.load(open(null_path))["results"]
        nn = defaultdict(lambda: defaultdict(list))
        for r in N:
            s = summarize(r, None)
            nn[r["family"]][r["arm"]].append(s)
        res["null"] = {}
        for f, d in nn.items():
            res["null"][f] = {}
            for a, v in d.items():
                k = sum(x["certified"] > 0 for x in v)
                kl = sum(x["lu_adopt"] > 0 for x in v)
                n = len(v)
                from scipy.stats import beta
                res["null"][f][a] = {"lives": n, "lives_with_certification": k, "upper95_cert": float(beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0,
                                     "lives_with_learnuse": kl, "upper95_learnuse": float(beta.ppf(0.95, kl + 1, n - kl)) if kl < n else 1.0,
                                     "mean_certified": float(np.mean([x["certified"] for x in v]))}
    json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    r = main(*sys.argv[1:])
    for f, t in r["table"].items():
        print("==", f)
        for a, v in t.items():
            print("  ", a.ljust(13), " ".join(f"{k}={v[k]:.4g}" for k in ("nll", "exposure", "cpu", "updates", "trial_updates", "certified", "parented_certified", "useful_parented", "depth2plus", "lu_adopt", "route_blocks", "action_mse")))
    print(json.dumps(r["criteria"], indent=1))
    if "null" in r:
        print(json.dumps(r["null"], indent=1))
