"""Registered analysis of LUK-DUAL-A001 (contracts/DUAL_UTILITY_CONTRACT.json)."""
from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict

import numpy as np

UNEXP = ("Q2_related_new", "Q3_unrelated", "Q4_changed", "Q5_novel")


def m18(a):
    return float(np.mean(a["held_nll"][1:]))


def signflip(x):
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return float("nan")
    obs = abs(x.mean())
    if n <= 20:
        cnt = sum(abs((x * np.array(s)).mean()) >= obs - 1e-15 for s in itertools.product((1, -1), repeat=n))
        return cnt / 2 ** n
    rng = np.random.default_rng(0)
    s = rng.choice((1, -1), size=(200000, n))
    return float((np.abs((s * x).mean(1)) >= obs - 1e-15).mean())


def boot_ci(x, f=np.mean, B=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    v = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.] * len(ps), 0.
    for k, i in enumerate(order):
        run = max(run, min(1., (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def contrasts(arms):
    c = {k: m18(v) for k, v in arms.items()}
    out = {"V_L_S": c["A_base"] - c["A_S"], "V_L_content": min(c["A_rand"], c["A_shuf"]) - c["A_S"],
           "V_L_vs_rand": c["A_rand"] - c["A_S"], "V_L_vs_shuf": c["A_shuf"] - c["A_S"],
           "V_L_P": c["A_base"] - c["A_P"], "state_beyond_prediction": c["A_P"] - c["A_PS"],
           "interaction": (c["A_base"] - c["A_S"]) - (c["A_P"] - c["A_PS"]),
           "V_L_scratch": c["Z_base"] - c["Z_S"], "V_L_scratch_content": min(c["Z_rand"], c["Z_shuf"]) - c["Z_S"],
           "final8_S": arms["A_base"]["held_nll"][-1] - arms["A_S"]["held_nll"][-1],
           "preq_S": float(np.mean(arms["A_base"]["preq"]) - np.mean(arms["A_S"]["preq"])),
           "action_S": arms["A_base"]["action_mse"] - arms["A_S"]["action_mse"],
           "cert_base": arms["A_base"]["first_cert_age"] is not None, "cert_S": arms["A_S"]["first_cert_age"] is not None,
           "cpu_base": arms["A_base"]["cpu"], "cpu_S": arms["A_S"]["cpu"]}
    if "A_anc" in arms:
        out["anc_minus_S"] = c["A_anc"] - c["A_S"]
        out["V_L_anc"] = c["A_base"] - c["A_anc"]
    tgt = arms["A_base"]["held_nll"][-1]
    hit = next((k for k in range(1, 9) if arms["A_S"]["held_nll"][k] <= tgt), None)
    out["blocks_to_base_final_S"] = hit
    return out


def main(path, out):
    D = json.load(open(path))
    pop = {p["key"]: p for p in D["population"]}
    per = defaultdict(lambda: defaultdict(list))   # key -> contrast -> list over (task, seed)
    pertask = defaultdict(lambda: defaultdict(list))
    vp_task = defaultdict(lambda: defaultdict(list))
    for r in D["results"]:
        c = contrasts(r["arms"])
        for k, v in c.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None:
                pertask[(r["key"], r["task"])][k].append(v)
                if r["task"] in UNEXP:
                    per[r["key"]][k].append(v)
        vp_task[(r["key"], r["task"])]["anchor"].append(r["vp_task"]["anchor_gain"])
        vp_task[(r["key"], r["task"])]["final"].append(r["vp_task"]["final_backbone_gain"])
        for k in ("cert_base", "cert_S", "blocks_to_base_final_S"):
            pertask[(r["key"], r["task"])][k + "_raw"].append(c[k])
    revs = []
    for key, d in per.items():
        p = pop[key]
        row = {"key": key[:12], "run": p["run"], "family": p["family"], "root": p["root"], "depth": p["depth"],
               "kind": p["kind"], "birth": p["birth"], "certified": p["certified"],
               "V_P_birth": p["independent_anchor_gain"],
               "V_P_tasks_anchor": float(np.mean([vp_task[(key, t)]["anchor"][0] for t in UNEXP])),
               "V_P_tasks_final": float(np.mean([vp_task[(key, t)]["final"][0] for t in UNEXP]))}
        for k, v in d.items():
            arr = np.asarray(v)
            row[k] = float(arr.mean())
            if k in ("V_L_content", "V_L_S", "V_L_scratch_content"):
                se = arr.std(ddof=1) / np.sqrt(len(arr))
                row[k + "_ci"] = [float(arr.mean() - 1.96 * se), float(arr.mean() + 1.96 * se)]
        revs.append(row)
    roots = defaultdict(list)
    for r in revs:
        roots[(r["run"], r["family"], r["root"])].append(r)
    keys = ["V_L_S", "V_L_content", "V_L_vs_rand", "V_L_vs_shuf", "V_L_P", "state_beyond_prediction", "interaction",
            "V_L_scratch", "V_L_scratch_content", "final8_S", "preq_S", "action_S"]
    rootmean = {k: [float(np.mean([r[k] for r in rs])) for rs in roots.values()] for k in keys}
    summary = {k: {"mean": float(np.mean(v)), "ci": boot_ci(v), "p_signflip": signflip(v),
                   "positive_roots": int(sum(x > 0 for x in v)), "n_roots": len(v)} for k, v in rootmean.items()}
    prim = ["V_L_content", "state_beyond_prediction", "V_L_scratch_content"]
    adj = holm([summary[k]["p_signflip"] for k in prim])
    for k, a in zip(prim, adj):
        summary[k]["p_holm"] = a
    # DU-2 dissociation
    vp = np.array([r["V_P_birth"] for r in revs])
    vl = np.array([r["V_L_content"] for r in revs])
    rho = spearman(vp, vl)
    rkeys = list(roots)
    rng = np.random.default_rng(1)
    bs = []
    for _ in range(4000):
        pick = [rkeys[i] for i in rng.integers(0, len(rkeys), len(rkeys))]
        sel = [r for k in pick for r in roots[k]]
        if len(sel) > 3 and len(set(r["V_P_birth"] for r in sel)) > 2:
            bs.append(spearman([r["V_P_birth"] for r in sel], [r["V_L_content"] for r in sel]))
    cell1 = [r["key"] for r in revs if r["V_P_birth"] < 0.012 and r["V_L_content"] >= 0.02 and r["V_L_content_ci"][0] > 0]
    cell2 = [r["key"] for r in revs if r["V_P_birth"] >= 0.012 and r["V_L_content_ci"][1] < 0.01]
    du = {"DU-1": summary["V_L_content"]["mean"] >= 0.01 and summary["V_L_content"]["p_holm"] < 0.05,
          "DU-2": (np.percentile(bs, 97.5) < 0.6) and len(cell1) >= 2 and len(cell2) >= 2,
          "DU-3": summary["state_beyond_prediction"]["mean"] >= 0.01 and summary["state_beyond_prediction"]["p_holm"] < 0.05,
          "DU-Z": summary["V_L_scratch_content"]["mean"] >= 0.01 and summary["V_L_scratch_content"]["p_holm"] < 0.05,
          "falsified": summary["V_L_content"]["mean"] <= 0 or (np.percentile(bs, 2.5) >= 0.8 and not cell1 and not cell2)}
    # per task descriptive (revision means over seeds, then root means)
    task_tab = {}
    for t in ("Q1_birth",) + UNEXP:
        rr = defaultdict(list)
        for (key, tt), d in pertask.items():
            if tt == t:
                p = pop[key]
                rr[(p["run"], p["family"], p["root"])].append({k: float(np.mean(d[k])) for k in keys})
        task_tab[t] = {k: {"mean": float(np.mean([np.mean([x[k] for x in v]) for v in rr.values()])),
                           "p": signflip([np.mean([x[k] for x in v]) for v in rr.values()])} for k in
                       ("V_L_S", "V_L_content", "V_L_P", "state_beyond_prediction", "V_L_scratch_content", "action_S")}
    # certification-rule incidence and blocks-to-target (descriptive)
    cert = {"base": float(np.mean([x for (k, t), d in pertask.items() if t in UNEXP for x in d["cert_base_raw"]])),
            "S": float(np.mean([x for (k, t), d in pertask.items() if t in UNEXP for x in d["cert_S_raw"]]))}
    btt = [x for (k, t), d in pertask.items() if t in UNEXP for x in d["blocks_to_base_final_S_raw"]]
    kind_tab = {kd: {k: float(np.mean([r[k] for r in revs if r["kind"] == kd])) for k in ("V_P_birth", "V_L_content", "V_L_scratch_content")} | {"n": sum(r["kind"] == kd for r in revs)} for kd in set(r["kind"] for r in revs)}
    depth_tab = {dp: {k: float(np.mean([r[k] for r in revs if r["depth"] == dp])) for k in ("V_P_birth", "V_L_content", "V_L_S")} | {"n": sum(r["depth"] == dp for r in revs)} for dp in sorted(set(r["depth"] for r in revs))}
    du = {k: bool(v) for k, v in du.items()}
    res = {"n_revisions": len(revs), "n_roots": len(roots), "summary_root_level": summary, "criteria": du,
           "spearman_VP_VL": rho, "spearman_cluster_boot_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "dissociation_cell1_lowVP_highVL": cell1, "dissociation_cell2_highVP_noVL": cell2,
           "spearman_VPtask_VL": spearman([r["V_P_tasks_anchor"] for r in revs], vl),
           "per_task": task_tab, "certification_rule_incidence_unexp": cert,
           "blocks_to_base_final_S": {"reached": sum(x is not None for x in btt), "n": len(btt),
                                      "median_reached": float(np.median([x for x in btt if x is not None])) if any(x is not None for x in btt) else None},
           "by_kind": kind_tab, "by_depth": depth_tab, "revisions": revs}
    json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    r = main(sys.argv[1], sys.argv[2])
    print(json.dumps({k: v for k, v in r.items() if k not in ("revisions", "per_task")}, indent=1))
