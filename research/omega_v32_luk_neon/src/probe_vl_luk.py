"""Exploratory (post hoc, labelled): zero-update probe dR2 of a Revision's state on a task's first
train batch (fit) and first validation batch (score), against the measured V_L on that task (A001)."""
import json, sys
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
import ptload
from core_luk import BatchGraph, load_core_from_checkpoint
from nn_np import predict
from dual_luk import TASK_SID, task_make, V31
from oracle_luk import probe_features, resid, ridge_r2
from analyze_dual import contrasts

D = json.load(open("../runs/dualA001/dual.json"))
vl = defaultdict(list)
for r in D["results"]:
    vl[(r["key"], r["task"])].append(contrasts(r["arms"])["V_L_content"])
cache = {}
rows = []
for p in D["population"]:
    pt = ptload.load(f"{V31}/{p['run']}/{p['family']}__{p['root']}.pt")
    core = load_core_from_checkpoint(pt["arms"][p["arm"]], p["root"])
    rev = core.bank[p["key"]]
    for t in TASK_SID:
        tr = task_make(p["family"], p["root"], t, rev, 0, 0, 8)
        va = task_make(p["family"], p["root"], t, rev, 1, 0, 12)
        trb, vab = predict(rev.anchor, tr), predict(rev.anchor, va)
        ytr, wtr = resid(tr, trb); yva, wva = resid(va, vab)
        r0 = ridge_r2(probe_features(tr, None), ytr, wtr, probe_features(va, None), yva, wva)
        s_tr, s_va = BatchGraph(core.bank, tr).bus(p["key"]), BatchGraph(core.bank, va).bus(p["key"])
        r1 = ridge_r2(probe_features(tr, s_tr), ytr, wtr, probe_features(va, s_va), yva, wva)
        rows.append({"key": p["key"][:12], "root": p["root"], "family": p["family"], "task": t, "probe_dR2": r1 - r0,
                     "V_L_content": float(np.mean(vl[(p["key"], t)])), "V_P_birth": p["independent_anchor_gain"]})
pr = [r["probe_dR2"] for r in rows]; v = [r["V_L_content"] for r in rows]
un = [r for r in rows if r["task"] != "Q1_birth"]
rev_mean = defaultdict(lambda: [[], []])
for r in un:
    rev_mean[r["key"]][0].append(r["probe_dR2"]); rev_mean[r["key"]][1].append(r["V_L_content"])
a = [np.mean(x[0]) for x in rev_mean.values()]; b = [np.mean(x[1]) for x in rev_mean.values()]
neg = [r for r in un if r["V_L_content"] < -0.02]
out = {"label": "exploratory post hoc", "n_pairs": len(rows),
       "spearman_all_pairs": float(spearmanr(pr, v).correlation),
       "spearman_unexperienced_pairs": float(spearmanr([r["probe_dR2"] for r in un], [r["V_L_content"] for r in un]).correlation),
       "spearman_revision_means_unexp": float(spearmanr(a, b).correlation),
       "harmful_pairs_VL_lt_-0.02": len(neg), "harmful_pairs_flagged_probe_le_0": sum(r["probe_dR2"] <= 0 for r in neg),
       "useful_pairs_VL_ge_0.02": sum(r["V_L_content"] >= 0.02 for r in un),
       "useful_pairs_probe_gt_0": sum(r["probe_dR2"] > 0 for r in un if r["V_L_content"] >= 0.02),
       "rows": rows}
json.dump(out, open("../reports/probe_vs_VL_exploratory.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
