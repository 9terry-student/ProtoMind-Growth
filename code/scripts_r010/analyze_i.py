"""I analysis -> analysis_r010/I.json: identity / role preservation of representation-path knowledge across re-learning."""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
import numpy as np
rows = {"rkl": [], "rkl_nod": []}
for f in glob.glob(os.path.join(REPO, "runs_r010", "i", "i_*.json")):
    if any(s in f for s in ("KILLED", "FAILED", "SOFTCAP")): continue
    r = json.load(open(f)); rows[r["arm"]] += [dict(p, root=r["root"]) for p in r["pairs"]]
out = {}
for arm, ps in rows.items():
    for kind in ("operator", "latent"):
        q = [p for p in ps if p["kind"] == kind]
        if not q: continue
        rr = [p["role_ratio"] for p in q if p["role_ratio"] is not None]
        sig = [p["sig_corr"] for p in q]
        o = dict(n_pairs=len(q), roots=len({p["root"] for p in q}), sig_corr_med=float(np.median(sig)),
                 sig_corr_ge_0_95=float(np.mean([s >= 0.95 for s in sig])), role_ratio_med=float(np.median(rr)) if rr else None,
                 role_ge_0_9=float(np.mean([x >= 0.9 for x in rr])) if rr else None)
        kl = [p["kernel_rel_l2"] for p in q if "kernel_rel_l2" in p]
        if kl:
            o.update(kernel_rel_l2_med=float(np.median(kl)), same_operator_id=float(np.mean([p["same_operator_id"] for p in q if "same_operator_id" in p])))
        out[f"{arm}:{kind}"] = o
json.dump(dict(summary=out, pairs=rows), open(os.path.join(REPO, "analysis_r010", "I.json"), "w"), indent=1)
for k, v in out.items(): print(k, v)
