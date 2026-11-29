import json, glob, sys, numpy as np
d = sys.argv[1]; key = sys.argv[2] if len(sys.argv) > 2 else "uniform"; stat = sys.argv[3] if len(sys.argv) > 3 else "mean"
R = [json.load(open(f)) for f in sorted(glob.glob(d + "/raw_*.json"))]
R = [r for r in R if r.get("status") == "OK"]
envs = sorted({r["env"] for r in R})
for env in envs:
    D = [r for r in R if r["env"] == env]
    for n in D[0]["checkpoints"]:
        row = {}
        for v in D[0]["results"]:
            for pre in ("auto", "model", "sel"):
                vals = [r["results"][v][str(n)].get(f"{pre}_{key}", {}).get(stat) for r in D]
                vals = [x for x in vals if x is not None]
                if vals:
                    row[v + ("" if pre == "auto" else "/" + pre[0])] = np.exp(np.mean(np.log(np.maximum(vals, 1e-12))))
        print(env, n, f"n={len(D)}", " ".join(f"{k}={v:.4f}" for k, v in row.items()))
