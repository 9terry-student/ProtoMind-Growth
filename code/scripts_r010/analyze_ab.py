"""A/B (+ G gradient arms, paired on the same roots / test sets) analysis -> analysis_r010/AB.json and a printed summary."""
import os, sys, json, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from stats10 import comp, fmt
REPO = os.path.dirname(os.path.dirname(HERE)); RUNS = os.path.join(REPO, "runs_r010")
OK_SHA = {"79e29ef10a478a3f", "b70e753119669b8d", "59f46a85f60681ff", "8cf9f32da046373f"}   # AB code; line-ending / job-order only variants
R = collections.defaultdict(dict); bad = []
for f in glob.glob(os.path.join(RUNS, "ab", "*.json")):
    if any(s in f for s in ("FAILED", "SOFTCAP", "KILLED")): continue
    r = json.load(open(f))
    if r.get("code_sha") not in OK_SHA:
        bad.append((r["id"], r.get("code_sha"))); continue
    R[(r["world"], r["ne"], r["arm"])][r["root"]] = r
for f in glob.glob(os.path.join(RUNS, "g", "*.json")):
    if any(s in f for s in ("FAILED", "SOFTCAP", "KILLED")): continue
    r = json.load(open(f)); R[(r["world"], r["ne"], r["arm"])][r["root"]] = r
HID = {"comp8h": ("gen1", "gen2", "gen3", "gen4", "side"), "tw": ("delay", "window", "osc", "hid", "hidprod")}
OUTSIDE = {"comp8h": {5, 7}, "tw": {3, 4, 5, 6}}; INSIDE = {"comp8h": {0, 1, 2, 3, 6}, "tw": {0, 1, 2}}
ARMS = ("cps0", "cps0T", "rkl", "rkl_raw", "rkl_nod", "direct", "gru", "rkl_g")
CONTRASTS = (("rkl", "cps0"), ("rkl", "cps0T"), ("rkl", "direct"), ("rkl", "rkl_raw"), ("rkl", "rkl_nod"), ("cps0T", "cps0"),
             ("rkl", "gru"), ("rkl_g", "rkl"), ("direct", "gru"))
out = dict(excluded_code_sha=bad, cells={})
for world in ("comp8h", "tw"):
    for ne in (64, 16, 8):
        cell = dict(arms={}, contrasts={})
        for arm in ARMS:
            d = R.get((world, ne, arm), {})
            if not d: continue
            row = dict(n=len(d), nmse_y_med=float(np.median([r["nmse_y_geo"] for r in d.values()])),
                       cpu_med=float(np.median([r["core_cpu_s"] for r in d.values()])))
            if arm not in ("direct", "gru"):
                row["formed"] = {h: int(sum(r["formation"][h]["formed"] for r in d.values())) for h in HID[world]}
                row["corr_med"] = {h: float(np.median([r["formation"][h]["corr"] for r in d.values()])) for h in HID[world]}
                kn = [r["knowledge"] for r in d.values()]
                row["created_ops_mean"] = float(np.mean([len(k["created_operators"]) for k in kn]))
                row["latents_mean"] = float(np.mean([len(k["latents"]) + len(k.get("grad_latents", {})) for k in kn]))
                ev = [e for k in kn for e in k["events"]]
                row["rep_events"] = dict(collections.Counter(e["outcome"] for e in ev))
            cell["arms"][arm] = row
        for a, b in CONTRASTS:
            da, db = R.get((world, ne, a), {}), R.get((world, ne, b), {})
            ks = sorted(set(da) & set(db))
            if len(ks) >= 3:
                cell["contrasts"][f"{a}/{b}"] = comp([da[k]["nmse_y_geo"] for k in ks], [db[k]["nmse_y_geo"] for k in ks])
        out["cells"][f"{world}_ne{ne}"] = cell
# H10-6 selectivity of the insufficiency trigger (rkl arms): admissions per (target, attempt) inside vs outside the grammar
sel = {}
for world in ("comp8h", "tw"):
    cnt = collections.Counter()
    for ne in (64, 16, 8):
        for r in R.get((world, ne, "rkl"), {}).values():
            for e in r["knowledge"]["events"]:
                grp = "outside" if e["target"] in OUTSIDE[world] else ("inside" if e["target"] in INSIDE[world] else "none")
                cnt[(grp, "attempt")] += 1
                if e["outcome"] in ("distilled", "latent"):
                    cnt[(grp, "admit")] += 1
    sel[world] = {g: dict(attempts=cnt[(g, "attempt")], admits=cnt[(g, "admit")], rate=cnt[(g, "admit")] / max(cnt[(g, "attempt")], 1))
                  for g in ("inside", "outside", "none")}
out["H10_6_selectivity"] = sel
json.dump(out, open(os.path.join(REPO, "analysis_r010", "AB.json"), "w"), indent=1)
print("excluded (code sha):", bad)
for k, cell in out["cells"].items():
    print("==", k)
    for arm, r in cell["arms"].items():
        extra = f" formed={r['formed']} ops={r['created_ops_mean']:.1f} lat={r['latents_mean']:.1f}" if "formed" in r else ""
        print(f"  {arm:8s} n={r['n']} y={r['nmse_y_med']:.4f} cpu={r['cpu_med']:.0f}{extra}")
    for c, v in cell["contrasts"].items():
        print(f"    {c:14s} {fmt(v)}")
print("H10-6", json.dumps(sel))
