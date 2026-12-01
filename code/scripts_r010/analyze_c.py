"""C analysis -> analysis_r010/C.json + printed summary."""
import os, sys, json, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from stats10 import comp, fmt
REPO = os.path.dirname(os.path.dirname(HERE)); RUNS = os.path.join(REPO, "runs_r010")
R = collections.defaultdict(dict); cens = []
led = {}
for ln in open(os.path.join(RUNS, "CPU_LEDGER.jsonl")):
    r = json.loads(ln)
    if r["exp"] == "c2": led[r["id"]] = r
for f in glob.glob(os.path.join(RUNS, "c2", "*.json")):
    if "KILLED" in f or "SOFTCAP" in f or "FAILED" in f:
        cens.append(os.path.basename(f)); continue
    r = json.load(open(f)); R[(r["ne"], r["arm"])][r["i"]] = r
l1 = {json.load(open(f))["root"]: json.load(open(f)) for f in glob.glob(os.path.join(RUNS, "c1", "*.json"))}
large = {i for i in range(8) if l1[975401 + i]["max_r009_size"] >= 4}
H = ("gen1", "gen2", "gen3", "gen4", "side")
out = dict(censored=cens, large_unit_lineages=sorted(large), cells={})
for ne in (16, 8):
    cell = dict(arms={}, contrasts={})
    for arm in ("cps0", "u_r009", "u_cost", "shuf_cost", "rkl", "rkl_ucost"):
        d = R.get((ne, arm), {})
        ids = [f"c2_{arm}_ne{ne}_{i}" for i in range(8)]
        cpu_all = [led[i]["cpu_s"] for i in ids if i in led]
        if not d and not cpu_all: continue
        cell["arms"][arm] = dict(n_ok=len(d), formed={h: int(sum(r["formation"][h]["formed"] for r in d.values())) for h in H},
                                 nmse_y_med=float(np.median([r["nmse_y_geo"] for r in d.values()])) if d else None,
                                 cpu_med=float(np.median(cpu_all)), cpu_max=float(max(cpu_all)), cpu_sum=float(sum(cpu_all)),
                                 cand_med=float(np.median([r["n_cand_evals"] for r in d.values()])) if d else None,
                                 large_lineages=dict(cpu=[led.get(f"c2_{arm}_ne{ne}_{i}", {}).get("cpu_s") for i in sorted(large)],
                                                     status=[led.get(f"c2_{arm}_ne{ne}_{i}", {}).get("status") for i in sorted(large)]))
    for a, b in (("u_cost", "cps0"), ("u_cost", "shuf_cost"), ("rkl_ucost", "rkl"), ("rkl", "cps0"), ("rkl_ucost", "u_cost"), ("u_r009", "u_cost")):
        da, db = R.get((ne, a), {}), R.get((ne, b), {})
        ks = sorted(set(da) & set(db))
        if len(ks) >= 3:
            cell["contrasts"][f"{a}/{b}"] = comp([da[k]["nmse_y_geo"] for k in ks], [db[k]["nmse_y_geo"] for k in ks])
            cell["contrasts"][f"{a}/{b} CPU"] = comp([da[k]["core_cpu_s"] for k in ks], [db[k]["core_cpu_s"] for k in ks])
    out["cells"][f"ne{ne}"] = cell
json.dump(out, open(os.path.join(REPO, "analysis_r010", "C.json"), "w"), indent=1)
print("censored", cens, "large-unit lineages", sorted(large))
for k, cell in out["cells"].items():
    print("==", k)
    for arm, r in cell["arms"].items():
        print(f"  {arm:9s} ok={r['n_ok']} formed={r['formed']} y={r['nmse_y_med']} cpu med/max={r['cpu_med']:.0f}/{r['cpu_max']:.0f} large={r['large_lineages']}")
    for c, v in cell["contrasts"].items():
        print(f"    {c:22s} {fmt(v)}")
