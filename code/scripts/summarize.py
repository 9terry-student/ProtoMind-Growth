"""Summarize raw suite results from one or more run directories (read-only on raw files)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import boot_ci


def load(run_dirs):
    rows = []
    for d in run_dirs:
        for f in sorted(glob.glob(os.path.join(d, "raw_*.json"))):
            o = json.load(open(f, encoding="utf-8"))
            if o.get("status") == "OK":
                rows.append(o)
    return rows


def table(rows, metric="mean", seq="uniform", budgets=("10", "20", "40", "80")):
    envs = sorted(set(r["env"] for r in rows))
    out = {}
    for env in envs:
        R = [r for r in rows if r["env"] == env]
        models = list(R[0]["results"].keys())
        out[env] = {}
        for mdl in models:
            out[env][mdl] = {}
            for b in budgets:
                vals = [r["results"][mdl][b][f"auto_{seq}"][metric] for r in R if b in r["results"][mdl]]
                out[env][mdl][b] = float(np.median(vals)) if vals else None
            if mdl == "LOOM_full":
                for md in ("linear", "relift"):
                    out[env][f"LOOM_full[{md}]"] = {b: float(np.median([r["results"][mdl][b][f"{md}_{seq}"][metric] for r in R])) for b in budgets if b in R[0]["results"][mdl]}
    return out


def paired(rows, env, a, b, budget, metric="mean", seq="uniform"):
    R = [r for r in rows if r["env"] == env]
    la = np.array([np.log(r["results"][a][budget][f"auto_{seq}"][metric] + 1e-12) for r in R])
    lb = np.array([np.log(r["results"][b][budget][f"auto_{seq}"][metric] + 1e-12) for r in R])
    d = la - lb
    ci = boot_ci(d, seed=int(1000 + budget.__hash__() % 1000))
    ci["wins_a"] = int((d < 0).sum())
    return ci


if __name__ == "__main__":
    dirs = sys.argv[1:]
    rows = load(dirs)
    T = table(rows)
    for env, M in T.items():
        print("==", env, f"(n={sum(1 for r in rows if r['env']==env)})")
        for mdl, v in M.items():
            print(f"  {mdl:22s}", "  ".join(f"{b}:{(x if x is not None else float('nan')):.4f}" for b, x in v.items()))
    # LOOM structure and modes
    for r in rows:
        f = r["results"]["LOOM_full"]["80"]
        laws = r.get("laws", {}).get("80", [])
        print(r["env"], r["root"], f["mode"], f["d"], f["coords"][3:], "laws:", [(L["source"], round(L["ratio"], 4)) for L in laws])
