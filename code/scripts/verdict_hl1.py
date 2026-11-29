"""Apply the frozen H-L1 / H-L4 rules (registry/FROZEN_THRESHOLDS_P1.json) to raw suite results.
Usage: python verdict_hl1.py OUT_JSON SEQ RUN_DIR [RUN_DIR ...]   (SEQ = uniform | alternating)"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import boot_ci, jdump

BASE = ("WindowRidge", "RFF", "ESN_S", "ESN_L")
LOG08, LOG125 = np.log(0.8), np.log(1.25)


def verdict(ci):
    if ci["mean"] <= LOG08 and ci["hi"] < 0:
        return "지지"
    if ci["lo"] > 0:
        return "LOOM 열세 (우위 주장 개발 반증)"
    if ci["lo"] > LOG08:
        return "개발 반증(우위 주장)"
    if ci["hi"] < 0:
        return "부분 지지"
    return "미결"


def metric_of(env):
    return "k1" if env == "chaos" else "mean"


def analyse(rows, seq="uniform", n_env=8, budgets=("10", "20", "40", "80"), focal="LOOM_full", alpha=0.05):
    out = {}
    envs = sorted(set(r["env"] for r in rows))
    a_adj = alpha / max(1, n_env)
    for env in envs:
        R = [r for r in rows if r["env"] == env]
        met = metric_of(env)
        out[env] = dict(n=len(R), metric=met, budgets={})
        for b in budgets:
            med = {m: float(np.median([r["results"][m][b][f"auto_{seq}"][met] for r in R])) for m in R[0]["results"] if b in R[0]["results"][m]}
            comp = min(BASE, key=lambda m: med[m])
            la = np.array([np.log(r["results"][focal][b][f"auto_{seq}"][met] + 1e-12) for r in R])
            lc = np.array([np.log(r["results"][comp][b][f"auto_{seq}"][met] + 1e-12) for r in R])
            ci = boot_ci(la - lc, seed=int(b) + 17, alpha=a_adj)
            ci["ratio_geo"] = float(np.exp(ci["mean"]))
            ci["wins"] = int((la < lc).sum())
            ent = dict(competitor=comp, medians=med, effect=ci, verdict=verdict(ci))
            # per-competitor effects (unadjusted 95%) for the full picture
            ent["vs_each"] = {}
            for m in BASE:
                lm = np.array([np.log(r["results"][m][b][f"auto_{seq}"][met] + 1e-12) for r in R])
                c2 = boot_ci(la - lm, seed=int(b) + 31)
                ent["vs_each"][m] = dict(geo_ratio=float(np.exp(c2["mean"])), lo=float(np.exp(c2["lo"])), hi=float(np.exp(c2["hi"])), wins=int((la < lm).sum()))
            # structure / cost
            ent["loom_mode_counts"] = {md: sum(1 for r in R if r["results"][focal][b].get("mode") == md) for md in ("linear", "relift")}
            ent["loom_d_median"] = float(np.median([r["results"][focal][b]["d"] for r in R]))
            ent["cpu_median"] = {m: float(np.median([r["results"][m][b]["cpu"] for r in R])) for m in med}
            ent["floats_median"] = {m: float(np.median([r["results"][m][b]["floats"] for r in R])) for m in med}
            out[env]["budgets"][b] = ent
    return out


if __name__ == "__main__":
    focal = "LOOM_full"
    args = sys.argv[1:]
    if args[0].startswith("--focal="):
        focal = args[0].split("=", 1)[1]; args = args[1:]
    outp, seq, dirs = args[0], args[1], args[2:]
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "raw_*.json"))):
            o = json.load(open(f, encoding="utf-8"))
            if o.get("status") == "OK":
                rows.append(o)
    res = analyse(rows, seq=seq, n_env=len(set(r["env"] for r in rows)), focal=focal)
    jdump(dict(source_runs=[os.path.basename(d) for d in dirs], seq=seq, focal=focal, rule="FROZEN_THRESHOLDS_P1.json H-L1", result=res), outp)
    for env, e in res.items():
        for b, ent in e["budgets"].items():
            c = ent["effect"]
            print(f"{env:12s} b{b:>2s} vs {ent['competitor']:11s} ratio {c['ratio_geo']:.3f} [{np.exp(c['lo']):.3f},{np.exp(c['hi']):.3f}] wins {c['wins']}/{e['n']}  -> {ent['verdict']}   modes {ent['loom_mode_counts']} d={ent['loom_d_median']}")
