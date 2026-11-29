"""R004 verdicts with the R003 frozen rule family (registry/FROZEN_THRESHOLDS_P1.json):
effect = mean over roots of log(NMSE_X / NMSE_C); CI = bootstrap with Bonferroni over envs (alpha 0.05/n_env);
verdicts: 지지 (ratio<=0.8 & CI_hi<1) / 부분 지지 (CI_hi<1, ratio>0.8) / 개발 반증(우위 주장) (CI_lo>0.8) /
열세 (CI_lo>1) / 미결.  C = a named comparator or the best-median member of a comparator set.
Usage: verdict_r004.py RUN_DIR OUT_JSON [metric=auto_uniform] [stat=mean]"""
import os, sys, json, glob
import numpy as np

LOG08 = np.log(0.8)


def boot_ci(x, alpha, n_boot=8000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    r = np.random.default_rng(seed)
    bs = r.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def verdict(m, lo, hi):
    if not np.isfinite(m):
        return "자료 없음"
    if lo > 0:
        return "열세"
    if lo > LOG08:
        return "개발 반증(우위 주장)"
    if hi < 0 and m <= LOG08:
        return "지지"
    if hi < 0:
        return "부분 지지"
    return "미결"


def load(run_dir):
    R = []
    for f in sorted(glob.glob(os.path.join(run_dir, "raw_*.json"))):
        d = json.load(open(f))
        if d.get("status") == "OK":
            R.append(d)
    return R


def get(d, v, n, metric, stat):
    try:
        return float(d["results"][v][str(n)][metric][stat])
    except KeyError:
        return np.nan


def compare(R, X, comps, n, metric="auto_uniform", stat="mean", envs=None, alpha_div=None, xmetric=None):
    """X vs C (C = best-median comparator in `comps` per env). Returns dict env -> stats."""
    envs = envs or sorted({d["env"] for d in R})
    alpha = 0.05 / (alpha_div or len(envs))
    out = {}
    for env in envs:
        D = [d for d in R if d["env"] == env]
        if not D:
            continue
        med = {c: np.nanmedian([get(d, c, n, metric, stat) for d in D]) for c in comps}
        C = min(med, key=lambda c: med[c] if np.isfinite(med[c]) else np.inf)
        lx = []
        for d in D:
            a = get(d, X, n, xmetric or metric, stat); b = get(d, C, n, metric, stat)
            lx.append(np.log(max(a, 1e-12) / max(b, 1e-12)) if np.isfinite(a) and np.isfinite(b) else np.nan)
        m, lo, hi = boot_ci(lx, alpha)
        out[env] = dict(X=X, C=C, n=n, ratio=float(np.exp(m)), ci=[float(np.exp(lo)), float(np.exp(hi))], wins=int(np.nansum(np.array(lx) < 0)),
                        n_roots=int(np.isfinite(lx).sum()), verdict=verdict(m, lo, hi),
                        median_X=float(np.nanmedian([get(d, X, n, xmetric or metric, stat) for d in D])), median_C=float(med[C]))
    return out


def table(R, n, metric="auto_uniform", stat="mean"):
    envs = sorted({d["env"] for d in R}); vs = list(R[0]["results"].keys())
    T = {}
    for env in envs:
        D = [d for d in R if d["env"] == env]
        T[env] = {v: dict(median=float(np.nanmedian([get(d, v, n, metric, stat) for d in D])),
                          gmean=float(np.exp(np.nanmean([np.log(max(get(d, v, n, metric, stat), 1e-12)) for d in D])))) for v in vs}
        for v in vs:
            if any(f"model_{metric.split('_', 1)[1]}" in d["results"][v].get(str(n), {}) for d in D):
                mm = "model_" + metric.split("_", 1)[1]; sm = "sel_" + metric.split("_", 1)[1]
                T[env][v + "/model"] = dict(median=float(np.nanmedian([get(d, v, n, mm, stat) for d in D])),
                                            gmean=float(np.exp(np.nanmean([np.log(max(get(d, v, n, mm, stat), 1e-12)) for d in D]))))
                T[env][v + "/sel"] = dict(median=float(np.nanmedian([get(d, v, n, sm, stat) for d in D])),
                                          gmean=float(np.exp(np.nanmean([np.log(max(get(d, v, n, sm, stat), 1e-12)) for d in D]))))
    return T


if __name__ == "__main__":
    run_dir, out_json = sys.argv[1], sys.argv[2]
    metric = sys.argv[3] if len(sys.argv) > 3 else "auto_uniform"
    R = load(run_dir)
    meta = json.load(open(os.path.join(run_dir, "RUN_META.json")))
    res = dict(run_dir=os.path.basename(run_dir), n_raw=len(R), metric=metric, rule="R003 FROZEN_THRESHOLDS_P1 family", tables={}, verdicts={})
    for n in meta["checkpoints"]:
        res["tables"][n] = {st: table(R, n, metric, st) for st in ("mean", "item_median")}
    json.dump(res, open(out_json, "w"), ensure_ascii=False, indent=1)
    print("saved", out_json, len(R))
