"""R007 analysis: registered experiments -> analysis_r007/R007_ANALYSIS.json (+ digest printed per experiment).
Unit = independent root / lifeline. Comparison = per-unit log ratio, t95 interval (kcloom.common.paired_log_ratio):
ratio < 1 means the first system has the lower error. Prequential metrics are Core-side (recorded before use).
usage: python scripts_r007/analyze_r007.py [EXP ...]   (default: every experiment with results)"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..")]
from kcloom.common import paired_log_ratio

RUNS = os.environ.get("R007_RUNS", os.path.join(HERE, "..", "..", "runs_r007"))
OUT = os.path.join(HERE, "..", "..", "analysis_r007")


def load(exp):
    R = []
    for f in sorted(glob.glob(os.path.join(RUNS, exp, "*.json"))):
        if not f.endswith(".FAILED.json"):
            R.append(json.load(open(f, encoding="utf-8")))
    return R


def plr(x, c):
    r = paired_log_ratio(x, c)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}


# ------------------------------------------------------------------ E1
def e1():
    R = load("E1"); out = {}
    modes = ("fresh", "fresh_adm1", "functional_h1", "functional_h10", "functional_mh", "functional_adapt")
    comps = [("functional_h10", "functional_h1"), ("functional_mh", "functional_h1"), ("functional_adapt", "functional_h1"),
             ("functional_h1", "fresh"), ("functional_h10", "fresh"), ("functional_adapt", "fresh"), ("fresh_adm1", "fresh")]
    for fam in ("pendfam", "polyfam", "permcomm", "permpoly"):
        rs = [r["result"] for r in R if r["job"]["fam"] == fam]
        if not rs:
            continue
        o = {}
        for part, lives in (("reuse", (1, 2, 3)), ("probe", (4,))):
            # prequential: per lifeline mean over lives and episodes of exp(log loss) at each horizon
            for hi, h in enumerate((1, 3, 10)):
                vals = {md: [np.mean([np.exp(np.mean([row[1 + hi] for row in r["lives"][li]["prequential"][md]])) for li in lives
                                      if r["lives"][li]["prequential"][md]]) for r in rs] for md in modes}
                o[f"{part}_preq_h{h}"] = {f"{a}/{b}": plr(vals[a], vals[b]) for a, b in comps}
            for ck in ("5", "20"):
                vals = {md: [np.mean([r["lives"][li]["ck"][ck][md]["mean"] for li in lives if md in r["lives"][li]["ck"].get(ck, {})]) for r in rs] for md in modes}
                o[f"{part}_nmse@{ck}"] = {f"{a}/{b}": plr(vals[a], vals[b]) for a, b in comps}
        lam = {}
        for r in rs:
            for li in (1, 2, 3):
                for h in r["lives"][li]["events"].get("prior", {}).get("rule_hist", []):
                    for rule in ("h1", "h10", "mh", "adapt"):
                        lam.setdefault(rule, []).append(h[rule])
        o["lambda_mean"] = {k: round(float(np.mean(v)), 3) for k, v in lam.items()}
        o["n"] = len(rs); o["wall_mean_s"] = round(float(np.mean([r["wall"] for r in rs])), 1)
        out[fam] = o
    return out


EXPS = dict(E1=e1)


def main():
    os.makedirs(OUT, exist_ok=True)
    P = os.path.join(OUT, "R007_ANALYSIS.json")
    A = json.load(open(P, encoding="utf-8")) if os.path.exists(P) else {}
    for exp in (sys.argv[1:] or list(EXPS)):
        if glob.glob(os.path.join(RUNS, exp, "*.json")):
            A[exp] = EXPS[exp](); print(exp, "analysed")
    json.dump(A, open(P, "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
    main()
