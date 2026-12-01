"""R012 analysis: per-unit log ratios with 95% t-intervals for K, Q, L. Reads runs_r012/<exp>/*.json (OK only).
python scripts_r012/analyze_r012.py  ->  analysis_r012/R012_ANALYSIS.json (+ printed summary)"""
import os, sys, json, glob, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import budget12 as B
from common12 import verdict, tci, geo
REPO = os.path.dirname(os.path.dirname(HERE)); OUT = os.path.join(REPO, "analysis_r012"); os.makedirs(OUT, exist_ok=True)
Y = ("3", "4", "5", "6")


def load(exp):
    R = []
    for f in sorted(glob.glob(os.path.join(B.RUNS, exp, "*.json"))):
        if os.path.basename(f).count(".") == 1:
            R.append(json.load(open(f, encoding="utf-8")))
    return R


def lr(a, b):
    return float(np.log(max(a, 1e-12)) - np.log(max(b, 1e-12)))


def comp(pairs):
    """pairs: list of (arm_value, ref_value) per unit -> verdict on log(arm/ref)."""
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if len(pairs) < 2:
        return None
    return verdict([lr(a, b) for a, b in pairs])


def analyze_k():
    R = load("k"); lives = collections.defaultdict(dict); parents = collections.defaultdict(list); res = {}
    for r in R:
        parents[r["root"]].append((r["group"], r["parent"]["lib_hash"], r["parent"]["nmse_y_geo"], r["parent"].get("mech")))
        for k, v in r["lives"].items():
            lives[r["root"]][k] = v
    roots = sorted(lives)
    res["n_roots"] = len(roots)
    det = {}
    for root, ps in parents.items():
        hs = {h for g, h, _, _ in ps if g != "c1"}; det[root] = len(hs) == 1
    res["parent_library_deterministic_all"] = all(det.values())
    mechs = [p[3] for root in parents for p in parents[root][:1] if p[3]]
    res["parent_mechanisms_formed"] = {m: sum(1 for x in mechs if x.get(m)) for m in ("D", "R", "K", "latch")}
    res["parent_nmse_y_geo_mean"] = float(np.mean([p[0][2] for p in parents.values()]))

    def val(root, key, j=None):
        v = lives[root].get(key)
        if not v or "nmse" not in v:
            return None
        return v["nmse_y_geo"] if j is None else v["nmse"][j]

    def cmp(arm, ref, n, j=None, ref_n=None):
        return comp([(val(r, f"{arm}_n{n}", j), val(r, f"{ref}_n{ref_n or n}", j)) for r in roots])
    T = {}
    for n in (1, 2, 4, 8, 32):
        T[f"know/fresh n{n}"] = cmp("know", "fresh", n); T[f"know/direct n{n}"] = cmp("know", "direct", n); T[f"fresh/direct n{n}"] = cmp("fresh", "direct", n)
        for j in Y:
            T[f"know/fresh n{n} y{j}"] = cmp("know", "fresh", n, j)
    for n in (1, 2, 4):
        for arm in ("rand", "corrupt"):
            T[f"{arm}/know n{n}"] = cmp(arm, "know", n); T[f"{arm}/fresh n{n}"] = cmp(arm, "fresh", n)
            for j in Y:
                T[f"{arm}/know n{n} y{j}"] = cmp(arm, "know", n, j)
        T[f"approx/know n{n}"] = cmp("approx", "know", n); T[f"approx/fresh n{n}"] = cmp("approx", "fresh", n)
        for j in Y:
            T[f"approx/know n{n} y{j}"] = cmp("approx", "know", n, j)
        T[f"irr_know/irr_fresh n{n}"] = cmp("irr_know", "irr_fresh", n); T[f"part_know/part_fresh n{n}"] = cmp("part_know", "part_fresh", n)
        for j in Y:
            T[f"part_know/part_fresh n{n} y{j}"] = cmp("part_know", "part_fresh", n, j)
            T[f"irr_know/irr_fresh n{n} y{j}"] = cmp("irr_know", "irr_fresh", n, j)
    for n in (1, 2):
        for arm in ("abl_D", "abl_R", "abl_K", "abl_latch", "noprior", "nogate", "nosnap"):
            T[f"{arm}/know n{n}"] = cmp(arm, "know", n)
            for j in Y:
                T[f"{arm}/know n{n} y{j}"] = cmp(arm, "know", n, j)
    res["tables"] = {k: v for k, v in T.items() if v is not None}
    # formation rates, CPU, candidates, admitted forms
    arms = sorted({k for r in roots for k in lives[r]})
    F = {}
    for a in arms:
        vs = [lives[r][a] for r in roots if a in lives[r] and "nmse" in lives[r][a]]
        if not vs:
            continue
        rec = dict(n=len(vs), nmse_y_geo=geo(v["nmse_y_geo"] for v in vs), cpu_s=float(np.mean([v["cpu_s"] for v in vs])))
        if "formation" in vs[0]:
            rec["formed"] = {j: sum(1 for v in vs if v["formation"][j]["formed"]) for j in Y}
            rec["n_cand"] = float(np.mean([v["n_cand"] for v in vs]))
            hows = collections.Counter(f["how"] for v in vs for fs in v["forms"].values() for f in fs)
            rec["hows"] = dict(hows)
            rec["stored_vs_working"] = dict(collections.Counter(f["status"] for v in vs for fs in v["forms"].values() for f in fs))
        F[a] = rec
    res["arms"] = F
    # experience to criterion: smallest n with NMSE_y <= 1.25 x fresh n32 (per root)
    E = {}
    for arm in ("know", "fresh", "direct"):
        ns = []
        for r in roots:
            ref = val(r, "fresh_n32")
            hit = [n for n in (1, 2, 4, 8, 32) if val(r, f"{arm}_n{n}") is not None and val(r, f"{arm}_n{n}") <= 1.25 * ref]
            ns.append(min(hit) if hit else 64)
        E[arm] = dict(median=float(np.median(ns)), mean_log2=float(np.mean(np.log2(ns))), per_root=ns)
    res["episodes_to_criterion"] = E
    # lifetime cost: parent CPU + child know CPU vs child fresh CPU (per n)
    pc = {r["root"]: r["parent"]["cpu_s"] for r in R if r["group"] == "a1"}
    LC = {}
    for n in (1, 2, 4, 8, 32):
        k = [lives[r][f"know_n{n}"]["cpu_s"] for r in roots if f"know_n{n}" in lives[r]]
        f = [lives[r][f"fresh_n{n}"]["cpu_s"] for r in roots if f"fresh_n{n}" in lives[r]]
        LC[f"n{n}"] = dict(child_know_cpu=float(np.mean(k)), child_fresh_cpu=float(np.mean(f)), parent_cpu=float(np.mean(list(pc.values()))))
    res["cpu"] = LC
    return res


def analyze_q(exp="q", arms=("snap", "nosnap")):
    R = load(exp); res = {}
    if not R:
        return None
    cats = collections.defaultdict(list)
    for r in R:
        for k, v in r["lives"].items():
            for j in Y:
                fl = v["forms"][j]
                lv = [f["level"] if f["status"] == "admitted" else f["status"] for f in fl]
                best = max([f.get("corr_true", 0.0) for f in fl] or [0.0])
                exact_delay = any(f["how"] == "delay" and f["status"] == "admitted" for f in fl)
                cats[(k, j)].append(dict(levels=lv, corr=best, exact_delay=exact_delay, nmse=v["nmse"][j]))
    S = {}
    for (k, j), xs in sorted(cats.items()):
        S[f"{k} y{j}"] = dict(n=len(xs), exact=sum(1 for x in xs if "exact" in x["levels"]), structured=sum(1 for x in xs if "structured" in x["levels"]),
                              approx=sum(1 for x in xs if "approx" in x["levels"]), working=sum(1 for x in xs if "working" in x["levels"]),
                              exact_delay=sum(1 for x in xs if x["exact_delay"]), corr_ge_095=sum(1 for x in xs if x["corr"] >= 0.95),
                              nmse_geo=geo(x["nmse"] for x in xs))
    res["forms"] = S
    T = {}
    pairs = [("snap", "nosnap")] + ([("real", "snap"), ("real", "nosnap")] if "real" in arms else [])
    for a1, a2 in pairs:
        for var in ("normal", "slow"):
            for n in (2, 8):
                T[f"{a1}/{a2} {var} n{n}"] = comp([(r["lives"][f"{var}_n{n}_{a1}"]["nmse_y_geo"], r["lives"][f"{var}_n{n}_{a2}"]["nmse_y_geo"]) for r in R])
                for j in Y:
                    T[f"{a1}/{a2} {var} n{n} y{j}"] = comp([(r["lives"][f"{var}_n{n}_{a1}"]["nmse"][j], r["lives"][f"{var}_n{n}_{a2}"]["nmse"][j]) for r in R])
    res["tables"] = T
    return res


def analyze_f():
    R = load("f"); res = {}
    if not R:
        return None
    C = collections.defaultdict(dict)
    for r in R:
        C[r["arm"]][r["root"]] = r
    T = {}
    for arm, ref in (("know_adapt", "know_uniform"), ("know_adapt", "know_habit"), ("know_adapt", "know_cycle"), ("know_adapt", "know_yoked"),
                     ("know_uniform", "know_habit"), ("fresh_adapt", "fresh_uniform"), ("know_adapt", "fresh_adapt"), ("know_uniform", "fresh_uniform")):
        roots = sorted(set(C.get(arm, {})) & set(C.get(ref, {})))
        T[f"{arm}/{ref}"] = comp([(C[arm][r]["nmse_y_geo"], C[ref][r]["nmse_y_geo"]) for r in roots])
        for j in Y:
            T[f"{arm}/{ref} y{j}"] = comp([(C[arm][r]["nmse"][j], C[ref][r]["nmse"][j]) for r in roots])
    res["tables"] = {k: v for k, v in T.items() if v is not None}
    res["arms"] = {arm: dict(nmse=geo(v["nmse_y_geo"] for v in d.values()), formed={j: sum(1 for v in d.values() if v["formation"][j]["formed"]) for j in Y},
                             policies=dict(collections.Counter(p for v in d.values() for p in v["policies"][1:])), cpu=float(np.mean([v["cpu_s"] for v in d.values()])))
                   for arm, d in C.items()}
    return res


def analyze_l():
    R = load("l"); res = {}
    if not R:
        return None
    C = collections.defaultdict(dict)
    for r in R:
        C[r["arm"]][r["root"]] = r["lives"]
    roots = sorted(set.intersection(*[set(v) for v in C.values()]))
    res["n_chains"] = len(roots)

    def m(arm, root, g, k="nmse_y_geo"):
        return C[arm][root][g][k]
    T = {}
    for arm, ref in (("carry", "fresh"), ("carry_nometa", "fresh"), ("rand", "fresh"), ("nosnap", "fresh"), ("carry", "carry_nometa"),
                     ("carry", "rand"), ("carry", "nosnap"), ("switch_carry", "switch_fresh")):
        if arm not in C or ref not in C:
            continue
        for g in range(5):
            T[f"{arm}/{ref} life{g}"] = comp([(m(arm, r, g), m(ref, r, g)) for r in roots])
        T[f"{arm}/{ref} lives1-4"] = comp([(geo(m(arm, r, g) for g in range(1, 5)), geo(m(ref, r, g) for g in range(1, 5))) for r in roots])
        T[f"{arm}/{ref} lives2-4"] = comp([(geo(m(arm, r, g) for g in range(2, 5)), geo(m(ref, r, g) for g in range(2, 5))) for r in roots])
        T[f"{arm}/{ref} CPU lives1-4"] = comp([(sum(m(arm, r, g, "cpu_s") for g in range(1, 5)), sum(m(ref, r, g, "cpu_s") for g in range(1, 5))) for r in roots])
    res["tables"] = {k: v for k, v in T.items() if v is not None}
    A = {}
    for arm in C:
        A[arm] = {f"life{g}": dict(nmse=geo(m(arm, r, g) for r in roots), cpu=float(np.mean([m(arm, r, g, "cpu_s") for r in roots])),
                                   n_cand=float(np.mean([m(arm, r, g, "n_cand") for r in roots])), lib_start=float(np.mean([m(arm, r, g, "lib_start") for r in roots])),
                                   reused=float(np.mean([m(arm, r, g, "reused_ops") for r in roots])), max_gen=float(np.mean([m(arm, r, g, "max_gen") for r in roots])),
                                   stage2=float(np.mean([m(arm, r, g, "stage2") for r in roots])), lazy=float(np.mean([m(arm, r, g, "lazy") for r in roots])),
                                   formed=float(np.mean([sum(1 for j in Y if C[arm][r][g]["formation"][j]["formed"]) for r in roots])))
                  for g in range(5)}
    res["arms"] = A
    return res


if __name__ == "__main__":
    exp_k = sys.argv[1] if len(sys.argv) > 1 else "k2"
    _load = load

    def load(exp, _l=_load):
        return _l(exp_k if exp == "k" else exp)
    globals()["load"] = load
    out = dict(K_exp=exp_k, K=analyze_k() if load("k") else None, Q=analyze_q(), Q2=analyze_q("q2", ("snap", "real", "nosnap")) if load("q2") else None,
               L=analyze_l(), F=analyze_f())
    json.dump(out, open(os.path.join(OUT, "R012_ANALYSIS.json" if exp_k == "k2" else f"R012_ANALYSIS_{exp_k.upper()}.json"), "w"), indent=1, default=float)
    for part in ("K", "Q", "Q2", "L", "F"):
        if out[part] and "tables" in out[part]:
            print("==", part)
            for k, v in out[part]["tables"].items():
                if v and ("y" not in k.split()[-1] or v["label"] in ("SUPPORT", "INFERIOR")):
                    print(f"  {k:34s} {v['ratio']:.3f} [{v['lo']:.3f},{v['hi']:.3f}] {v['wins']}/{v['n']} {v['label']}")
