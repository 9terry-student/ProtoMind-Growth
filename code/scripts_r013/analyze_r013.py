"""R013 analysis. python scripts_r013/analyze_r013.py [exp ...] -> analysis_r013/R013_ANALYSIS.json (+ summary text).
Unit = chain / universe root; per-unit log ratio of geometric-mean NMSE_y; 95% t-interval (common13.verdict)."""
import os, sys, json, glob, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common13 import verdict, tci
REPO = os.path.dirname(os.path.dirname(HERE)); RUNS = os.path.join(REPO, "runs_r013"); OUT = os.path.join(REPO, "analysis_r013")
os.makedirs(OUT, exist_ok=True)


def load(exp):
    d = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(RUNS, exp, "*.json")):
        if f.count(".") != 1:
            continue
        r = json.load(open(f, encoding="utf-8")); d[r["arm"]][r["root"]] = r
    return d


def lifegeo(r, lives, key="nmse_y_geo"):
    return float(np.exp(np.mean([np.log(max(r["lives"][g][key], 1e-12)) for g in lives if g < len(r["lives"])])))


def ratio(d, a, b, lives, f=lifegeo):
    roots = sorted(set(d.get(a, {})) & set(d.get(b, {})))
    if len(roots) < 2:
        return None
    lr = [np.log(f(d[a][r], lives)) - np.log(f(d[b][r], lives)) for r in roots]
    out = verdict(lr); out["roots"] = len(roots); return out


def cpu_ratio(d, a, b, lives):
    return ratio(d, a, b, lives, f=lambda r, L: float(np.mean([r["lives"][g]["cpu_s"] for g in L])))


def split_geo(r, lives, novel):
    v = [np.log(max(r["lives"][g]["nmse"][str(j)], 1e-12)) for g in lives for i, j in enumerate((3, 4, 5, 6)) if r["lives"][g]["novel"][i] == novel]
    return float(np.exp(np.mean(v))) if v else None


def ratio_split(d, a, b, lives, novel):
    lr = []
    for root in sorted(set(d.get(a, {})) & set(d.get(b, {}))):
        x, y = split_geo(d[a][root], lives, novel), split_geo(d[b][root], lives, novel)
        if x and y:
            lr.append(np.log(x) - np.log(y))
    return verdict(lr) if len(lr) >= 2 else None


def per_life(d, a, b, nl):
    out = []
    for g in range(nl):
        roots = sorted(set(d.get(a, {})) & set(d.get(b, {})))
        lr = [np.log(d[a][r]["lives"][g]["nmse_y_geo"]) - np.log(d[b][r]["lives"][g]["nmse_y_geo"]) for r in roots if g < len(d[a][r]["lives"])]
        out.append(verdict(lr) if len(lr) >= 2 else None)
    return out


def slope(d, a, b, lives):
    s = []
    for r in sorted(set(d.get(a, {})) & set(d.get(b, {}))):
        y = [np.log(d[a][r]["lives"][g]["nmse_y_geo"]) - np.log(d[b][r]["lives"][g]["nmse_y_geo"]) for g in lives]
        s.append(np.polyfit(np.array(lives, float), y, 1)[0])
    m, lo, hi = tci(s); return dict(mean=m, lo=lo, hi=hi, n=len(s))


RESTRUCT = ("refactor", "shared_concept", "chunk", "concept_power", "revision_identified", "promote", "reactivate", "split")


def audit_m(d, arm, last):
    rec = dict(chains=0, ge3_true_active=0, true_active_counts=collections.Counter(), false_live_revs=[], n_live_revs=[], restructure_chains=0,
               events=collections.Counter(), code_shrink=0, code_events=0, chunk_R=0, used_prev=[])
    for root, r in d.get(arm, {}).items():
        rec["chains"] += 1; a = r["lives"][last].get("audit") or {}
        at = a.get("active_true", {}); rec["true_active_counts"].update(k for k, v in at.items() if v)
        rec["ge3_true_active"] += int(sum(at.values()) >= 3); rec["false_live_revs"].append(a.get("false_revs", 0)); rec["n_live_revs"].append(a.get("n_live_revs", 0))
        rec["chunk_R"] += int(a.get("chunk_R", False)); ev = collections.Counter()
        for l in r["lives"]:
            c = l.get("consolidate")
            if not c:
                continue
            ev.update(e["event"] for e in c["events"])
            if any(e["event"] in RESTRUCT for e in c["events"]):
                rec["code_events"] += 1; rec["code_shrink"] += int(c["code_after"]["total"] < c["code_before"]["total"] - 1e-9)
            rec["used_prev"].append(l.get("used_prev_concepts", 0))
        rec["events"].update(ev); rec["restructure_chains"] += int(any(ev[k] for k in RESTRUCT))
    rec["true_active_counts"] = dict(rec["true_active_counts"]); rec["events"] = dict(rec["events"])
    rec["false_live_revs_mean"] = float(np.mean(rec["false_live_revs"])) if rec["false_live_revs"] else None
    rec["n_live_revs_mean"] = float(np.mean(rec["n_live_revs"])) if rec["n_live_revs"] else None
    rec["used_prev_concepts_mean"] = float(np.mean(rec["used_prev"])) if rec["used_prev"] else None
    return rec


def rev_stats(d, arm):
    rv = dict(chains=0, delay_revision_chains=0, other_revision_chains=0, reactivate_chains=0, events=collections.Counter(), detail=[])
    for root, r in d.get(arm, {}).items():
        rv["chains"] += 1; types = {}
        for l in r["lives"]:
            for x in (l.get("audit") or {}).get("rev_detail", []):
                types[x["cid"]] = x["type"]
        dl, ot, re_ = False, False, False
        for g in (3, 4):
            for e in r["lives"][g].get("consolidate", {}).get("events", []):
                if e["event"] in ("revision_identified", "promote"):
                    t = types.get(e.get("concept", e.get("cid")))
                    dl |= t == "delay"; ot |= t not in ("delay", None)
        for g in (5, 6):
            re_ |= any(e["event"] == "reactivate" for e in r["lives"][g].get("consolidate", {}).get("events", []))
        for l in r["lives"]:
            rv["events"].update(e["event"] for e in (l.get("consolidate") or {}).get("events", []))
        rv["delay_revision_chains"] += int(dl); rv["other_revision_chains"] += int(ot); rv["reactivate_chains"] += int(re_)
        rv["detail"].append(dict(root=root, delay_rev=dl, other_rev=ot, reactivate=re_))
    rv["events"] = dict(rv["events"]); return rv


def inj_stats(d, arm):
    inj = dict(chains=0, retired_within2=0, used_lives=0, inj_lives=0, detail=[])
    for root, r in d.get(arm, {}).items():
        inj["chains"] += 1; st = [r["lives"][g].get("injected_status") or {} for g in range(len(r["lives"]))]
        cids = sorted(st[1]) if len(st) > 1 else []
        ret = all(any(s.get(c) and all(x == "retired" for x in s[c]) for s in st[1:4]) for c in cids) if cids else False
        inj["retired_within2"] += int(ret)
        for g in range(1, len(r["lives"])):
            live = [c for c in cids if st[g].get(c) and not all(x == "retired" for x in st[g][c])] if g > 1 else cids
            inj["inj_lives"] += len(live); inj["used_lives"] += len([c for c in r["lives"][g].get("injected_used", []) if c in cids])
        inj["detail"].append(dict(root=root, status=st))
    return inj


def chain_exp(exp, nl, comps):
    d = load(exp); out = dict(n={a: len(v) for a, v in d.items()}, comparisons={}, per_life={}, cpu={})
    for name, (a, b, lives) in comps.items():
        out["comparisons"][name] = ratio(d, a, b, lives); out["cpu"][name] = cpu_ratio(d, a, b, lives)
    for a, b in (("kal", "fresh"), ("kal", "rkl2")):
        if a in d and b in d:
            out["per_life"][f"{a}/{b}"] = per_life(d, a, b, nl); out[f"slope_{a}/{b}_lives1-{nl-1}"] = slope(d, a, b, list(range(1, nl)))
    return d, out


def main(exps):
    res = json.load(open(os.path.join(OUT, "R013_ANALYSIS.json"), encoding="utf-8")) if os.path.exists(os.path.join(OUT, "R013_ANALYSIS.json")) else {}
    L15, L25 = [1, 2, 3, 4, 5], [2, 3, 4, 5]
    if "m" in exps:
        d, o = chain_exp("m", 6, {"kal/fresh": ("kal", "fresh", L15), "kal/rkl2": ("kal", "rkl2", L15), "kal/fresh_n4 (2-5)": ("kal", "fresh_n4", L25),
                                   "kal/kal_rand": ("kal", "kal_rand", L15), "kal_rand/fresh": ("kal_rand", "fresh", L15), "kal/kal_flat": ("kal", "kal_flat", L15),
                                   "kal/kal_norev": ("kal", "kal_norev", L15), "rkl2/fresh": ("rkl2", "fresh", L15), "fresh_n4/fresh": ("fresh_n4", "fresh", L15),
                                   "kal/fresh (life0)": ("kal", "fresh", [0])})
        o["novel"] = dict(kal_fresh=ratio_split(d, "kal", "fresh", L15, True), kal_fresh_repeat=ratio_split(d, "kal", "fresh", L15, False),
                          kal_rand_novel=ratio_split(d, "kal", "kal_rand", L15, True), rkl2_fresh_novel=ratio_split(d, "rkl2", "fresh", L15, True))
        o["audit_kal_life5"] = audit_m(d, "kal", 5); o["audit_kal_rand_life5"] = audit_m(d, "kal_rand", 5); o["audit_fresh_life5"] = audit_m(d, "fresh", 5)
        res["M"] = o
    if "l2" in exps:
        d, o = chain_exp("l2", 6, {"kal/fresh": ("kal", "fresh", L15), "kal/rkl2": ("kal", "rkl2", L15), "kal/fresh_n4 (2-5)": ("kal", "fresh_n4", L25),
                                    "rkl2/fresh": ("rkl2", "fresh", L15)})
        o["novel"] = dict(kal_fresh=ratio_split(d, "kal", "fresh", L15, True), kal_fresh_repeat=ratio_split(d, "kal", "fresh", L15, False))
        o["audit_kal_life5"] = audit_m(d, "kal", 5); res["L2"] = o
    if "n" in exps:
        d, o = chain_exp("n", 6, {"kal/fresh": ("kal", "fresh", L15), "kal/rkl2": ("kal", "rkl2", L15), "rkl2/fresh": ("rkl2", "fresh", L15)})
        o["audit_kal_life5"] = audit_m(d, "kal", 5); res["N"] = o
    if "r" in exps:
        d, o = chain_exp("r", 7, {"kal/kal_norev (5-6)": ("kal", "kal_norev", [5, 6]), "kal/fresh (3-4)": ("kal", "fresh", [3, 4]),
                                   "kal/kal_norev (3-4)": ("kal", "kal_norev", [3, 4]), "kal/rkl2 (3-4)": ("kal", "rkl2", [3, 4]),
                                   "kal/rkl2 (5-6)": ("kal", "rkl2", [5, 6]), "kal/fresh (5-6)": ("kal", "fresh", [5, 6]), "kal/fresh (1-2)": ("kal", "fresh", [1, 2]),
                                   "kal_inj/kal (1-3)": ("kal_inj", "kal", [1, 2, 3]), "rkl2_inj/rkl2 (1-3)": ("rkl2_inj", "rkl2", [1, 2, 3]),
                                   "kal_inj/fresh (1-3)": ("kal_inj", "fresh", [1, 2, 3])})
        o["revision"] = rev_stats(d, "kal"); o["injection"] = inj_stats(d, "kal_inj")
        res["R"] = o
    if "t" in exps:
        d = load("t"); o = dict(n={a: len(v) for a, v in d.items()}, comparisons={}, utilisation={})
        for n in ("1", "2", "4"):
            f = lambda r, L, n=n: r["children"][n]["nmse_y_geo"]
            for a, b in (("kal_know", "kal_fresh"), ("kal_rand", "kal_fresh"), ("kal_corrupt", "kal_fresh"), ("kal_irr", "kal_fresh"),
                         ("kal_rand_noincl", "kal_fresh"), ("kal_know_noincl", "kal_fresh"), ("kal_rand", "kal_rand_noincl"), ("kal_know", "kal_know_noincl"),
                         ("rkl2_know", "rkl2_fresh"), ("rkl2_rand", "rkl2_fresh"), ("kal_know", "rkl2_know"), ("kal_fresh", "rkl2_fresh"), ("kal_know", "kal_rand")):
                o["comparisons"][f"n{n} {a}/{b}"] = ratio(d, a, b, None, f=f)
            for a in d:
                u = [np.mean([v for v in r["children"][n]["uses_parent"].values()]) for r in d[a].values() if r["children"][n]["uses_parent"]]
                o["utilisation"][f"n{n} {a}"] = float(np.mean(u)) if u else None
        res["T"] = o
    if "rs" in exps:
        d = load("r"); d.update(load("rs")); o = dict(n={a: len(v) for a, v in d.items()}, comparisons={})
        for name, (a, b, L) in {"kal_strict/kal (1-6)": ("kal_strict", "kal", [1, 2, 3, 4, 5, 6]), "kal_strict/fresh (3-4)": ("kal_strict", "fresh", [3, 4]),
                                "kal_strict/fresh (5-6)": ("kal_strict", "fresh", [5, 6]), "kal_strict/kal_norev (5-6)": ("kal_strict", "kal_norev", [5, 6]),
                                "kal_strict/fresh (1-6)": ("kal_strict", "fresh", [1, 2, 3, 4, 5, 6]), "kal_strict_inj/kal_strict (1-3)": ("kal_strict_inj", "kal_strict", [1, 2, 3]),
                                "kal_strict_inj/kal_inj (1-3)": ("kal_strict_inj", "kal_inj", [1, 2, 3])}.items():
            o["comparisons"][name] = ratio(d, a, b, L)
        o["revision"] = rev_stats(d, "kal_strict"); o["injection"] = inj_stats(d, "kal_strict_inj"); res["RS"] = o
    if "ms" in exps:
        d = load("m"); d.update(load("ms")); o = dict(n={a: len(v) for a, v in d.items()}, comparisons={})
        for name, (a, b, L) in {"kal_strict/kal": ("kal_strict", "kal", L15), "kal_strict/fresh": ("kal_strict", "fresh", L15),
                                "kal_strict/kal_rand": ("kal_strict", "kal_rand", L15), "kal_strict/fresh_n4 (2-5)": ("kal_strict", "fresh_n4", L25)}.items():
            o["comparisons"][name] = ratio(d, a, b, L)
        o["novel"] = dict(kal_strict_fresh=ratio_split(d, "kal_strict", "fresh", L15, True))
        o["audit_kal_life5"] = audit_m(d, "kal_strict", 5); res["MS"] = o
    if "ff" in exps:
        d = load("ff"); o = dict(n={a: len(v) for a, v in d.items()}, comparisons={})
        f = lambda r, L: float(np.exp(np.mean([np.log(max(s["nmse_next_geo"], 1e-12)) for s in r["steps"]])))
        for a, b in (("kal_know", "kal_fresh"), ("kal_rand", "kal_fresh"), ("kal_know", "kal_rand")):
            o["comparisons"][f"{a}/{b} (next-episode, e=2..5)"] = ratio(d, a, b, None, f=f)
            for e in range(4):
                o["comparisons"][f"{a}/{b} e={e + 2}"] = ratio(d, a, b, None, f=lambda r, L, e=e: r["steps"][e]["nmse_next_geo"])
        o["ff_code_mean"] = {a: float(np.mean([r["ff_code_nats"] for r in v.values()])) for a, v in d.items()}
        res["FF"] = o
    if "x" in exps:
        d = load("x"); o = dict(n={a: len(v) for a, v in d.items()}, comparisons={}, constructs={})
        for n in ("2", "4"):
            for a, b in (("kalx_know", "kal_know"), ("kalx_know", "kalx_fresh"), ("kalx_rand", "kalx_fresh"), ("kalx_know", "kalx_rand")):
                o["comparisons"][f"n{n} {a}/{b}"] = ratio(d, a, b, None, f=lambda r, L, n=n: r["children"][n]["nmse_y_geo"])
                for j in ("3", "4", "5", "6"):
                    o["comparisons"][f"n{n} {a}/{b} y{j}"] = ratio(d, a, b, None, f=lambda r, L, n=n, j=j: r["children"][n]["nmse"][j])
            for a in d:
                cnt = collections.Counter()
                for r in d[a].values():
                    for j, fs in r["children"][n]["structures"].items():
                        cnt.update(("prod" if x.startswith("('prod'") else "evt_gate" if "'evt'" in x else "other") + f"_y{j}" for x in fs)
                o["constructs"][f"n{n} {a}"] = dict(cnt)
        res["X"] = o
    json.dump(res, open(os.path.join(OUT, "R013_ANALYSIS.json"), "w", encoding="utf-8"), indent=1, default=float)
    lines = []
    for ex, o in res.items():
        lines.append(f"== {ex} n={o.get('n')}")
        for k, v in (o.get("comparisons") or {}).items():
            if v:
                lines.append(f"  {k:34s} {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['wins']}/{v['n']} {v['label']}")
        for k in ("novel",):
            for kk, v in (o.get(k) or {}).items():
                if v:
                    lines.append(f"  novel:{kk:28s} {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['wins']}/{v['n']} {v['label']}")
        for k, v in o.items():
            if k.startswith("slope"):
                lines.append(f"  {k} {v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
        for k in ("per_life",):
            for kk, v in (o.get(k) or {}).items():
                lines.append(f"  per-life {kk}: " + " ".join(f"{x['ratio']:.2f}{'*' if x['label']=='SUPPORT' else ''}" if x else "-" for x in v))
        if "utilisation" in o:
            lines.append("  utilisation " + json.dumps({k: round(v, 2) for k, v in o["utilisation"].items() if v is not None}))
        for k in ("audit_kal_life5", "revision", "injection"):
            if k in o:
                lines.append(f"  {k}: " + json.dumps({kk: vv for kk, vv in o[k].items() if kk not in ("detail", "false_live_revs", "n_live_revs", "used_prev")}, default=float)[:900])
    open(os.path.join(OUT, "R013_SUMMARY.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:] or ["m", "l2", "n", "r", "t", "ff", "x", "rs", "ms"])
