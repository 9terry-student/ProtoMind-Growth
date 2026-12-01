"""S1 analysis: LCN-0 arms on R013 data replay + RKL-3 references read from runs_r013 (read-only).
python scripts_f014o/analyze_s1.py -> analysis_f014o/S1_ANALYSIS.json + S1_SUMMARY.txt"""
import os, sys, json, glob, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); REPO = os.path.dirname(CODE)
sys.path.insert(0, os.path.join(CODE, "scripts_r013"))
from common13 import verdict, tci
RUNS = os.path.join(REPO, "runs_f014o"); R13 = r"C:/Users/Home1/NOUS_R013/repo/runs_r013"; OUT = os.path.join(REPO, "analysis_f014o")
os.makedirs(OUT, exist_ok=True)


def load(path, exp):
    d = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(path, exp, "*.json")):
        if os.path.basename(f).count(".") != 1:
            continue
        r = json.load(open(f, encoding="utf-8")); d[r["arm"]][r["root"]] = r
    return d


def lg(r, lives, key="nmse_y_geo"):
    return float(np.mean([np.log(max(r["lives"][g][key], 1e-12)) for g in lives]))


def ratio(da, a, db, b, lives, key="nmse_y_geo", f=None):
    roots = sorted(set(da.get(a, {})) & set(db.get(b, {})))
    if len(roots) < 2:
        return None
    f = f or (lambda r, L: lg(r, L, key))
    v = verdict([f(da[a][r], lives) - f(db[b][r], lives) for r in roots]); v["roots"] = len(roots); return v


def excess(r, lives):
    return float(np.mean([np.log(r["lives"][g]["nmse_y_geo"]) - np.log(r["lives"][g]["oracle_geo"]) for g in lives]))


def paired(x, y):
    d = np.asarray(x, float) - np.asarray(y, float); m, lo, hi = tci(d); return dict(mean_a=float(np.mean(x)), mean_b=float(np.mean(y)), diff=m, lo=lo, hi=hi, n=len(d))


def rkl_precision(r, g):
    a = r["lives"][g].get("audit") or {}
    n = a.get("n_live_revs", 0); return 1 - a.get("false_revs", 0) / n if n else np.nan


def m_like(d, r13, name, L15, last):
    o = dict(n={a: len(v) for a, v in d.items()}, comp={}, excess={}, precision={}, cross={})
    arms = sorted(d)
    for a in arms:
        if a != "lcn":
            o["comp"][f"lcn/{a}"] = ratio(d, "lcn", d, a, L15)
            pass
    o["comp"]["lcn_rand/lcn_fresh"] = ratio(d, "lcn_rand", d, "lcn_fresh", L15) if "lcn_rand" in d else None
    for b in ("kal", "fresh", "kal_rand", "rkl2"):
        if b in r13:
            o["cross"][f"lcn/RKL3-{b}"] = ratio(d, "lcn", r13, b, L15)
    o["cross"]["lcn_fresh/RKL3-fresh"] = ratio(d, "lcn_fresh", r13, "fresh", L15) if "fresh" in r13 else None
    o["cross"]["RKL3 kal/fresh (R013)"] = ratio(r13, "kal", r13, "fresh", L15) if "fresh" in r13 else None
    o["cross"]["RKL3 kal/kal_rand (R013)"] = ratio(r13, "kal", r13, "kal_rand", L15) if "kal_rand" in r13 else None
    for a in arms:
        rs = d[a]; au = [rs[r]["lives"][last]["audit"] for r in sorted(rs)]
        o["precision"][a] = dict(values=float(np.nanmean([x["precision_values"] if x["precision_values"] is not None else np.nan for x in au])),
                                 current=float(np.nanmean([x["precision_current"] if x["precision_current"] is not None else np.nan for x in au])),
                                 live=float(np.nanmean([x["precision_live"] if x["precision_live"] is not None else np.nan for x in au])),
                                 n_values=float(np.mean([x["n_values"] for x in au])), false_values=float(np.mean([x["false_values"] for x in au])),
                                 ge3_true_found=int(sum(sum(x["true_found"].values()) >= 3 for x in au)), true_live_counts=dict(collections.Counter(k for x in au for k, v in x["live_true"].items() if v)))
    if "kal" in r13:
        roots = sorted(set(d["lcn"]) & set(r13["kal"]))
        o["precision"]["RKL3-kal"] = dict(values=float(np.nanmean([rkl_precision(r13["kal"][r], last) for r in roots])))
        o["precision"]["paired lcn-RKL3 (values)"] = paired([d["lcn"][r]["lives"][last]["audit"]["precision_values"] for r in roots], [rkl_precision(r13["kal"][r], last) for r in roots])
    if "lcn_nojoint" in d:
        roots = sorted(set(d["lcn"]) & set(d["lcn_nojoint"]))
        o["precision"]["paired lcn-nojoint (values)"] = paired([d["lcn"][r]["lives"][last]["audit"]["precision_values"] for r in roots], [d["lcn_nojoint"][r]["lives"][last]["audit"]["precision_values"] for r in roots])
    if "lcn_nocredit" in d:
        roots = sorted(set(d["lcn"]) & set(d["lcn_nocredit"]))
        o["precision"]["paired lcn-nocredit (values)"] = paired([d["lcn"][r]["lives"][last]["audit"]["precision_values"] for r in roots], [d["lcn_nocredit"][r]["lives"][last]["audit"]["precision_values"] for r in roots])
    # per-life lcn/fresh and slope
    if "lcn_fresh" in d:
        pl = []
        for g in range(len(next(iter(d["lcn"].values()))["lives"])):
            roots = sorted(set(d["lcn"]) & set(d["lcn_fresh"]))
            pl.append(verdict([np.log(d["lcn"][r]["lives"][g]["nmse_y_geo"]) - np.log(d["lcn_fresh"][r]["lives"][g]["nmse_y_geo"]) for r in roots]))
        o["per_life_lcn/fresh"] = pl
        s = [np.polyfit(np.array(L15, float), [np.log(d["lcn"][r]["lives"][g]["nmse_y_geo"]) - np.log(d["lcn_fresh"][r]["lives"][g]["nmse_y_geo"]) for g in L15], 1)[0]
             for r in sorted(set(d["lcn"]) & set(d["lcn_fresh"]))]
        m, lo, hi = tci(s); o["slope_lcn/fresh"] = dict(mean=m, lo=lo, hi=hi)
    # novelty split
    def split(r, novel):
        v = [np.log(r["lives"][g]["nmse"][str(j)]) for g in L15 for i, j in enumerate((3, 4, 5, 6)) if r["lives"][g]["novel"][i] == novel]
        return float(np.mean(v)) if v else None
    for nov in (True, False):
        roots = sorted(set(d["lcn"]) & set(d.get("lcn_fresh", {})))
        lr = [split(d["lcn"][r], nov) - split(d["lcn_fresh"][r], nov) for r in roots if split(d["lcn"][r], nov) is not None and split(d["lcn_fresh"][r], nov) is not None]
        o[f"novel={nov} lcn/fresh"] = verdict(lr) if len(lr) >= 2 else None
    o["cpu_per_chain"] = {a: float(np.mean([sum(l["cpu_s"] for l in r["lives"]) for r in v.values()])) for a, v in d.items()}
    o["excess_geo_nmse_over_oracle"] = {a: float(np.exp(np.mean([excess(r, L15) for r in v.values()]))) for a, v in d.items()}
    return o


TOLV = dict(delay=0, pole=0.03, pair=(0.03, 0.05), zero=0.06)


def true_of(t, u):
    return {"delay": [u["delta"]], "pole": [u["p"]], "pair": [u["rho"], u["theta"]], "zero": [u["rho"] * np.cos(u["theta"])]}.get(t)


def same(t, a, b):
    if t == "delay":
        return int(a[0]) == int(b[0])
    return all(abs(x - y) <= tt for x, y, tt in zip(a, b, np.atleast_1d(TOLV[t])))


def pooling_posthoc(d):
    """POST-HOC (not pre-registered): branches that pool >= 2 lives, split into pooling of lives whose TRUE values agree
    (coincidental sameness: unidentifiable without covariation, prop. 5) and pooling of lives whose true values differ
    (wrong-value pooling = false common principle)."""
    out = {}
    for a, rs in d.items():
        coinc, wrong, per = [], [], []
        for r in rs.values():
            types = {}
            for l in r["lives"]:
                for x in l["audit"]["detail"]:
                    types[x["cid"]] = x["type"]
            if a == "lcn_fresh":                         # cell ids restart every life: no cross-life cells exist
                coinc.append(0); wrong.append(0); continue
            br = collections.defaultdict(list)
            for l in r["lives"]:
                fin = {}
                for e in l["events"]:                    # final branch of the context after diagnosis
                    k = e.get("relax")
                    if k == "R1_branch":
                        fin[e["cell"]] = e.get("bid")
                    elif k in ("R5_reassign", "R5_edge", "R6_untie"):
                        fin[e["cell"]] = None
                    elif k in ("R4_drop_borrowed", "first_context"):
                        fin[e["cell"]] = 0
                for c, v in l["commits"].items():
                    b = fin[c] if c in fin else (v.get("branch") if v.get("branch") is not None else 0)
                    if b is not None:
                        br[(c, b)].append((l["life"], v["est"]))
            alive = {x["cid"] for x in r["lives"][-1]["audit"]["detail"]}
            nc = nw = 0
            for (c, b), ent in br.items():
                lives = sorted({g for g, _ in ent})
                if c not in alive or len(lives) < 2 or types.get(c) not in TOLV:
                    continue
                t = types[c]; tv = [true_of(t, r["lives"][g]["universe"]) for g in lives]
                if not any(same(t, est, true_of(t, r["lives"][g]["universe"])) for g, est in ent):
                    continue                             # junk cell: never the physical factor in any pooled context
                if all(same(t, tv[0], x) for x in tv[1:]):
                    nc += 1
                else:
                    nw += 1
            coinc.append(nc); wrong.append(nw)
        out[a] = dict(coincidental_mean=float(np.mean(coinc)), wrong_value_mean=float(np.mean(wrong)), wrong_per_chain=wrong, coincidental_per_chain=coinc)
    return out


def injection_posthoc(d):
    """POST-HOC: injected cells whose corrupted value happens to be TRUE in some life (R world: delta + 2 in lives 3-4)
    vs never-true injected cells; retirement by end of life 3 among never-true cells."""
    out = {}
    for a, rs in d.items():
        if not any("injected" in r["lives"][1] for r in rs.values()):
            continue
        n_true = n_never = ret_never = used_never = used_true_when_true = used_true_when_false = 0
        for r in rs.values():
            det1 = {x["cid"]: x for x in r["lives"][1]["audit"]["detail"]}
            for c in r["lives"][1]["injected"]:
                if c not in det1 or det1[c]["type"] not in TOLV:
                    continue
                t, v = det1[c]["type"], det1[c]["v"]
                truth = [same(t, v, true_of(t, l["universe"])) for l in r["lives"]]
                if any(truth[1:]):
                    n_true += 1
                    for g in range(1, len(r["lives"])):
                        if r["lives"][g]["injected"][c]["used"]:
                            used_true_when_true += int(truth[g]); used_true_when_false += int(not truth[g])
                else:
                    n_never += 1; ret_never += int(r["lives"][3]["injected"][c]["status"] == "retired" or bool(r["lives"][3]["injected"][c]["merged_into"]))
                    used_never += sum(int(r["lives"][g]["injected"][c]["used"]) for g in range(1, len(r["lives"])))
        out[a] = dict(injected_true_somewhere=n_true, injected_never_true=n_never, never_true_retired_by_life3=ret_never, never_true_used_lives=used_never,
                      true_cells_used_when_true=used_true_when_true, true_cells_used_when_false=used_true_when_false)
    return out


def n_extra(d, r13):
    o = {}
    for a in d:
        fs = []
        for r in d[a].values():
            det = r["lives"][5]["audit"]["detail"]; per = collections.defaultdict(list)
            for x in det:
                per[x["cid"]].append(x)
            fs.append(sum(1 for cid, xs in per.items() if xs[0]["scope"] != "local" and xs[0]["n_ctx"] > len(xs)))
        o[a] = dict(false_shared_mean=float(np.mean(fs)), per_chain=fs)
    if "kal" in r13:
        sc = [sum(1 for l in r["lives"] for e in (l.get("consolidate") or {}).get("events", []) if e["event"] == "shared_concept") for r in r13["kal"].values()]
        o["RKL3-kal shared_concept events"] = dict(mean=float(np.mean(sc)), per_chain=sc, total=int(sum(sc)))
    return o


def r_extra(d):
    o = {}
    for a, rs in d.items():
        rec = dict(chains=len(rs), delay_change_34=0, nondelay_change_34=0, reactivate_56=0, events=collections.Counter())
        inj = dict(retired_by_life3=0, used_lives=0, avail_lives=0, outcome=collections.Counter())
        for r in rs.values():
            types = {}
            for l in r["lives"]:
                for j, fs in l["structures"].items():
                    for f in fs:
                        for c, m, t, v in f["word"]:
                            types[c] = t
                        if f.get("gate"):
                            types[f["gate"][0]] = "delay"
            dl = ot = False
            for g in (3, 4):
                for e in r["lives"][g]["events"]:
                    k = e.get("relax")
                    if not k:
                        continue
                    rec["events"][k] += 1
                    if (e.get("type") or types.get(e.get("cell"))) == "delay":
                        dl = True
                    else:
                        ot = True
            re_ = any(v.get("kind") == "reactivate" and types.get(c) == "delay" for g in (5, 6) for c, v in r["lives"][g]["commits"].items())
            rec["delay_change_34"] += int(dl); rec["nondelay_change_34"] += int(ot); rec["reactivate_56"] += int(re_)
            if "injected" in r["lives"][1]:
                cids = list(r["lives"][1]["injected"])
                gone = all(r["lives"][3]["injected"][c]["status"] == "retired" for c in cids)
                inj["retired_by_life3"] += int(gone)
                for g in range(1, len(r["lives"])):
                    for c, v in r["lives"][g]["injected"].items():
                        if g == 1 or r["lives"][g - 1]["injected"][c]["status"] != "retired":
                            inj["avail_lives"] += 1; inj["used_lives"] += int(v["used"])
                for c in cids:
                    last = r["lives"][-1]["injected"][c]; ev = [x.get("relax") for l in r["lives"][1:] for x in l["injected"][c]["events"]]
                    inj["outcome"]["merged" if last["merged_into"] else ("retired_R4" if "R4_drop_borrowed" in ev else ("retired_unused" if last["status"] == "retired" else last["status"]))] += 1
        rec["events"] = dict(rec["events"])
        if inj["avail_lives"]:
            inj["outcome"] = dict(inj["outcome"]); rec["injection"] = inj
        o[a] = rec
    return o


def t_like(d, r13):
    o = dict(n={a: len(v) for a, v in d.items()}, comp={}, util={}, cross={})
    for n in ("1", "2", "4"):
        f = lambda r, L, n=n: np.log(r["children"][n]["nmse_y_geo"])
        for a, b in (("lcn_know", "lcn_fresh"), ("lcn_rand", "lcn_fresh"), ("lcn_corrupt", "lcn_fresh"), ("lcn_irr", "lcn_fresh"), ("lcn_know", "lcn_rand"),
                     ("lcn_know_nolineage", "lcn_fresh"), ("lcn_know", "lcn_know_nolineage")):
            if a in d and b in d:
                o["comp"][f"n{n} {a}/{b}"] = ratio(d, a, d, b, None, f=f)
        o.setdefault("excess", {})[f"n{n}"] = {a: float(np.exp(np.mean([np.log(r["children"][n]["nmse_y_geo"]) - np.log(r["children"][n]["oracle_geo"]) for r in v.values()]))) for a, v in d.items()}
        for a in d:
            o["util"][f"n{n} {a}"] = float(np.mean([np.mean(list(r["children"][n]["uses_parent"].values())) for r in d[a].values()]))
        for a, b in (("lcn_know", "kal_know"), ("lcn_fresh", "kal_fresh"), ("lcn_rand", "kal_rand")):
            if a in d and b in r13:
                o["cross"][f"n{n} {a}/RKL3-{b}"] = ratio(d, a, r13, b, None, f=f)
    return o


def ff_like(d, r13):
    o = dict(n={a: len(v) for a, v in d.items()}, comp={}, cross={})
    f = lambda r, L: float(np.mean([np.log(s["nmse_next_geo"]) for s in r["steps"]]))
    for a, b in (("lcn_know", "lcn_fresh"), ("lcn_rand", "lcn_fresh"), ("lcn_know", "lcn_rand")):
        if a in d and b in d:
            o["comp"][f"{a}/{b}"] = ratio(d, a, d, b, None, f=f)
            for e in range(4):
                o["comp"][f"{a}/{b} e={e + 2}"] = ratio(d, a, d, b, None, f=lambda r, L, e=e: np.log(r["steps"][e]["nmse_next_geo"]))
    for a, b in (("lcn_know", "kal_know"), ("lcn_fresh", "kal_fresh")):
        if a in d and b in r13:
            o["cross"][f"{a}/RKL3-{b}"] = ratio(d, a, r13, b, None, f=f)
    o["ff_code_mean"] = {a: float(np.mean([r["ff_code_nats"] for r in v.values()])) for a, v in d.items()}
    return o


def main():
    res = {}
    for exp, r13e, L, last in (("s1m", "m", [1, 2, 3, 4, 5], 5), ("s1n", "n", [1, 2, 3, 4, 5], 5), ("s1r", "r", [1, 2, 3, 4, 5, 6], 6)):
        d = load(RUNS, exp)
        if not d:
            continue
        r13 = load(R13, r13e); o = m_like(d, r13, exp, L, last)
        if exp == "s1n":
            o["false_shared"] = n_extra(d, r13); o["pooling_posthoc"] = pooling_posthoc(d)
        if exp == "s1r":
            o["revision_injection"] = r_extra(d); o["injection_posthoc"] = injection_posthoc(d)
            for name, (a, b, lives) in {"lcn/lcn_fresh (1-2)": ("lcn", "lcn_fresh", [1, 2]), "lcn/lcn_fresh (3-4)": ("lcn", "lcn_fresh", [3, 4]),
                                        "lcn/lcn_fresh (5-6)": ("lcn", "lcn_fresh", [5, 6]), "lcn/lcn_noctx (5-6)": ("lcn", "lcn_noctx", [5, 6]),
                                        "lcn_inj/lcn (1-3)": ("lcn_inj", "lcn", [1, 2, 3]), "lcn_nolineage_inj/lcn (1-3)": ("lcn_nolineage_inj", "lcn", [1, 2, 3])}.items():
                o["comp"][name] = ratio(d, a, d, b, lives)
            for name, (a, b, lives) in {"lcn/RKL3-kal (3-4)": ("lcn", "kal", [3, 4]), "lcn/RKL3-kal (5-6)": ("lcn", "kal", [5, 6]), "lcn_inj/RKL3-kal_inj (1-3)": ("lcn_inj", "kal_inj", [1, 2, 3])}.items():
                o["cross"][name] = ratio(d, a, r13, b, lives)
        res[exp] = o
    for exp, r13e, fn in (("s1t", "t", t_like), ("s1ff", "ff", ff_like)):
        d = load(RUNS, exp)
        if d:
            res[exp] = fn(d, load(R13, r13e))
    json.dump(res, open(os.path.join(OUT, "S1_ANALYSIS.json"), "w"), indent=1, default=float)
    lines = []
    for exp, o in res.items():
        lines.append(f"== {exp} n={o.get('n')}")
        for sec in ("comp", "excess", "cross"):
            for k, v in (o.get(sec) or {}).items():
                if v and "ratio" in v:
                    lines.append(f"  [{sec}] {k:38s} {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['wins']}/{v['n']} {v['label']}")
        for k in ("novel=True lcn/fresh", "novel=False lcn/fresh"):
            v = o.get(k)
            if v:
                lines.append(f"  {k:45s} {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['label']}")
        if "per_life_lcn/fresh" in o:
            lines.append("  per-life lcn/fresh " + " ".join(f"{x['ratio']:.2f}" for x in o["per_life_lcn/fresh"]) + f"  slope {o['slope_lcn/fresh']}")
        if exp == "s1t" and "excess" in o:
            lines.append("  excess nmse/oracle " + json.dumps(o["excess"], default=float)[:600])
        for k in ("precision", "false_shared", "pooling_posthoc", "revision_injection", "injection_posthoc", "util", "cpu_per_chain", "excess_geo_nmse_over_oracle", "ff_code_mean"):
            if k in o:
                lines.append(f"  {k}: " + json.dumps(o[k], default=float)[:1500])
    open(os.path.join(OUT, "S1_SUMMARY.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
