"""S2 / S3 / S4 analysis -> analysis_f014o/S234_ANALYSIS.json + S234_SUMMARY.txt"""
import os, sys, json, glob, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); REPO = os.path.dirname(CODE)
sys.path.insert(0, os.path.join(CODE, "scripts_r013"))
from common13 import verdict, tci
RUNS = os.path.join(REPO, "runs_f014o"); OUT = os.path.join(REPO, "analysis_f014o")
Y = (3, 4, 5, 6)


def load(exp):
    d = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(RUNS, exp, "*.json")):
        if os.path.basename(f).count(".") != 1:
            continue
        r = json.load(open(f, encoding="utf-8")); d[r.get("arm", exp)][r["root"]] = r
    return d


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))


# ---------------------------------------------------------------------------------------------------------- S2
def probe_log(r, e, kinds, need=None):
    p = r["eras"][e]["probe"]; v = []
    for i, j in enumerate(Y):
        if p["kinds"][i] in kinds and (need is None or need(p["tasks"][i])):
            v.append(np.log(p["nmse"][str(j)]))
    return float(np.mean(v)) if v else None


def s2():
    d = load("s2"); o = dict(n={a: len(v) for a, v in d.items()}, per_era={}, pooled={}, slopes={}, family={}, difficulty={}, shift={})
    roots = sorted(set.intersection(*[set(v) for v in d.values()]))
    E = len(next(iter(d["lcn_full"].values()))["eras"])
    pairs = (("lcn_full", "lcn_fresh"), ("lcn_noshift", "lcn_fresh"), ("lcn_notemplate", "lcn_fresh"), ("lcn_full", "lcn_notemplate"), ("lcn_full", "lcn_noshift"))
    for kinds, tag in ((("new_new",), "new_new"), (("new_old",), "new_old"), (("new_new", "new_old"), "all")):
        for a, b in pairs:
            row = []
            for e in range(E):
                lr = [probe_log(d[a][r], e, kinds) - probe_log(d[b][r], e, kinds) for r in roots]
                row.append(verdict(lr))
            o["per_era"][f"{tag} {a}/{b}"] = [dict(era=e, ratio=x["ratio"], lo=x["lo"], hi=x["hi"], label=x["label"], wins=x["wins"]) for e, x in enumerate(row)]
    def pooled(a, b, eras, kinds, need=None):
        lr = []
        for r in roots:
            xa = [probe_log(d[a][r], e, kinds, need) for e in eras]; xb = [probe_log(d[b][r], e, kinds, need) for e in eras]
            pr = [(x, y) for x, y in zip(xa, xb) if x is not None and y is not None]
            if pr:
                lr.append(np.mean([x - y for x, y in pr]))
        return verdict(lr) if len(lr) >= 2 else None
    o["pooled"]["H1 new_new full/fresh eras4-7"] = pooled("lcn_full", "lcn_fresh", [4, 5, 6, 7], ("new_new",))
    o["pooled"]["H1 new_new full/fresh eras1-3"] = pooled("lcn_full", "lcn_fresh", [1, 2, 3], ("new_new",))
    o["pooled"]["H2 new_new full/notemplate eras2-7"] = pooled("lcn_full", "lcn_notemplate", [2, 3, 4, 5, 6, 7], ("new_new",))
    o["pooled"]["H3 all full/noshift regime-B eras"] = pooled("lcn_full", "lcn_noshift", [2, 4, 5, 7], ("new_new", "new_old"))
    o["pooled"]["H3 all full/noshift regime-A eras"] = pooled("lcn_full", "lcn_noshift", [1, 3, 6], ("new_new", "new_old"))
    o["pooled"]["new_old full/fresh eras1-7 (reuse)"] = pooled("lcn_full", "lcn_fresh", [1, 2, 3, 4, 5, 6, 7], ("new_old",))
    o["pooled"]["new_new noshift/fresh eras4-7"] = pooled("lcn_noshift", "lcn_fresh", [4, 5, 6, 7], ("new_new",))
    o["pooled"]["new_new notemplate/fresh eras4-7"] = pooled("lcn_notemplate", "lcn_fresh", [4, 5, 6, 7], ("new_new",))
    for a in ("lcn_full", "lcn_noshift", "lcn_notemplate"):
        s = []
        for r in roots:
            x = [e for e in range(1, E)]; y = [probe_log(d[a][r], e, ("new_new",)) - probe_log(d["lcn_fresh"][r], e, ("new_new",)) for e in x]
            s.append(np.polyfit(x, y, 1)[0])
        m, lo, hi = tci(s); o["slopes"][f"new_new log({a}/fresh) per era, eras1-7"] = dict(mean=m, lo=lo, hi=hi, n=len(s))
    notch = lambda t: "'N" in t
    nonotch = lambda t: "'N" not in t
    for a in ("lcn_full", "lcn_notemplate"):
        lr4 = []; lr67 = []; lr23 = []; lr67k = []
        for r in roots:
            x4 = probe_log(d[a][r], 4, ("new_new",), notch); f4 = probe_log(d["lcn_fresh"][r], 4, ("new_new",), notch)
            x67 = [probe_log(d[a][r], e, ("new_new",), notch) for e in (6, 7)]; f67 = [probe_log(d["lcn_fresh"][r], e, ("new_new",), notch) for e in (6, 7)]
            if x4 is not None and all(v is not None for v in x67 + f67):
                lr4.append(x4 - f4); lr67.append(np.mean(x67) - np.mean(f67))
            k23 = [probe_log(d[a][r], e, ("new_new",), nonotch) for e in (2, 3)]; g23 = [probe_log(d["lcn_fresh"][r], e, ("new_new",), nonotch) for e in (2, 3)]
            k67 = [probe_log(d[a][r], e, ("new_new",), nonotch) for e in (6, 7)]; g67 = [probe_log(d["lcn_fresh"][r], e, ("new_new",), nonotch) for e in (6, 7)]
            if all(v is not None for v in k23 + g23) and any(v is not None for v in k67):
                kk = [(x, y) for x, y in zip(k67, g67) if x is not None and y is not None]
                if kk:
                    lr23.append(np.mean(k23) - np.mean(g23)); lr67k.append(np.mean([x - y for x, y in kk]))
        o["family"][f"H4 notch {a}: era4 vs eras6-7"] = dict(era4=verdict(lr4) if len(lr4) > 1 else None, eras67=verdict(lr67) if len(lr67) > 1 else None,
                                                            paired_change=dict(zip(("mean", "lo", "hi"), tci(np.array(lr67) - np.array(lr4)))) if len(lr4) > 1 else None, n=len(lr4))
        o["family"][f"H5 K/R/D {a}: eras2-3 vs eras6-7"] = dict(eras23=verdict(lr23) if len(lr23) > 1 else None, eras67=verdict(lr67k) if len(lr67k) > 1 else None,
                                                               paired_change=dict(zip(("mean", "lo", "hi"), tci(np.array(lr67k) - np.array(lr23)))) if len(lr23) > 1 else None, n=len(lr23))
    for a in d:
        ex = [[np.mean([np.log(d[a][r]["eras"][e]["probe"]["nmse"][str(j)]) - np.log(d[a][r]["eras"][e]["probe"]["oracle"][str(j)]) for j in Y]) for e in range(E)] for r in roots]
        ex = np.array(ex); o["difficulty"][f"{a} probe nmse/oracle per era"] = [float(np.exp(x)) for x in ex.mean(0)]
        if a == "lcn_fresh":
            s = [np.polyfit(range(1, E), ex[i, 1:], 1)[0] for i in range(len(roots))]; m, lo, hi = tci(s)
            o["difficulty"]["H6 fresh/oracle slope eras1-7"] = dict(mean=m, lo=lo, hi=hi)
    for a in ("lcn_full",):
        det = collections.Counter(); mags = []
        for r in roots:
            for e in range(E):
                sh = d[a][r]["eras"][e].get("train", {}).get("shift") or {}
                reg = d[a][r]["eras"][e]["regime"]; det[(reg, bool(sh))] += 1
                if sh and "pole" in sh:
                    mags.append((reg, sh["pole"][0]))
        o["shift"][a] = dict(counts={f"regime{k[0]} shift={k[1]}": v for k, v in det.items()},
                             pole_shift_B=float(np.mean([m for g, m in mags if g == 1])) if any(g == 1 for g, m in mags) else None,
                             pole_shift_A=float(np.mean([m for g, m in mags if g == 0])) if any(g == 0 for g, m in mags) else None)
    o["cpu_per_chain"] = {a: float(np.mean([sum(e["probe"]["cpu_s"] + e.get("train", {}).get("cpu_s", 0) for e in r["eras"]) for r in v.values()])) for a, v in d.items()}
    return o


# ---------------------------------------------------------------------------------------------------------- S3
def s3():
    d = load("s3")["s3"]; o = {}
    for cond in ("linear", "nonlinear"):
        oc = {}
        for n in ("1", "2", "4"):
            rows = [r["cond"][cond]["n"][n] for r in d.values()]
            rec = {}
            for arm in ("kc_core", "kc_oracle", "kc_wrong_competitor", "kc_wrong_mid", "kc_wrong_off"):
                r2 = [x[arm]["loop_r2"] for x in rows if x[arm]["loop_r2"] is not None]; r2o = [x[arm]["once_r2"] for x in rows]
                rec[arm] = dict(r2_loop_median=float(np.median(r2)) if r2 else None, r2_once_median=float(np.median(r2o)), fired=float(np.mean([x[arm]["fired"] for x in rows])),
                                used=float(np.mean([x[arm]["used"] for x in rows])))
            for b in ("passive", "action_excess", "pca1"):
                rec[b] = dict(r2_median=float(np.median([x[b]["r2"] for x in rows])))
            best_base = [max(x["passive"]["r2"], x["action_excess"]["r2"], x["pca1"]["r2"]) for x in rows]
            core_r2 = [x["kc_core"]["once_r2"] for x in rows]
            rec["H1 frac kc_core R2 > best baseline R2"] = dict(frac=float(np.mean(np.array(core_r2) > np.array(best_base))), ci=wilson(int(np.sum(np.array(core_r2) > np.array(best_base))), len(rows)))
            fc = lambda x: x["free"]["chosen_nmse"]
            rec["H1 kc_core(once)/free_chosen"] = verdict([np.log(x["kc_core"]["once_nmse"]) - np.log(fc(x)) for x in rows])
            rec["kc_core(loop)/free_chosen"] = verdict([np.log(x["kc_core"]["loop_nmse"]) - np.log(fc(x)) for x in rows if x["kc_core"]["loop_nmse"] is not None])
            rec["H2 kc_core/kc_oracle (once)"] = verdict([np.log(x["kc_core"]["once_nmse"]) - np.log(x["kc_oracle"]["once_nmse"]) for x in rows])
            rec["H4 policy(wrong_competitor)/free_chosen"] = verdict([np.log(x["kc_wrong_competitor"]["policy_nmse"]) - np.log(fc(x)) for x in rows])
            rec["H4 policy(wrong_off)/free_chosen"] = verdict([np.log(x["kc_wrong_off"]["policy_nmse"]) - np.log(fc(x)) for x in rows])
            rec["policy(kc_core)/free_chosen"] = verdict([np.log(x["kc_core"]["policy_nmse"]) - np.log(fc(x)) for x in rows])
            rec["wrong_competitor(once)/kc_core(once) NMSE"] = verdict([np.log(x["kc_wrong_competitor"]["once_nmse"]) - np.log(x["kc_core"]["once_nmse"]) for x in rows])
            rec["oracle_s1 nmse median"] = float(np.median([x["oracle_s1"]["nmse"] for x in rows])); rec["free chosen counts"] = dict(collections.Counter(x["free"]["chosen"] for x in rows))
            oc[n] = rec
        dr = {}
        for k in next(iter(d.values()))["cond"][cond]["drift"]:
            fin = [r["cond"][cond]["drift"][k][-1]["err"] for r in d.values()]; init = [r["cond"][cond]["drift"][k][0]["err"] for r in d.values()]
            dr[k] = dict(final_err_median=float(np.median(fin)), final_err_mean=float(np.mean(fin)), first_err_mean=float(np.mean(init)),
                         frac_improved=float(np.mean(np.array(fin) < float(k.split("=")[1].split()[0]) - 1e-4)))
        oc["drift"] = dr; oc["p_core_abs_err_median"] = float(np.median([abs(r["cond"][cond]["p_core"] - r["world"]["poles"][1]) for r in d.values()]))
        o[cond] = oc
    return o


# ---------------------------------------------------------------------------------------------------------- S4
def s4():
    d = load("s4"); o = {}
    a = d.get("s4a", {}); oa = {}
    for delta in ("0.0", "0.02", "0.05", "0.1"):
        rows = [r["deltas"][delta]["res"] for r in a.values()]
        rec = {}
        for s in ("joint_true", "forced_tie", "separate", "lcn"):
            rec[s] = dict(R_err_mean=float(np.mean([np.mean(x[s]["R_err"]) for x in rows])), f3_nmse_geo=float(np.exp(np.mean([np.log(x[s]["nmse"]["5"]) for x in rows]))),
                          f1_nmse_geo=float(np.exp(np.mean([np.log(x[s]["nmse"]["3"]) for x in rows]))))
        lr = lambda s1, s2, key: verdict([np.log(np.mean(x[s1]["R_err"]) + 1e-6) - np.log(np.mean(x[s2]["R_err"]) + 1e-6) for x in rows]) if key == "R" else \
            verdict([np.log(x[s1]["nmse"][key]) - np.log(x[s2]["nmse"][key]) for x in rows])
        rec["R_err joint_true/separate"] = lr("joint_true", "separate", "R"); rec["R_err forced/joint_true"] = lr("forced_tie", "joint_true", "R")
        rec["f3 forced/joint_true"] = lr("forced_tie", "joint_true", "5"); rec["f1 forced/joint_true"] = lr("forced_tie", "joint_true", "3")
        rec["f3 lcn/joint_true"] = lr("lcn", "joint_true", "5"); rec["R_err lcn/joint_true"] = lr("lcn", "joint_true", "R")
        k = sum(x["lcn"]["untie"] for x in rows); rec["untie_rate"] = dict(rate=k / len(rows), ci=wilson(k, len(rows)), n=len(rows))
        oa[delta] = rec
    o["s4a"] = oa
    if "s4a2" in d:                                   # EXPLORATORY (D-11): minimal-relaxation search across cells
        b = d["s4a2"]; o2 = {}
        for delta in ("0.0", "0.02", "0.05", "0.1"):
            rows = [(b[r]["deltas"][delta], a[r]["deltas"][delta]["res"]) for r in b if r in a]
            ch = collections.Counter(x["choice"] for x, _ in rows); k = sum(x["correct"] for x, _ in rows)
            o2[delta] = dict(correct=k / len(rows), ci=wilson(k, len(rows)), choices=dict(ch),
                             f3_vs_joint_true=verdict([np.log(x["nmse"]["5"]) - np.log(y["joint_true"]["nmse"]["5"]) for x, y in rows]),
                             f3_vs_forced=verdict([np.log(x["nmse"]["5"]) - np.log(y["forced_tie"]["nmse"]["5"]) for x, y in rows]),
                             R_err_vs_joint_true=verdict([np.log(np.mean(x["R_err"]) + 1e-6) - np.log(np.mean(y["joint_true"]["R_err"]) + 1e-6) for x, y in rows]))
        o["s4a2_exploratory"] = o2
    for k in ("s4b", "s4c", "s4d", "s4e"):
        if k in d:
            res = next(iter(d[k].values()))["result"]
            if k == "s4d":
                comp = {}
                for cond, v in res.items():
                    for chart in ("pole", "tau"):
                        for m in ("param_msg", "fkp", "fedavg"):
                            comp[f"{cond} {chart} flm/{m} (abs err)"] = verdict(np.array(v[f"{chart}/flm"]["log_err"]) - np.array(v[f"{chart}/{m}"]["log_err"]))
                        comp[f"{cond} {chart} flm/own_only (abs err)"] = verdict(np.array(v[f"{chart}/flm"]["log_err"]) - np.array(v[f"{chart}/own_only"]["log_err"]))
                res = {c: {kk: {x: y for x, y in vv.items() if x != "log_err"} for kk, vv in v.items()} for c, v in res.items()}; res["paired"] = comp
            o[k] = res
    return o


def main():
    res = dict(S2=s2(), S3=s3(), S4=s4())
    json.dump(res, open(os.path.join(OUT, "S234_ANALYSIS.json"), "w"), indent=1, default=float)
    L = []
    s = res["S2"]; L.append(f"== S2 n={s['n']}")
    for k, v in s["pooled"].items():
        if v:
            L.append(f"  {k:45s} {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['wins']}/{v['n']} {v['label']}")
    for k, v in s["slopes"].items():
        L.append(f"  slope {k}: {v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]")
    for k in ("new_new lcn_full/lcn_fresh", "new_new lcn_full/lcn_notemplate", "all lcn_full/lcn_noshift", "new_old lcn_full/lcn_fresh"):
        L.append(f"  per-era {k}: " + " ".join(f"{x['ratio']:.2f}{'*' if x['label'] == 'SUPPORT' else ''}" for x in s["per_era"][k]))
    for k, v in s["family"].items():
        L.append(f"  {k}: " + json.dumps(v, default=float)[:400])
    L.append("  difficulty " + json.dumps(s["difficulty"], default=float)[:700]); L.append("  shift " + json.dumps(s["shift"], default=float)); L.append("  cpu " + json.dumps(s["cpu_per_chain"]))
    s = res["S3"]; L.append("== S3")
    for cond in ("linear", "nonlinear"):
        for n in ("1", "2", "4"):
            rec = s[cond][n]; L.append(f"  [{cond} n={n}] R2 core {rec['kc_core']['r2_once_median']:.2f} oracle {rec['kc_oracle']['r2_once_median']:.2f} wrongC {rec['kc_wrong_competitor']['r2_once_median']:.2f} wrongOff {rec['kc_wrong_off']['r2_once_median']:.2f} passive {rec['passive']['r2_median']:.2f} actx {rec['action_excess']['r2_median']:.2f} pca1 {rec['pca1']['r2_median']:.2f} | frac core>base {rec['H1 frac kc_core R2 > best baseline R2']['frac']:.2f}")
            for k in ("H1 kc_core(once)/free_chosen", "kc_core(loop)/free_chosen", "H2 kc_core/kc_oracle (once)", "policy(kc_core)/free_chosen", "H4 policy(wrong_competitor)/free_chosen", "H4 policy(wrong_off)/free_chosen", "wrong_competitor(once)/kc_core(once) NMSE"):
                v = rec[k]; L.append(f"      {k:45s} {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['wins']}/{v['n']} {v['label']}")
            L.append(f"      fired: wrongC {rec['kc_wrong_competitor']['fired']:.2f} wrongMid {rec['kc_wrong_mid']['fired']:.2f} wrongOff {rec['kc_wrong_off']['fired']:.2f} core {rec['kc_core']['fired']:.2f} | used: core {rec['kc_core']['used']:.2f} wrongC {rec['kc_wrong_competitor']['used']:.2f} wrongOff {rec['kc_wrong_off']['used']:.2f}")
        L.append(f"  [{cond}] drift " + json.dumps(s[cond]["drift"], default=float) + f" p_core err median {s[cond]['p_core_abs_err_median']:.4f}")
    s = res["S4"]; L.append("== S4a")
    for dl, rec in s["s4a"].items():
        L.append(f"  Delta={dl}: " + " ".join(f"{k}:Rerr {v['R_err_mean']:.4f} f3 {v['f3_nmse_geo']:.5f}" for k, v in rec.items() if isinstance(v, dict) and "R_err_mean" in v) + f" untie {rec['untie_rate']}")
        for k in ("R_err joint_true/separate", "R_err forced/joint_true", "f3 forced/joint_true", "f1 forced/joint_true", "f3 lcn/joint_true", "R_err lcn/joint_true"):
            v = rec[k]; L.append(f"      {k:28s} {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['wins']}/{v['n']} {v['label']}")
    for dl, rec in (s.get("s4a2_exploratory") or {}).items():
        L.append(f"  S4a2(exploratory) Delta={dl}: correct {rec['correct']:.2f} {rec['ci']} choices {rec['choices']} f3/joint_true {rec['f3_vs_joint_true']['ratio']:.3f} {rec['f3_vs_joint_true']['label']} f3/forced {rec['f3_vs_forced']['ratio']:.3f} {rec['f3_vs_forced']['label']}")
    for k in ("s4b", "s4c", "s4e"):
        L.append(f"== {k} " + json.dumps(s.get(k), default=float)[:2500])
    L.append("== s4d " + json.dumps({c: {kk: (round(vv["median_err"], 4), round(vv["coverage"], 2), vv["accept"]) for kk, vv in v.items()} for c, v in s["s4d"].items() if c != "paired"}, default=float))
    for k, v in s["s4d"]["paired"].items():
        L.append(f"      {k:40s} {v['ratio']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] {v['label']}")
    open(os.path.join(OUT, "S234_SUMMARY.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
