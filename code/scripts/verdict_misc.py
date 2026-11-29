"""Frozen-rule analysis for H-L8 (laws), H-L3 (ALIGN) and H-L5/H-L7 (library). Read-only on raw files.
Usage: python verdict_misc.py laws|sensor|library OUT_JSON RUN_DIR [...]"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loom0.util import boot_ci, jdump

LOG08 = np.log(0.8)


def verdict(ci):
    if ci["mean"] <= LOG08 and ci["hi"] < 0:
        return "지지"
    if ci["lo"] > 0:
        return "열세 (우위 주장 개발 반증)"
    if ci["lo"] > LOG08:
        return "개발 반증(우위 주장)"
    if ci["hi"] < 0:
        return "부분 지지"
    return "미결"


def raws(dirs, pat="raw_*.json"):
    out = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, pat))):
            o = json.load(open(f, encoding="utf-8"))
            if o.get("status", "OK") == "OK":
                out.append(o)
    return out


def laws(dirs):
    rows = raws(dirs)
    res = {}
    for src in ("LAW_LIFT_deg2", "LIVE"):
        tab = {}
        for r in rows:
            for ck in ("40", "80"):
                for L in r.get("laws", {}).get(ck, []):
                    if L["source"] != src:
                        continue
                    t = tab.setdefault(r["env"], dict(tests=0, supported=0, ratios=[]))
                    t["tests"] += 1; t["supported"] += int(L["ratio"] < 0.05); t["ratios"].append(L["ratio"])
        for env, t in tab.items():
            t["median_ratio"] = float(np.median(t["ratios"])); t["rate"] = t["supported"] / t["tests"]; del t["ratios"]
        null = [t for e, t in tab.items() if e != "conserve"]
        fd = sum(t["supported"] for t in null) / max(1, sum(t["tests"] for t in null))
        det = tab.get("conserve", dict(rate=float("nan")))["rate"]
        res[src] = dict(per_env=tab, false_discovery_rate=fd, detection_rate_conserve=det,
                        verdict=("지지" if (fd <= 0.05 and det >= 0.90) else ("개발 반증" if det < 0.90 or fd > 0.05 else "미결")))
    # law coefficients in the conserving world: closeness to ||s||^2 (evaluator-only comparison)
    cos = []
    for r in rows:
        if r["env"] != "conserve":
            continue
        for L in r["laws"].get("80", []):
            if L["source"] == "LAW_LIFT_deg2":
                w = np.array(L["w"]); tgt = np.array([1.0 if s in ("prod(o0,o0)", "prod(o1,o1)", "prod(o2,o2)") else 0.0 for s in L["sigs"]])
                cos.append(abs(w @ tgt) / (np.linalg.norm(w) * np.linalg.norm(tgt)))
    res["conserve_cos_to_true_form"] = dict(min=float(min(cos)) if cos else None, median=float(np.median(cos)) if cos else None, n=len(cos))
    return res


def sensor(dirs):
    rows = raws(dirs)
    envs = sorted(set(r["env"] for r in rows))
    n_tests = len(envs) * 4
    out = {}
    for env in envs:
        R = [r for r in rows if r["env"] == env]
        out[env] = {}
        for nt in ("1", "2", "5", "10"):
            eq = [r["cases"]["equivalent"][nt] for r in R]
            ne = [r["cases"]["nonequivalent"][nt] for r in R]
            cands = ("LOOM_relearn", "LOOM_relearn_lib", "WindowRidge", "RFF", "ESN_S")
            med = {}
            for c in cands:
                v = [x[c]["mean"] for x in eq if isinstance(x.get(c), dict) and "mean" in x[c]]
                med[c] = float(np.median(v)) if len(v) == len(eq) else np.inf
            comp = min(cands, key=lambda c: med[c])
            d = np.array([np.log(x["ALIGN_gated"]["mean"] + 1e-12) - np.log(x[comp]["mean"] + 1e-12) for x in eq])
            ci = boot_ci(d, seed=int(nt) + 5, alpha=0.05 / n_tests)
            dn = np.array([np.log(x["ALIGN_gated"]["mean"] + 1e-12) - np.log(x[comp]["mean"] + 1e-12) if isinstance(x.get(comp), dict) else np.nan for x in ne])
            out[env][nt] = dict(competitor=comp, medians=med, effect=ci, geo_ratio=float(np.exp(ci["mean"])), verdict=verdict(ci),
                                acceptance_equivalent=float(np.mean([x["align_accept"] for x in eq])),
                                false_transfer_nonequivalent=float(np.mean([x["align_accept"] for x in ne])),
                                median_ALIGN_forced=float(np.median([x["ALIGN_forced"]["mean"] for x in eq])),
                                median_ORACLE=float(np.median([x["ORACLE_map"]["mean"] for x in eq])),
                                nonequivalent_gated_vs_comp_geo=float(np.exp(np.nanmean(dn))))
            if all("ALIGN_gated_v2" in x for x in eq + ne):
                d2 = np.array([np.log(x["ALIGN_gated_v2"]["mean"] + 1e-12) - np.log(x[comp]["mean"] + 1e-12) for x in eq])
                ci2 = boot_ci(d2, seed=int(nt) + 6, alpha=0.05 / n_tests)
                harm = float(np.mean([x["ALIGN_gated_v2"]["mean"] > 1.25 * x["LOOM_relearn_lib"]["mean"] for x in ne]))
                harm_v1 = float(np.mean([x["ALIGN_gated"]["mean"] > 1.25 * x["LOOM_relearn_lib"]["mean"] for x in ne]))
                out[env][nt]["v2"] = dict(effect=ci2, geo_ratio=float(np.exp(ci2["mean"])), verdict=verdict(ci2),
                                          accept_equivalent=float(np.mean([x["align_v2"].get("accept", False) for x in eq])),
                                          accept_nonequivalent=float(np.mean([x["align_v2"].get("accept", False) for x in ne])),
                                          harm_rate_nonequivalent=harm, harm_rate_v1=harm_v1, harm_ok=bool(harm <= 0.10))
    return out


def library(dirs):
    rows = raws(dirs, "raw_seq__*.json")
    res = {}
    def eff(a, b, ck, lives, key="nmse"):
        d = []
        for r in rows:
            for k in lives:
                A = r["conds"][a][k]["ck"][ck]; B = r["conds"][b][k]["ck"][ck]
                if key == "nmse":
                    d.append(np.log(A["nmse"]["mean"] + 1e-12) - np.log(B["nmse"]["mean"] + 1e-12))
                elif key == "n_full":
                    d.append(np.log(A["n_full"] + 1) - np.log(B["n_full"] + 1))
                elif key == "cpu":
                    d.append(np.log(A["cpu"] + 1e-6) - np.log(B["cpu"] + 1e-6))
        ci = boot_ci(d, seed=3)
        ci["geo_ratio"] = float(np.exp(ci["mean"]))
        return ci
    lives = range(1, 6)  # lives 2..6 (0-indexed 1..5) of the square family
    for ck in ("2", "5", "10", "20"):
        res[f"nmse_template_vs_none@{ck}"] = eff("template", "none", ck, lives)
        res[f"nmse_concrete_vs_none@{ck}"] = eff("concrete", "none", ck, lives)
        res[f"nmse_template_vs_concrete@{ck}"] = eff("template", "concrete", ck, lives)
    res["H-L5_verdict"] = verdict(res["nmse_template_vs_none@5"])
    res["nfull_template_vs_none@20"] = eff("template", "none", "20", lives, "n_full")
    res["cpu_template_vs_none@20"] = eff("template", "none", "20", lives, "cpu")
    fc = lambda c, k, r: (r["conds"][c][k]["first_correct_ep"] if r["conds"][c][k]["first_correct_ep"] is not None else 21)
    dsp = [fc("template", k, r) - fc("none", k, r) for r in rows for k in lives]
    res["first_correct_ep_template_minus_none"] = boot_ci(dsp, seed=4)
    res["first_correct_ep_concrete_minus_none"] = boot_ci([fc("concrete", k, r) - fc("none", k, r) for r in rows for k in lives], seed=4)
    res["H-L7_compute_verdict"] = verdict(res["nfull_template_vs_none@20"])
    sp = res["first_correct_ep_template_minus_none"]
    res["H-L7_speed_verdict"] = "지지" if (sp["mean"] <= -2 and sp["hi"] < 0) else ("부분 지지" if sp["hi"] < 0 else "미결/반증")
    neg = eff("template", "none", "20", [6])
    res["negative_transfer_cross_probe@20"] = neg
    res["negative_transfer_cross_probe@5"] = eff("template", "none", "5", [6])
    res["negative_transfer_flag"] = bool(neg["lo"] > 0)
    # per-life curves (median nmse at 5 episodes) and correctness rates
    curves = {}
    for c in ("none", "concrete", "template"):
        curves[c] = dict(nmse5=[float(np.median([r["conds"][c][k]["ck"]["5"]["nmse"]["mean"] for r in rows])) for k in range(7)],
                         correct5=[float(np.mean([r["conds"][c][k]["ck"]["5"]["correct"] for r in rows])) for k in range(7)],
                         correct20=[float(np.mean([r["conds"][c][k]["ck"]["20"]["correct"] for r in rows])) for k in range(7)],
                         first_correct=[float(np.median([fc(c, k, r) for r in rows])) for k in range(7)])
    res["per_life"] = curves
    # templates formed (composite units)
    tmpl = {}
    for r in rows:
        for t, v in r["conds"]["template"][5]["library_templates"].items():
            tmpl.setdefault(t, []).append(v["succ"] / max(1, v["trials"]))
    res["templates_after_6_lives"] = {t: dict(n_seq=len(v), mean_success=float(np.mean(v))) for t, v in sorted(tmpl.items(), key=lambda kv: -len(kv[1]))[:15]}
    res["n_sequences"] = len(rows)
    return res


if __name__ == "__main__":
    kind, outp, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
    fn = dict(laws=laws, sensor=sensor, library=library)[kind]
    r = fn(dirs)
    jdump(dict(kind=kind, source_runs=[os.path.basename(d) for d in dirs], rule="FROZEN_THRESHOLDS_P1.json", result=r), outp)
    print(json.dumps(r, ensure_ascii=False, indent=1, default=float)[:6000])
