"""R004 recovery analysis (written at FOUNDATION-004 Final Recovery). Reads raw results and analysis_r004/R004_ANALYSIS.json
(run analysis_r004.py first). Writes analysis_r004/R004_RECOVERY_ANALYSIS.json:
  b6_sequence_level     the independent unit is one life SEQUENCE (6 of them); lives 2-4 are averaged inside it
  guard_platform_split  registered pooled GUARD result plus the Linux pair / Windows pair separately, per-root ratios
  b5                    per-root errors, generator spectra
  registered            every registered hypothesis with its rule, numbers and outcome
  execution_status      job counts and platform per experiment, from the raw files
Usage: recovery_analysis.py R004_ROOT"""
import os, sys, json, glob, itertools
import numpy as np

R004 = os.path.abspath(sys.argv[1])
RUNS, OUTD = os.path.join(R004, "runs_r004"), os.path.join(R004, "analysis_r004")
J = lambda p: json.load(open(p, encoding="utf-8"))
A = J(os.path.join(OUTD, "R004_ANALYSIS.json"))
B4b = J(os.path.join(OUTD, "B4b_SUMMARY.json"))
RECOVERY_RUNS = ("R004_guard_followup__20261129T161852Z", "R004_B5_candidates__20261129T16", "R004_B5_candidates__20261129T17")


def platform_of(run_name):
    return "windows_recovery" if run_name.startswith(RECOVERY_RUNS) else "linux_original"


def raws(tag, pattern="raw_*.json", only=None):
    out = []
    for d in sorted(glob.glob(os.path.join(RUNS, tag + "__*"))):
        if only and only not in os.path.basename(d):
            continue
        for f in sorted(glob.glob(os.path.join(d, pattern))):
            if os.path.basename(f) == "RUN_META.json":
                continue
            r = J(f); r["_run"] = os.path.basename(d); r["_file"] = os.path.relpath(f, R004).replace(os.sep, "/")
            out.append(r)
    return out


def r5(x):
    return None if x is None else float(round(float(x), 5))


# ------------------------------------------------------------------ B-6, sequence level
def b6_sequence_level():
    R = raws("R004_B6_reuse")
    assert len(R) == 6 and all(r["status"] == "OK" for r in R)
    idx = np.array(list(itertools.product(range(6), repeat=6)))        # exact bootstrap: all 6^6 resamples
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=6)))   # exact sign-flip: all 2^6
    T975_DF5 = 2.570581836
    out = dict(unit="life sequence (n = 6); lives 2-4 are averaged within a sequence (log ratios)",
               note="Exploratory re-analysis added at recovery. The registered rule (sequence bootstrap of pooled lives) is unchanged; "
                    "its 'wins' column counts 18 dependent lives and is not a count of independent trials.",
               comparisons={})
    for a, b in (("H_lib", "H_none"), ("J_warm", "J_none"), ("LOOM_tmpl", "LOOM_none"), ("H_none", "LOOM_none"), ("H_lib", "LOOM_tmpl")):
        for n in (5, 10, 20):
            for scope, lives in (("lives2-4", (1, 2, 3)), ("probe", (4,))):
                L = np.array([[np.log(max(r["res"][a][li][str(n)]["nmse"], 1e-12) / max(r["res"][b][li][str(n)]["nmse"], 1e-12))
                               for li in lives] for r in R])
                s = L.mean(1); m = s.mean(); se = s.std(ddof=1) / np.sqrt(6)
                bs = s[idx].mean(1); perm = (signs * np.abs(s)).mean(1)
                loo = [float(np.exp(np.delete(s, i).mean())) for i in range(6)]
                tie = np.abs(s) < 1e-12
                out["comparisons"][f"{a}_vs_{b}@{n}_{scope}"] = dict(
                    ratio=r5(np.exp(m)), exact_bootstrap95=[r5(np.exp(np.quantile(bs, .025))), r5(np.exp(np.quantile(bs, .975)))],
                    t_interval95=[r5(np.exp(m - T975_DF5 * se)), r5(np.exp(m + T975_DF5 * se))],
                    per_sequence_ratio={str(r["root"]): r5(np.exp(v)) for r, v in zip(R, s)},
                    sequences_better=int(((s < 0) & ~tie).sum()), sequences_tied=int(tie.sum()), sequences_worse=int(((s > 0) & ~tie).sum()),
                    lives_tied=int((np.abs(L) < 1e-12).sum()), lives_total=int(L.size),
                    sign_flip_p_two_sided=r5(np.mean(np.abs(perm) >= abs(m) - 1e-12)),
                    leave_one_sequence_out_ratio_range=[r5(min(loo)), r5(max(loo))])
    return out


# ------------------------------------------------------------------ GUARD
def guard_split():
    G = raws("R004_guard_followup"); M = raws("R004_B1B3B5_main", only="047f96")
    assert len(G) == 8 and all(r["status"] == "OK" for r in G)
    mi = {(r["env"], r["root"]): r for r in M}
    out = {}
    for name, gv, mv, key in (("H1g_model_vs_H1_model", "H1g", "H1", "model_uniform"), ("H1g_sel_vs_H1_sel", "H1g", "H1", "sel_uniform"),
                              ("LOOM_guard_vs_LOOM_full", "LOOM_guard", "LOOM_full", "auto_uniform")):
        for env in ("pend", "poly"):
            for n in ("20", "40", "80"):
                rows = []
                for r in sorted((r for r in G if r["env"] == env), key=lambda r: r["root"]):
                    a = r["results"][gv][n][key]["mean"]; b = mi[(env, r["root"])]["results"][mv][n][key]["mean"]
                    rows.append(dict(root=r["root"], platform=platform_of(r["_run"]), guard=a, base=b, ratio=a / b))
                g = lambda rs: r5(np.exp(np.mean([np.log(x["ratio"]) for x in rs]))) if rs else None
                out[f"{name}|{env}@{n}"] = dict(per_root=rows, gmean_all4=g(rows),
                                                gmean_linux_pair=g([x for x in rows if x["platform"] == "linux_original"]),
                                                gmean_windows_pair=g([x for x in rows if x["platform"] == "windows_recovery"]))
    return out


# ------------------------------------------------------------------ B-5
def b5_detail():
    R = raws("R004_B5_candidates", "*.json")
    assert len(R) == 9, f"B-5 raw files: {len(R)}"
    per = {}
    for r in sorted(R, key=lambda r: (r["env"], r["root"])):
        assert r["steps"] == 3000 and r["n_eps"] == 80
        per.setdefault(r["env"], {})[str(r["root"])] = {
            k: dict(nmse_mean=v["nmse"]["mean"], k1=v["nmse"]["k1"], k10=v["nmse"]["k10"], floats=v["floats"], mode=v.get("mode"),
                    by_mode=v.get("by_mode"), s2_over_s1=(v.get("action_generators") or {}).get("s2_over_s1")) for k, v in r["res"].items()}
    return per


# ------------------------------------------------------------------ registered hypotheses
def registered(guard, b5, b6seq):
    H = []

    def add(hid, reg, rule, numbers, outcome):
        H.append(dict(id=hid, registration=reg, rule=rule, numbers=numbers, outcome=outcome))

    Q = "R004_PREREGISTRATION_QUEUE.json (+ amendments 1, 2)"
    met = lambda d: bool(d["ratio"] <= 0.8 and d["ci"][1] < 1)
    slim = lambda d: dict(ratio=r5(d["ratio"]), ci=[r5(v) for v in d["ci"]], wins=f"{d['wins']}/{d['n_roots']}", verdict=d["verdict"])
    hl = A["hl4"]["cmp"]
    for hid, key, rule in (("HL4-J", "HL4_J:auto_alternating_vs_best(ESN,GRU)@40", "J vs best(ESN_L, GRU), alternating @40: ratio <= 0.8 and CI_hi < 1"),
                           ("HL4-H1", "HL4_H1:sel_alternating_vs_best(ESN,GRU)@40", "H1 selected vs best(ESN_L, GRU), alternating @40: same rule"),
                           ("HL4-LOOM", "HL4_LOOM_full:auto_alternating_vs_best(ESN,GRU)@40", "LOOM_full vs best(ESN_L, GRU), alternating @40: same rule")):
        ok = [e for e, d in hl[key].items() if met(d)]
        add(hid, Q, rule, {e: slim(d) for e, d in hl[key].items()}, f"기준 충족 {len(ok)}/{len(hl[key])} 세계 ({', '.join(ok) or '없음'})")
    bx = A["b2x"]["cmp"]
    d = bx["H1model_vs_H0x2model@20"]
    add("B2-budget", Q, "H1/model vs H0x2/model @20 in poly AND hidden: ratio <= 0.8 and CI_hi < 1", {e: slim(d[e]) for e in ("poly", "hidden", "pend")},
        "지지" if met(d["poly"]) and met(d["hidden"]) else "미충족")
    add("B2-struct", Q, "H5/model vs H0/model (reported)", {n: {e: slim(v) for e, v in bx[f"H5model_vs_H0model@{n}"].items()} for n in (20, 80)}, "보고 항목")
    nm = {n: {e: slim(v) for e, v in bx[f"H2model_vs_H1model@{n}"].items()} for n in (20, 80)}
    claim = [f"{e}@{n}" for n in (20, 80) for e, v in bx[f"H2model_vs_H1model@{n}"].items() if met(v)]
    add("B2-defect", Q, "H2/model vs H1/model; claim only if ratio <= 0.8 and CI_hi < 1", nm,
        ("주장 가능: " + ", ".join(claim)) if claim else "주장 불가 (결손 가중의 이득 미확인)")
    gc = A["guard"]["cmp"]
    p = gc["H1gmodel_vs_H1model@80"]["pend"]
    add("G-pend", Q, "H1g/model vs H1/model @80 pend: ratio <= 0.8 and CI_hi < 1",
        dict(registered=slim(p), by_platform={k: guard["H1g_model_vs_H1_model|pend@80"][k] for k in ("gmean_linux_pair", "gmean_windows_pair")}),
        "지지" if met(p) else "미충족")
    po = {n: gc[f"H1gmodel_vs_H1model@{n}"]["poly"] for n in (20, 80)}
    add("G-poly", Q, "H1g/model vs H1/model poly: CI_hi < 1.10 (checkpoint not named in the registration; @20 and @80 both shown)",
        {str(n): dict(slim(v), met=bool(v["ci"][1] < 1.10)) for n, v in po.items()},
        "; ".join(f"@{n} {'충족' if v['ci'][1] < 1.10 else '미충족'}" for n, v in po.items()))
    add("G-loom", Q, "LOOM_guard vs LOOM_full pend @80 (reported)", dict(registered=slim(gc["LOOMguard_vs_LOOMfull@80"]["pend"])), "보고 항목")
    # B-5
    note = "R004_RECOVERY_EXECUTION_NOTE_1.json (declared before the B-5 jobs started)"
    b5A = A["b5"]["by_env"]
    for hid, X in (("B5-C", "Cpar"), ("B5-D", "Dres")):
        d = b5A["pend"][f"{X}_vs_Apar"]
        sec = bool(d["ratio"] <= 0.8 and d["wins"] == d["n"] == 3)
        add(hid, Q + " | " + note, f"{X} vs Apar pend: reported ratio; claim only if <= 0.8 with 4/4 wins (unattainable with the amended 3 roots)",
            dict(pend=dict(ratio=r5(d["ratio"]), wins=f"{d['wins']}/{d['n']}"),
                 other_worlds={e: dict(ratio=r5(b5A[e][f"{X}_vs_Apar"]["ratio"]), wins=f"{b5A[e][f'{X}_vs_Apar']['wins']}/3") for e in ("hidden", "mode")},
                 secondary_reading_3of3=sec),
            "등록 규칙으로는 주장 불가" + ("; 보조 해석(비 ≤ 0.8, 3/3 승)은 충족" if sec else "; 보조 해석(비 ≤ 0.8, 3/3 승)도 미충족"))
    add("B5-JEPA", Q, "Acf_jepa / Acf_lin01 vs Acf (reported; expectation from P1: worse in pend)",
        {e: {X: dict(ratio=r5(b5A[e][f"{X}_vs_Acf"]["ratio"]), wins=f"{b5A[e][f'{X}_vs_Acf']['wins']}/3") for X in ("Acf_jepa", "Acf_lin01")} for e in ("pend", "hidden", "mode")},
        "보고 항목; 진자 " + ", ".join(f"{X} {b5A['pend'][f'{X}_vs_Acf']['ratio']:.2f}배 ({b5A['pend'][f'{X}_vs_Acf']['wins']}/3)" for X in ("Acf_jepa", "Acf_lin01"))
        + " — P1의 악화도, 이득도 확립되지 않음")
    gen = {env: {m: [b5[env][r][m]["s2_over_s1"] for r in sorted(b5[env])] for m in ("Apar", "Acf", "Acf_lin01", "Acf_jepa", "Dres", "LOOM_full")} for env in b5}
    k = sum(v < 0.2 for v in gen["pend"]["Apar"])
    add("B5-gen", Q + " | " + note, "pend s2/s1 < 0.2 in >= 2/3 roots; primary model Apar (declared at recovery)",
        dict(roots=sorted(b5["pend"]), s2_over_s1=gen, pend_count_below_0p2={m: int(sum(v < 0.2 for v in gen["pend"][m])) for m in gen["pend"]}),
        f"{'지지' if k >= 2 else '미충족'} (Apar {k}/3)")
    # B-4 / B-4b
    e4 = A["b4"]["by_env"]; cons = ("conserve", "energy", "energy_wide"); nonc = ("nonconserve", "energy_nc", "energy_wide_nc", "pend")
    s = {e: e4[e]["SEEKER"]["supported"] for e in e4}
    add("B4-detect", Q, "SEEKER supported >= 5/6 in each conserving world", {e: s[e] for e in cons}, "지지" if all(s[e] >= 5 for e in cons) else "미충족")
    fa = sum(s[e] for e in nonc)
    add("B4-false", Q, "SEEKER false approvals <= 1/24", dict(total=fa, by_env={e: s[e] for e in nonc}), "지지" if fa <= 1 else "개발 반증")
    pr = {e: e4[e]["seeker_lt_lawlift"] for e in cons}
    add("B4-precision", Q, "SEEKER ratio < LAW_LIFT ratio in >= 5/6 roots (conserving worlds)", pr,
        f"{sum(v >= 5 for v in pr.values())}/3 세계 충족 ({', '.join(e for e, v in pr.items() if v >= 5)}); conserve 반증")
    pl = {e: e4[e]["SFA_pred"]["supported"] for e in ("energy", "energy_wide")}
    add("B4-predlaw", Q, "SFA_pred supported >= 4/6 in energy/energy_wide", pl, f"부분: {sum(v >= 4 for v in pl.values())}/2 세계 충족")
    jw = {e: e4[e]["joint_worse_pred"] for e in cons}
    add("B4-joint", Q, "J_joint worse than J in >= 4/6 roots per conserving world", jw, f"{sum(v >= 4 for v in jw.values())}/3 세계 충족")
    fb = {e: e4[e]["law_feedback"] for e in cons}
    ad = sum(v["adopted"] for v in fb.values()); im = sum(v["h30_improved_when_adopted"] for v in fb.values())
    add("B4-feedback", Q, "adopted law projection lowers H=30 NMSE in >= 4/6 roots where adopted; no claim if adopted < 3 roots", fb, f"지지 (채택 {ad}회 중 {im}회 개선)")
    b = B4b["by_env"]
    fB = sum(b[e]["SEEKER"]["B"] for e in ("nonconserve", "energy_nc", "energy_wide_nc")); fR = sum(b[e]["SEEKER"]["R003"] for e in ("nonconserve", "energy_nc", "energy_wide_nc"))
    dB = sum(b[e]["SEEKER"]["B"] for e in cons); dR = sum(b[e]["SEEKER"]["R003"] for e in cons)
    Qb = "R004_PREREGISTRATION_B4b.json"
    add("B4b-false", Qb, "SEEKER false approvals <= 2/18 and fewer than the R003 rule", dict(acceptance_B=fB, R003_rule=fR), "지지" if fB <= 2 and fB < fR else "개발 반증")
    add("B4b-detect", Qb, "SEEKER detection >= 12/18", dict(acceptance_B=dB, R003_rule=dR), "지지" if dB >= 12 else "개발 반증")
    add("B4b-cost", Qb, "detection loss vs R003 rule (reported)", dict(R003_rule=dR, acceptance_B=dB, loss=dR - dB), "보고 항목")
    # B-6
    c = A["b6"]["cmp"]; seq = b6seq["comparisons"]
    q6 = lambda k: dict(registered=dict(ratio=r5(c[k]["ratio"]), ci=[r5(v) for v in c[k]["ci"]], verdict=c[k]["verdict"]),
                        sequence_level={f: seq[k][f] for f in ("sequences_better", "sequences_tied", "sequences_worse", "t_interval95", "sign_flip_p_two_sided")})
    for hid, k in (("B6-Hlib-early", "H_lib_vs_H_none@5_lives2-4"), ("B6-Jwarm-early", "J_warm_vs_J_none@5_lives2-4")):
        add(hid, Q, "@5, lives 2-4: ratio <= 0.8 and CI_hi < 1", q6(k), "지지" if c[k]["ratio"] <= 0.8 and c[k]["ci"][1] < 1 else "미충족")
    lk = ("H_lib_vs_H_none@20_lives2-4", "J_warm_vs_J_none@20_lives2-4")
    add("B6-late", Q, "@20, lives 2-4: CI_hi < 1.10 for H_lib and for J_warm", {k: q6(k) for k in lk},
        "; ".join(f"{k.split('_vs_')[0]} {'충족' if c[k]['ci'][1] < 1.10 else '미충족'}" for k in lk))
    pk = ("H_lib_vs_H_none@20_probe", "J_warm_vs_J_none@20_probe")
    add("B6-negative", Q, "probe @20: H_lib vs H_none CI_hi < 1.25 (J_warm reported)", {k: q6(k) for k in pk},
        "지지" if c[pk[0]]["ci"][1] < 1.25 else "개발 반증 (탐침 세계에서 부정적 전이)")
    add("B6-tmpl", Q, "LOOM_tmpl vs LOOM_none @5 lives 2-4 (reported)", {k: q6(k) for k in ("LOOM_tmpl_vs_LOOM_none@5_lives2-4", "LOOM_tmpl_vs_LOOM_none@20_lives2-4")}, "보고 항목")
    return H


# ------------------------------------------------------------------ execution status
def execution_status():
    spec = [("main_B1_B3", "R004_B1B3B5_main", "047f96", "raw_*.json", 24), ("HL4", "R004_HL4_compose", None, "raw_*.json", 18),
            ("B4", "R004_B4_laws", None, "raw_*.json", 42), ("B4b", "R004_B4b_peraction", None, "raw_*.json", 36),
            ("B6", "R004_B6_reuse", None, "raw_*.json", 6), ("B2x", "R004_B2x_paths", None, "raw_*.json", 9),
            ("GUARD", "R004_guard_followup", None, "raw_*.json", 8), ("B5", "R004_B5_candidates", None, "*.json", 9)]
    out = {}
    for name, tag, only, pat, want in spec:
        R = raws(tag, pat, only)
        keys = [(r.get("env", "seq"), r["root"]) for r in R]
        ok = sum(r.get("status", "OK") == "OK" for r in R)
        plat = {}
        for r in R:
            plat[platform_of(r["_run"])] = plat.get(platform_of(r["_run"]), 0) + 1
        out[name] = dict(registered_jobs=want, raw_files=len(R), ok=ok, unique_keys=len(set(keys)), by_platform=plat,
                         complete=bool(ok == want and len(set(keys)) == want), runs=sorted({r["_run"] for r in R}))
    return out


if __name__ == "__main__":
    guard, b5, b6seq = guard_split(), b5_detail(), b6_sequence_level()
    res = dict(b6_sequence_level=b6seq, guard_platform_split=guard, b5_per_root=b5,
               registered=registered(guard, b5, b6seq), execution_status=execution_status())
    with open(os.path.join(OUTD, "R004_RECOVERY_ANALYSIS.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for k, v in res["execution_status"].items():
        print(f"{k:12s} {v['ok']}/{v['registered_jobs']} complete={v['complete']} {v['by_platform']}")
    for h in res["registered"]:
        print(f"{h['id']:15s} {h['outcome']}")
