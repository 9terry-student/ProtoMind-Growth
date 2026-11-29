"""R004 analysis: tables and verdicts (R003 frozen rule family) for every R004 run. Writes analysis_r004/*.json and
a markdown digest. Usage: analysis_r004.py RUNS_DIR OUT_DIR"""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from verdict_r004 import boot_ci, verdict

LOG08 = np.log(0.8)


def latest(runs, tag):
    c = sorted(glob.glob(os.path.join(runs, tag + "__*")))
    return c[-1] if c else None


def load(d):
    if d is None:
        return []
    return [x for x in (json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(d, "raw_*.json")))) if x.get("status") == "OK"]


def load_all(runs, tag):
    """Recovery: a study whose roots are split over several run directories (GUARD: original + recovery run).
    Every (env, root) must appear exactly once."""
    R = [x for d in sorted(glob.glob(os.path.join(runs, tag + "__*"))) for x in load(d)]
    keys = [(r["env"], r["root"]) for r in R]
    assert len(keys) == len(set(keys)), "duplicate (env, root) across run directories of " + tag
    return sorted(R, key=lambda r: (r["env"], r["root"]))


def val(r, v, n, key, stat="mean"):
    try:
        x = r["results"][v][str(n)][key][stat]
        return float(x)
    except (KeyError, TypeError):
        return np.nan


def paired(RA, RB, A, B, n, keyA, keyB, envs, alpha_div=None, stat="mean"):
    """log ratio A/B paired by (env, root); RA/RB may be different runs with the same roots."""
    idxB = {(r["env"], r["root"]): r for r in RB}
    alpha = 0.05 / (alpha_div or len(envs))
    out = {}
    for env in envs:
        lx = []
        for r in RA:
            if r["env"] != env or (env, r["root"]) not in idxB:
                continue
            a = val(r, A, n, keyA, stat); b = val(idxB[(env, r["root"])], B, n, keyB, stat)
            if np.isfinite(a) and np.isfinite(b):
                lx.append(np.log(max(a, 1e-12) / max(b, 1e-12)))
        m, lo, hi = boot_ci(lx, alpha)
        out[env] = dict(A=f"{A}:{keyA}", B=f"{B}:{keyB}", n=n, ratio=float(np.exp(m)) if np.isfinite(m) else None,
                        ci=[float(np.exp(lo)), float(np.exp(hi))] if np.isfinite(lo) else None, wins=int(np.sum(np.array(lx) < 0)), n_roots=len(lx),
                        verdict=verdict(m, lo, hi))
    return out


def vs_best(R, A, keyA, comps, n, envs, alpha_div=None, stat="mean"):
    """A vs the best-median comparator among comps (each comp = (variant, key))."""
    alpha = 0.05 / (alpha_div or len(envs))
    out = {}
    for env in envs:
        D = [r for r in R if r["env"] == env]
        if not D:
            continue
        med = {c: np.nanmedian([val(r, c[0], n, c[1], stat) for r in D]) for c in comps}
        C = min(med, key=lambda c: med[c] if np.isfinite(med[c]) else np.inf)
        lx = [np.log(max(val(r, A, n, keyA, stat), 1e-12) / max(val(r, C[0], n, C[1], stat), 1e-12)) for r in D
              if np.isfinite(val(r, A, n, keyA, stat)) and np.isfinite(val(r, C[0], n, C[1], stat))]
        m, lo, hi = boot_ci(lx, alpha)
        out[env] = dict(A=f"{A}:{keyA}", C=f"{C[0]}:{C[1]}", n=n, ratio=float(np.exp(m)), ci=[float(np.exp(lo)), float(np.exp(hi))],
                        wins=int(np.sum(np.array(lx) < 0)), n_roots=len(lx), verdict=verdict(m, lo, hi))
    return out


def gtable(R, n, seq="uniform", stat="mean"):
    envs = sorted({r["env"] for r in R}); T = {}
    for env in envs:
        D = [r for r in R if r["env"] == env]; row = {}
        for v in D[0]["results"]:
            for pre in ("auto", "model", "sel"):
                xs = [val(r, v, n, f"{pre}_{seq}", stat) for r in D]
                xs = [x for x in xs if np.isfinite(x)]
                if xs:
                    row[v if pre == "auto" else f"{v}/{pre}"] = dict(gmean=float(np.exp(np.mean(np.log(np.maximum(xs, 1e-12))))),
                                                                       median=float(np.median(xs)), n=len(xs))
        T[env] = row
    return T


def admission_stats(R):
    S = {}
    for r in R:
        for v, evs in r.get("loom_events", {}).items():
            st = S.setdefault(r["env"], {}).setdefault(v, dict(offered=0, promoted=0, rejected=0, enc_prom=0, rec_prom=0, grammar_on_learned_prom=0))
            for e in evs:
                fam = e.get("fam")
                if e["ev"] == "OFFER_LEARNED":
                    st["offered"] += 1
                elif e["ev"] == "PROMOTE" and fam in ("enc", "rec"):
                    st["promoted"] += 1; st[f"{fam}_prom"] += 1
                elif e["ev"] == "PROMOTE":
                    st["grammar_on_learned_prom"] += 1      # e.g. mem0.8(enc16[3]): grammar built ON a learned coordinate
                elif e["ev"] == "REJECT" and fam in ("enc", "rec"):
                    st["rejected"] += 1
    return S


def selection_stats(R, v, n):
    S = {}
    for r in R:
        x = r["results"].get(v, {}).get(str(n), {})
        if "sel" in x:
            S.setdefault(r["env"], []).append(x["sel"])
    return {env: dict(model=sum(1 for s in L if s == "model"), loom=sum(1 for s in L if s == "loom")) for env, L in S.items()}


def selection_accuracy(R, v, ns, seq="uniform"):
    """EVALUATOR_ONLY post-hoc: how often the Core-side system choice matched the better system on the evaluator set,
    and the cost ratio of the choice vs the oracle-best of the two."""
    out = {}
    for env in sorted({r["env"] for r in R}):
        hit = tot = 0; regret = []
        for r in R:
            if r["env"] != env:
                continue
            for n in ns:
                x = r["results"].get(v, {}).get(str(n), {})
                if "sel" not in x:
                    continue
                a, m = x[f"auto_{seq}"]["mean"], x[f"model_{seq}"]["mean"]
                best = "model" if m < a else "loom"
                hit += int(x["sel"] == best); tot += 1
                regret.append(np.log(max(x[f"sel_{seq}"]["mean"], 1e-12) / max(min(a, m), 1e-12)))
        out[env] = dict(correct=hit, total=tot, mean_log_regret=float(np.mean(regret)) if regret else None)
    return out


def fmt_table(T, cols, title):
    lines = [f"**{title}**", "", "| 세계 | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for env, row in T.items():
        lines.append(f"| {env} | " + " | ".join((f"{row[c]['gmean']:.4g}" if c in row else "—") for c in cols) + " |")
    return "\n".join(lines) + "\n"


def fmt_cmp(C, title):
    lines = [f"**{title}**", "", "| 세계 | 비교 | 기하평균비 | 구간 | 승/root | 판정 |", "|---|---|---:|---|---:|---|"]
    for env, d in C.items():
        ci = d.get("ci"); r = d.get("ratio")
        lines.append(f"| {env} | {d['A']} vs {d.get('B', d.get('C'))} | {r:.3f} | [{ci[0]:.2f}, {ci[1]:.2f}] | {d['wins']}/{d['n_roots']} | {d['verdict']} |"
                     if r is not None and ci is not None else f"| {env} | {d['A']} | — | — | — | {d['verdict']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    runs, outd = sys.argv[1], sys.argv[2]
    os.makedirs(outd, exist_ok=True)
    md = []; js = {}
    # ---------------- main suite
    M = load(latest(runs, "R004_B1B3B5_main"))
    if M:
        envs = sorted({r["env"] for r in M}); js["main"] = dict(n_raw=len(M), tables={}, cmp={})
        for n in (20, 40, 80):
            js["main"]["tables"][n] = {st: gtable(M, n, stat=st) for st in ("mean", "item_median")}
            cols = ["LOOM_full", "LOOM_R", "ESN_L", "GRU", "J", "H0", "H0/model", "H0/sel", "H1", "H1/model", "H1/sel"]
            md.append(fmt_table(js["main"]["tables"][n]["mean"], cols, f"본 실험 @{n} 에피소드 — 지평 1–10 평균 NMSE의 root 기하평균 (n = {len(M)//len(envs)})"))
        C = js["main"]["cmp"]
        for n in (20, 80):
            C[f"B1_J_vs_LOOMfull@{n}"] = paired(M, M, "J", "LOOM_full", n, "auto_uniform", "auto_uniform", envs)
            C[f"B1_H0model_vs_LOOMfull@{n}"] = paired(M, M, "H0", "LOOM_full", n, "model_uniform", "auto_uniform", envs)
            C[f"B1_H0_vs_LOOMfull@{n}"] = paired(M, M, "H0", "LOOM_full", n, "auto_uniform", "auto_uniform", envs)
            C[f"B1_H0_vs_LOOMR@{n}"] = paired(M, M, "H0", "LOOM_R", n, "auto_uniform", "auto_uniform", envs)
            C[f"B3_J_vs_best(ESN,GRU)@{n}"] = vs_best(M, "J", "auto_uniform", [("ESN_L", "auto_uniform"), ("GRU", "auto_uniform")], n, envs)
            C[f"B3_J_vs_GRU@{n}"] = paired(M, M, "J", "GRU", n, "auto_uniform", "auto_uniform", envs)
            C[f"B3_H1sel_vs_best(ESN,GRU)@{n}"] = vs_best(M, "H1", "sel_uniform", [("ESN_L", "auto_uniform"), ("GRU", "auto_uniform")], n, envs)
            C[f"B3_LOOMfull_vs_best(ESN,GRU)@{n}"] = vs_best(M, "LOOM_full", "auto_uniform", [("ESN_L", "auto_uniform"), ("GRU", "auto_uniform")], n, envs)
            C[f"B2_H1model_vs_H0model@{n}"] = paired(M, M, "H1", "H0", n, "model_uniform", "model_uniform", envs)
            C[f"B2_H1model_vs_J@{n}"] = paired(M, M, "H1", "J", n, "model_uniform", "auto_uniform", envs)
            C[f"B2_H1sel_vs_LOOMfull@{n}"] = paired(M, M, "H1", "LOOM_full", n, "sel_uniform", "auto_uniform", envs)
            C[f"B2_H1sel_vs_J@{n}"] = paired(M, M, "H1", "J", n, "sel_uniform", "auto_uniform", envs)
        for k, v in C.items():
            md.append(fmt_cmp(v, k))
        js["main"]["admission"] = admission_stats(M)
        js["main"]["selection"] = {v: {n: selection_stats(M, v, n) for n in (20, 40, 80)} for v in ("H0", "H1")}
        js["main"]["selection_accuracy_EVALUATOR_ONLY"] = {v: selection_accuracy(M, v, (20, 40, 80)) for v in ("H0", "H1")}
    # ---------------- H-L4
    H = load(latest(runs, "R004_HL4_compose"))
    if H:
        envs = sorted({r["env"] for r in H}); js["hl4"] = dict(n_raw=len(H), tables={}, cmp={})
        for n in (20, 40):
            js["hl4"]["tables"][n] = {seq: gtable(H, n, seq) for seq in ("alternating", "uniform")}
            md.append(fmt_table(js["hl4"]["tables"][n]["alternating"], ["LOOM_full", "LOOM_R", "ESN_L", "GRU", "J", "H0", "H0/sel", "H1", "H1/model", "H1/sel"],
                                f"H-L4 편향 경험(지속 0.9) → 교대 행동열 @{n} — 평균 NMSE 기하평균 (n = 6)"))
            for X, key in (("J", "auto_alternating"), ("LOOM_full", "auto_alternating"), ("H1", "sel_alternating"), ("H0", "sel_alternating")):
                js["hl4"]["cmp"][f"HL4_{X}:{key}_vs_best(ESN,GRU)@{n}"] = vs_best(H, X, key, [("ESN_L", "auto_alternating"), ("GRU", "auto_alternating")], n, envs)
            js["hl4"]["cmp"][f"HL4_J_vs_GRU@{n}"] = paired(H, H, "J", "GRU", n, "auto_alternating", "auto_alternating", envs)
        for k, v in js["hl4"]["cmp"].items():
            md.append(fmt_cmp(v, k))
    # ---------------- B-2x (paired with main by root)
    B2 = load(latest(runs, "R004_B2x_paths"))
    if B2 and M:
        envs = sorted({r["env"] for r in B2}); js["b2x"] = dict(n_raw=len(B2), cmp={}, tables={})
        for n in (20, 80):
            js["b2x"]["tables"][n] = gtable(B2, n)
            md.append(fmt_table(js["b2x"]["tables"][n], ["H0x2", "H0x2/model", "H0x2/sel", "H5", "H5/model", "H2", "H2/model", "H2/sel"], f"B-2 추가 경로 @{n} (n = 3, 본 실험과 같은 root)"))
            js["b2x"]["cmp"][f"H0x2model_vs_H0model@{n}"] = paired(B2, M, "H0x2", "H0", n, "model_uniform", "model_uniform", envs)
            js["b2x"]["cmp"][f"H1model_vs_H0x2model@{n}"] = paired(M, B2, "H1", "H0x2", n, "model_uniform", "model_uniform", envs)
            js["b2x"]["cmp"][f"H5model_vs_H0model@{n}"] = paired(B2, M, "H5", "H0", n, "model_uniform", "model_uniform", envs)
            js["b2x"]["cmp"][f"H2model_vs_H1model@{n}"] = paired(B2, M, "H2", "H1", n, "model_uniform", "model_uniform", envs)
            js["b2x"]["cmp"][f"H2sel_vs_H1sel@{n}"] = paired(B2, M, "H2", "H1", n, "sel_uniform", "sel_uniform", envs)
        for k, v in js["b2x"]["cmp"].items():
            md.append(fmt_cmp(v, k))
    # ---------------- guard follow-up
    G = load_all(runs, "R004_guard_followup")
    if G and M:
        envs = sorted({r["env"] for r in G}); js["guard"] = dict(n_raw=len(G), cmp={}, tables={})
        mi = {(r["env"], r["root"]): r for r in M}
        GM = [dict(r, results={**mi[(r["env"], r["root"])]["results"], **r["results"]}) for r in G]
        for n in (20, 80):
            js["guard"]["tables"][n] = {st: gtable(G, n, stat=st) for st in ("mean", "item_median")}
            md.append(fmt_table(js["guard"]["tables"][n]["mean"], ["LOOM_guard", "H1g", "H1g/model", "H1g/sel"], f"지지 가드 @{n} (n = 4, 본 실험과 같은 root)"))
            js["guard"]["cmp"][f"LOOMguard_vs_LOOMfull@{n}"] = paired(G, M, "LOOM_guard", "LOOM_full", n, "auto_uniform", "auto_uniform", envs)
            js["guard"]["cmp"][f"H1gmodel_vs_H1model@{n}"] = paired(G, M, "H1g", "H1", n, "model_uniform", "model_uniform", envs)
            js["guard"]["cmp"][f"H1gsel_vs_H1sel@{n}"] = paired(G, M, "H1g", "H1", n, "sel_uniform", "sel_uniform", envs)
            js["guard"]["cmp"][f"H1gmodel_vs_J@{n}"] = paired(G, M, "H1g", "J", n, "model_uniform", "auto_uniform", envs)
            js["guard"]["cmp"][f"H1gsel_vs_best(ESN,GRU)@{n}"] = {env: d for env, d in vs_best(GM, "H1g", "sel_uniform", [("ESN_L", "auto_uniform"), ("GRU", "auto_uniform")], n, envs).items()}
        for k, v in js["guard"]["cmp"].items():
            md.append(fmt_cmp(v, k))

    # ---------------- B-4 laws
    L4 = load(latest(runs, "R004_B4_laws"))
    if L4:
        js["b4"] = dict(n_raw=len(L4), by_env={})
        methods = ["LIVE_inv", "LAW_LIFT", "TLX", "SFA_deg2", "SFA_pred", "SFA_joint", "SEEKER"]
        lines = ["**B-4 법칙 승인 수 (전향 비율 < 0.05) / root**", "", "| 세계 | " + " | ".join(methods) + " | 참 불변량 비율 (평가자) |", "|---|" + "---:|" * (len(methods) + 1)]
        for env in sorted({r["env"] for r in L4}):
            D = [r for r in L4 if r["env"] == env]
            st = {m: dict(supported=sum(r["laws"][m]["supported"] for r in D), n=len(D),
                          median_ratio=float(np.median([r["laws"][m]["ratio"] for r in D])),
                          median_spearman=(float(np.median([r["laws"][m]["spearman_true_EVALUATOR_ONLY"] for r in D]))
                                           if "spearman_true_EVALUATOR_ONLY" in D[0]["laws"][m] else None)) for m in methods}
            ref = [r.get("laws_ref_EVALUATOR_ONLY", {}).get("true_invariant_ratio") for r in D]
            ref = [x for x in ref if x is not None]
            st["true_invariant_ratio_median"] = float(np.median(ref)) if ref else None
            st["seeker_lt_lawlift"] = int(sum(r["laws"]["SEEKER"]["ratio"] < r["laws"]["LAW_LIFT"]["ratio"] for r in D))
            st["pred"] = {k: float(np.median([r["pred"][k]["nmse10"] for r in D])) for k in ("J", "J_joint")}
            st["joint_worse_pred"] = int(sum(r["pred"]["J_joint"]["nmse10"] > r["pred"]["J"]["nmse10"] for r in D))
            fb = [r["pred"] for r in D if "law_feedback" in r["pred"]]
            st["law_feedback"] = dict(n_with_law=len(fb), adopted=sum(f["law_feedback"]["adopted"] for f in fb),
                                      h30_improved_when_adopted=sum(1 for f in fb if f["law_feedback"]["adopted"] and f["J_lawproj_H30"]["nmse_proj"] < f["J_lawproj_H30"]["nmse_base"]),
                                      h30_ratio_deployed_median=(float(np.median([f["J_lawproj_H30"]["nmse_deployed"] / f["J_lawproj_H30"]["nmse_base"] for f in fb])) if fb else None))
            js["b4"]["by_env"][env] = st
            lines.append(f"| {env} | " + " | ".join(f"{st[m]['supported']}/{st[m]['n']} ({st[m]['median_ratio']:.3g})" for m in methods) +
                         f" | {st['true_invariant_ratio_median']:.3g} |" if st["true_invariant_ratio_median"] is not None else
                         f"| {env} | " + " | ".join(f"{st[m]['supported']}/{st[m]['n']} ({st[m]['median_ratio']:.3g})" for m in methods) + " | — |")
        md.append("\n".join(lines) + "\n")
    # ---------------- B-6 reuse
    B6 = load(latest(runs, "R004_B6_reuse"))
    if B6:
        js["b6"] = dict(n_raw=len(B6), cmp={})
        def lr(A, B, n, lives):
            xs = []
            for r in B6:
                for li in lives:
                    a = r["res"][A][li][str(n)]["nmse"]; b = r["res"][B][li][str(n)]["nmse"]
                    xs.append(np.log(max(a, 1e-12) / max(b, 1e-12)))
            # sequence-level bootstrap: resample sequences, keep their lives together
            per = np.array(xs).reshape(len(B6), len(lives))
            rr = np.random.default_rng(0); bs = per[rr.integers(len(B6), size=(8000, len(B6)))].mean(axis=(1, 2))
            m = per.mean(); lo, hi = np.quantile(bs, [0.025, 0.975])
            return dict(ratio=float(np.exp(m)), ci=[float(np.exp(lo)), float(np.exp(hi))], wins=int((per < 0).sum()), n=int(per.size), verdict=verdict(m, lo, hi))
        for A, B in (("H_lib", "H_none"), ("J_warm", "J_none"), ("LOOM_tmpl", "LOOM_none"), ("H_none", "LOOM_none"), ("H_lib", "LOOM_tmpl")):
            for n in (5, 10, 20):
                js["b6"]["cmp"][f"{A}_vs_{B}@{n}_lives2-4"] = lr(A, B, n, [1, 2, 3])
                js["b6"]["cmp"][f"{A}_vs_{B}@{n}_probe"] = lr(A, B, n, [4])
        js["b6"]["gmeans"] = {c: {n: [float(np.exp(np.mean([np.log(max(r["res"][c][li][str(n)]["nmse"], 1e-12)) for r in B6]))) for li in range(5)] for n in (5, 10, 20)}
                              for c in B6[0]["res"]}
        js["b6"]["lib_block_admission"] = [[sum(1 for e in r["events"]["H_lib"][li] if "lib" in e["sig"] and e["ev"] == "PROMOTE") for li in range(5)] for r in B6]
        lines = ["**B-6 재사용 (생애 2–4 통합, 탐침 = 생애 5 poly)**", "", "| 비교 | 체크포인트 | 생애 | 비 | 구간 | 승/전체 | 판정 |", "|---|---:|---|---:|---|---:|---|"]
        for k, d in js["b6"]["cmp"].items():
            nm, rest = k.split("@"); n, lv = rest.split("_", 1)
            lines.append(f"| {nm} | {n} | {lv} | {d['ratio']:.3f} | [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}] | {d['wins']}/{d['n']} | {d['verdict']} |")
        md.append("\n".join(lines) + "\n")
    # ---------------- B-5 candidates
    B5 = sorted(glob.glob(os.path.join(runs, "R004_B5_candidates__*/*.json")))
    if B5:
        R5 = [json.load(open(f, encoding="utf-8")) for f in B5]
        assert len({(r["env"], r["root"]) for r in R5}) == len(R5), "duplicate B-5 (env, root)"
        js["b5"] = dict(n_raw=len(R5), by_env={})
        for env in sorted({r["env"] for r in R5}):
            D = [r for r in R5 if r["env"] == env]
            names = sorted({k for r in D for k in r["res"]})
            js["b5"]["by_env"][env] = {k: dict(gmean=float(np.exp(np.mean([np.log(max(r["res"][k]["nmse"]["mean"], 1e-12)) for r in D if k in r["res"]]))),
                                               median_item=None, n=sum(1 for r in D if k in r["res"]),
                                               gen_s2_s1=[r["res"][k].get("action_generators", {}).get("s2_over_s1") for r in D if k in r["res"]],
                                               floats=[r["res"][k]["floats"] for r in D if k in r["res"]][:1]) for k in names}
            for A in ("Cpar", "Dres", "Acf_jepa", "Acf_lin01", "Acf", "Bcf", "Bres", "GRU32", "ESN_L", "LOOM_full"):
                for B in ("Apar", "Acf", "GRU32"):
                    if A == B:
                        continue
                    xs = [np.log(max(r["res"][A]["nmse"]["mean"], 1e-12) / max(r["res"][B]["nmse"]["mean"], 1e-12)) for r in D if A in r["res"] and B in r["res"]]
                    if xs:
                        m, lo, hi = boot_ci(xs, 0.05 / 3)
                        js["b5"]["by_env"][env][f"{A}_vs_{B}"] = dict(ratio=float(np.exp(m)), ci=[float(np.exp(lo)), float(np.exp(hi))], wins=int(np.sum(np.array(xs) < 0)), n=len(xs), verdict=verdict(m, lo, hi))
        lines = ["**B-5 후보 구조 (80 에피소드, 3,000 단계, root 3개) — 평균 NMSE 기하평균**", ""]
        allk = ["LOOM_full", "ESN_L", "GRU32", "Acf", "Apar", "Cpar", "Dres", "Acf_lin01", "Acf_jepa", "Bcf", "Bres"]
        lines += ["| 세계 | " + " | ".join(allk) + " |", "|---|" + "---:|" * len(allk)]
        for env, st in js["b5"]["by_env"].items():
            lines.append(f"| {env} | " + " | ".join((f"{st[k]['gmean']:.4g}" if k in st and isinstance(st[k], dict) and "gmean" in st[k] else "—") for k in allk) + " |")
        md.append("\n".join(lines) + "\n")
    json.dump(js, open(os.path.join(outd, "R004_ANALYSIS.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(outd, "R004_ANALYSIS_DIGEST_KO.md"), "w", encoding="utf-8", newline="\n").write("\n".join(md))
    print("written", list(js.keys()))
