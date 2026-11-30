"""Markdown tables for the R006 results document, generated from analysis_r006/R006_ANALYSIS.json and
R006_HYPOTHESES_AND_VERDICTS.json (no hand transcription). Output: analysis_r006/R006_RESULTS_TABLES_KO.md"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
A = json.load(open(os.path.join(REPO, "analysis_r006", "R006_ANALYSIS.json"), encoding="utf-8"))
V = json.load(open(os.path.join(REPO, "R006_HYPOTHESES_AND_VERDICTS.json"), encoding="utf-8"))
L = []


def f(x, d=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{d}g}"
    return str(x)


def cmp_row(name, c):
    if not c or c.get("n", 0) < 2:
        return f"| {name} | — | — | — | — |"
    return f"| {name} | {c['ratio']:.3g} | [{c['lo']:.3g}, {c['hi']:.3g}] | {c['wins']}/{c['n']} | {c['verdict']} |"


# ---- E1
L.append("## E1 — 전향 전문가 학습 (평가자 NMSE, root 기하평균)\n")
for g, G in A.get("E1", {}).get("groups", {}).items():
    ev = G["eval_gmean"]; last = [k.split(":")[0] for k in ev][0] if ev else "?"
    evs = ("alt", "u") if g.startswith("E1b") else ("u", "shift")
    cols = ["kc:mpp", "kc:pa", "kc:K", "kc:Mfull", "all:mpp", "R005_sel", "R005_bma", "GRU", "ESN_L", "LOOM_full"]
    L.append(f"**{g}** (n = {G['n']})\n")
    L.append("| 평가 | " + " | ".join(cols) + " |"); L.append("|---|" + "---:|" * len(cols))
    for e in evs:
        L.append(f"| {e} | " + " | ".join(f(ev.get(f"{last}:{c}_{e}")) for c in cols) + " |")
    L.append("")
    L.append("| 비교 | 비 | 95% 구간 | 승/root | 판정 |"); L.append("|---|---:|---|---:|---|")
    for k, c in G["comparisons"].items():
        if any(s in k for s in ("R005_sel", "R005_bma", "vs GRU", "minLOOMGRU", "minESNGRU", "best_expert", "kc:pa vs", "all:mpp vs all:e:GRU", "vs LOOM_full")):
            L.append(cmp_row(k, c))
    L.append("")
# ---- E3
L.append("## E3 — 문맥 보존·재활성화 (전향 log MSE의 기하평균 → 비)\n")
for g, G in A.get("E3", {}).get("groups", {}).items():
    L.append(f"**{g}** (n = {G['n']}; 탄생 library {G['births']['library']:.2f}, restart {G['births']['restart']:.2f}, 재활성화 {G['births']['reactivations']:.2f})\n")
    L.append("| 비교 | 비 | 95% 구간 | 승/root | 판정 |"); L.append("|---|---:|---|---:|---|")
    for k, c in G["comparisons"].items():
        if any(s in k for s in ("ret_first5: library:inf vs restart", "ret_first5: library:inf vs pool1", "ret_first5: library:inf vs oracle", "ret_first5: library:inf vs GRU",
                                "B_first5: library:inf vs pool1", "ev@41: library:inf vs restart", "ev@45: library:inf vs restart", "drift: library:inf vs restart",
                                "drift: library:inf vs pool1", "drift: library:inf vs window10", "post: library:inf vs restart", "drift: library:inf vs GRU", "B_late: library:inf vs restart")):
            L.append(cmp_row(k, c))
    L.append("")
# ---- E2
L.append("## E2 — 가설 조건 탐구 (행동하는 Core의 풀 mpp, 평가자 NMSE)\n")
for w, G in A.get("E2", {}).get("worlds", {}).items():
    gm = G["gmean"]
    L.append(f"**{w}** (root {G['n_roots']}; 숨은 상태 식별 정확도 KCon: " + ", ".join(f"{p} {f(a, 3)}" for p, a in (G['state_acc_KCon'] or {}).items()) + ")\n")
    pols = ("uniform", "info", "r005", "hcd_op", "hcd")
    L.append("| 평가 | " + " | ".join(pols) + " | GRUy(uniform) | GRUy(hcd) |"); L.append("|---|" + "---:|" * (len(pols) + 2))
    for e in ("u", "shift", "charge"):
        if f"uniform:KCon:mpp_{e}" in gm:
            L.append(f"| {e} | " + " | ".join(f(gm.get(f"{p}:KCon:mpp_{e}")) for p in pols) + f" | {f(gm.get(f'uniform:GRUy:full_{e}'))} | {f(gm.get(f'hcd:GRUy:full_{e}'))} |")
    L.append(f"| 결정 과제 | " + " | ".join(f(gm.get(f"{p}:KCon:ctrl_mpp")) for p in pols) + " | — | — |")
    L.append(f"| 이후 학습 (전향) | " + " | ".join(f(gm.get(f"{p}:KCon:later_pq")) for p in pols) + " | — | — |")
    L.append("")
    L.append("| 비교 | 비 | 95% 구간 | 승/root | 판정 |"); L.append("|---|---:|---|---:|---|")
    for k, c in G["comparisons"].items():
        if k.startswith(("u: hcd", "shift: hcd", "ctrl: hcd", "D later pq: hcd")) or ("hcd (" in k and k.startswith(("u: A", "u: B", "u: C", "shift: A", "shift: B", "shift: C"))) or k.startswith("ctrl: info"):
            L.append(cmp_row(k, c))
    L.append("")
# ---- E4
L.append("## E4 — 기능적 재사용\n")
for fam, G in A.get("E4", {}).get("families", {}).items():
    L.append(f"**{fam}** (생애열 {G['n_lifelines']})\n")
    L.append("| 비교 | 비 | 95% 구간 | 승/단위 | 판정 |"); L.append("|---|---:|---|---:|---|")
    for k, c in G["comparisons"].items():
        if any(s in k for s in ("pq2-5", "ev@3:", "ev@5:", "ev@20:", "pqall")) and ("noperm" not in k or fam.startswith("perm")):
            L.append(cmp_row(k, c))
    fl = G["first_live"]
    L.append("\n첫 LIVE 좌표 에피소드 (생애 2–4): " + "; ".join(f"{md}: {sum(1 for x in v if x is not None)}/{len(v)} 형성, 평균 " + (f"{sum(x for x in v if x is not None) / max(1, sum(1 for x in v if x is not None)):.1f}" if any(x is not None for x in v) else "—") for md, v in fl.items()) + "\n")
# ---- E5
L.append("## E5 — 합성과 법칙\n")
for w, G in A.get("E5", {}).get("a", {}).items():
    L.append(f"**E5a {w}** (n = {G['n']}): LIVE 합성 좌표 root별 {G['n_comp_live']}, 종류 {[x for x in G['live_composites'] if x]}\n")
    L.append("| 비교 | 비 | 95% 구간 | 승/root | 판정 |"); L.append("|---|---:|---|---:|---|")
    for k, c in G["comparisons"].items():
        L.append(cmp_row(k, c))
    L.append("")
L.append("| E5b 세계 | 정책 | 정답 조건 집합 | 거짓 공통 법칙 | n |"); L.append("|---|---|---:|---:|---:|")
for w, t in A.get("E5", {}).get("b", {}).items():
    for p, x in t.items():
        L.append(f"| {w} | {p} | {x['correct']:.3f} | {x['false_common']:.3f} | {x['n']} |")
L.append("")
# ---- E6
L.append("## E6 — 통합 순환\n")
for w, G in A.get("E6", {}).get("worlds", {}).items():
    L.append(f"**{w}** (root {G['n_roots']}; 상태 식별 {G['state_acc']}; 평균 {G['means']})\n")
    L.append("| 비교 | 비 | 95% 구간 | 승/root | 판정 |"); L.append("|---|---:|---|---:|---|")
    for k, c in G["comparisons"].items():
        if k.startswith("pq") or k.startswith(("ev@30", "ev@13", "ev@23")):
            L.append(cmp_row(k, c))
    L.append("")
# ---- verdict summary
L.append("## 가설 판정 요약\n")
L.append("| ID | 실험 | 주장 | 요약 판정 |"); L.append("|---|---|---|---|")
for h in V["hypotheses"]:
    L.append(f"| {h['id']} | {h['experiment']} | {h['claim']} | {h['summary']} |")
open(os.path.join(REPO, "analysis_r006", "R006_RESULTS_TABLES_KO.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("tables written", len(L), "lines")
