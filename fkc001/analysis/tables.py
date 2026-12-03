"""analysis.json -> results/TABLES.md (deterministic)."""
import json
import os
from collections import Counter

from fkc001.experiments.common import ALIAS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")


def f(x, d=3):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def cis(c, d=3):
    if c is None or c.get("mean") is None:
        return "–"
    if c.get("lo") is None:
        return f(c["mean"], d)
    return f"{f(c['mean'], d)} [{f(c['lo'], d)}, {f(c['hi'], d)}]"


def nm(w):
    return ALIAS.get(w, w)


def e1_tables(r, L):
    L.append("## E1 자율 발달 (300 CPU초, 시드 3개)\n")
    L.append("| 인스턴스 | 거짓 법칙 | 인증/최대 수준 | 비정의 공리 | 법칙 | 보조정리 | 강등 | gap/공리 | PC 격자 [95% CI] | PC 미경험 m [95% CI] | 자기 정지 t(s) | e-graph 증명률 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for w, x in r.items():
        L.append(f"| {nm(w)} | {x['laws_false']} | {x['n_cert']}/{x['max_level']} | {x['axioms_nondef']} | {x['n_laws']} | {x['lemmas']} | {x['demoted']} | {x['gaps_per_axiom']} | {cis(x['PC'])} | {cis(x['PC_held'])} | {[f(t, 1) for t in x['saturated_t']]} | {x['eg_proved_frac']} |")
    L.append("\n### E1 인자 수별 PC (시드별)\n")
    L.append("| 인스턴스 | " + " | ".join(f"m={m}" for m in range(2, 8)) + " |")
    L.append("|---|" + "---|" * 6)
    for w, x in r.items():
        cells = []
        for m in range(2, 8):
            v = x["PC_by_m"].get(str(m), x["PC_by_m"].get(m))
            cells.append(", ".join(f(a, 3) for a in v) if v else "")
        L.append(f"| {nm(w)} | " + " | ".join(cells) + " |")
    L.append("\n### E1 자기 평가 상태 (수준: 상태, 시드별 빈도)\n")
    for w, x in r.items():
        per_level = {}
        for st in x["states"]:
            for m, s in st.items():
                per_level.setdefault(int(m), Counter())[s] += 1
        L.append(f"- {nm(w)}: " + "; ".join(f"m{m}: " + ", ".join(f"{s}×{c}" for s, c in cnt.items())
                                          for m, cnt in sorted(per_level.items())))
    L.append("\n### E1 개념, 기저, 논문 항진식\n")
    for w, x in r.items():
        bn = [(b or {}).get("basis_derived") for b in x["basis_nf"]]
        bs = [(b or {}).get("basis_size") for b in x["basis_nf"]]
        bd = [(b or {}).get("proved") for b in x["basis_ded"]]
        taut = [(b or {}).get("paper_tautologies") for b in x["basis_nf"]]
        tt = [f"{sum(v.values())}/{len(v)}" for v in taut if v]
        L.append(f"- {nm(w)}: 개념 {x['concepts']}; 기저 nf {bn}/{bs[0] if bs else '–'}, 연역 {bd}; 논문 항진식(nf) {tt if tt else '–'}; 도식 법칙 {x['schema_laws']}")
    L.append("\n### E1 능력 (k=2, 3항 함수 중 도달 가능한 것의 최소 구성 크기)\n")
    L.append("| 인스턴스 | 도달(원시) | 도달(어휘) | 평균 크기 원시 | 평균 크기 어휘 | 크기≤4 원시 | 크기≤4 어휘 |")
    L.append("|---|---|---|---|---|---|---|")
    for w, x in r.items():
        for c in x["cap"]:
            if c:
                L.append(f"| {nm(w)} | {c['reach_prim']} | {c['reach_vocab']} | {f(c['mean_size_prim'], 2)} | {f(c['mean_size_vocab'], 2)} | {c['within4_prim']} | {c['within4_vocab']} |")
    L.append("\n### E1 CPU 배분 (시드 평균 초)\n")
    keys = ["explore", "law_extraction", "egraph", "consolidate", "abstraction", "schema"]
    L.append("| 인스턴스 | " + " | ".join(keys) + " |")
    L.append("|---|" + "---|" * len(keys))
    for w, x in r.items():
        L.append(f"| {nm(w)} | " + " | ".join(f(sum(t.get(k, 0) for t in x["tstat"]) / len(x["tstat"]), 1) for k in keys) + " |")


def e2_tables(r, L):
    L.append("\n## E2 절제 (180 CPU초, 시드 4개, 같은 시드끼리 짝지음, 차이 = 조건 − FULL)\n")
    if not r["contrasts"]:
        L.append("(결과 없음)")
        return
    L.append("| 대비 | 예측 | " + " | ".join(nm(w) for w in sorted(next(iter(r["contrasts"].values()))["per_world"])) + " | 종합 |")
    worlds = sorted(next(iter(r["contrasts"].values()))["per_world"])
    L.append("|---|---|" + "---|" * len(worlds) + "---|")
    for k, c in sorted(r["contrasts"].items(), key=lambda kv: (not kv[1]["predicted"], kv[0])):
        if not c["predicted"] and k.split(":")[1] not in ("PC_grid", "n_axioms_nondef", "n_cert"):
            continue
        dr = {-1: "감소", 1: "증가", 0: "방향 없음"}[c["direction"]]
        cells = [f"{cis(c['per_world'][w])} {c['per_world'][w]['label']}" for w in worlds]
        L.append(f"| {k} | {dr if c['predicted'] else '(보조)'} | " + " | ".join(cells) + f" | {c['overall'] or '–'} |")
    L.append(f"\n거짓 법칙 합계 {r['laws_false']}, 잘못된 인증 {r['false_cert']}, 실행 {r['n_runs']}\n")
    L.append("### E2 원값 (조건별 평균 [95% CI])\n")
    L.append("| 인스턴스 | 조건 | PC 격자 | PC 미경험 | 비정의 공리 | 인증 수준 수 |")
    L.append("|---|---|---|---|---|---|")
    for k in sorted(r["raw"]):
        w, c = k.split("|")
        x = r["raw"][k]
        L.append(f"| {nm(w)} | {c} | {cis(x['PC_grid'])} | {cis(x['PC_held'])} | {cis(x['n_axioms_nondef'], 1)} | {cis(x['n_cert'], 2)} |")


def e3_tables(r, L):
    L.append("\n## E3 지식 → 새 영역 발견 (미경험 수준 m*, 40 CPU초)\n")
    L.append("| 인스턴스 | 상태 | PC 이전 | PC 이후 | gap/항 | 인증 시간(s) | 인증 수 | 공리 이후 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for w, x in r["per_world"].items():
        for s, v in x["states"].items():
            L.append(f"| {nm(w)} | {s} | {cis(v['PC_before'])} | {cis(v['PC_after'])} | {cis(v['gap_rate'], 4)} | {cis(v['t_cert'], 2)} | {v['certified']}/3 | {cis(v['axioms_after'], 1)} |")
    L.append("\n| 인스턴스 | 1.0 − cold: PC 이후 | gap/항 | 인증 시간 |")
    L.append("|---|---|---|---|")
    for w, x in r["per_world"].items():
        c = x["warm_minus_cold"]
        L.append(f"| {nm(w)} | {cis(c['PC_after'])} {c['PC_after']['label']} | {cis(c['gap_rate'], 4)} {c['gap_rate']['label']} | {cis(c['t_cert'], 2)} {c['t_cert']['label']} |")
    L.append(f"\n종합: {r['overall']}\n")


def e4_tables(r, L):
    L.append("\n## E4 표현 한계 vs 포화 (law_vmax=2 vs 제한 없음, 60 CPU초)\n")
    L.append("| 인스턴스 | law_vmax | 인증 수준 | 상태 | 표현 불가 법칙 | PC 격자 |")
    L.append("|---|---|---|---|---|---|")
    for k in sorted(r["cells"]):
        w, lv = k.split("|")
        for x in r["cells"][k]:
            st = ", ".join(f"m{m}:{s}" for m, s in sorted(x["states"].items(), key=lambda kv: int(kv[0])))
            L.append(f"| {nm(w)} | {lv} | {x['certified']} | {st} | {x['unrep']} | {f(x['PC_grid'])} |")
    L.append(f"\nH8 요약: {r['h8']}\n")


def main():
    with open(os.path.join(OUT, "analysis.json"), encoding="utf-8") as fh:
        a = json.load(fh)
    L = ["# FKC-001 결과 표 (자동 생성: fkc001/analysis/tables.py)\n"]
    for name, fn in (("e1", e1_tables), ("e2", e2_tables), ("e3", e3_tables), ("e4", e4_tables)):
        d = a.get(name, {})
        if "result" in d and d["result"]:
            try:
                fn(d["result"], L)
            except Exception as e:
                L.append(f"\n({name} 표 생성 실패: {e!r})\n")
            if d.get("failures"):
                L.append(f"\n{name} 실패 작업: {[x['id'] for x in d['failures']]}\n")
        else:
            L.append(f"\n## {name}: 결과 없음 {d.get('error', '')[-300:]}\n")
    with open(os.path.join(OUT, "TABLES.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote TABLES.md", len(L))


if __name__ == "__main__":
    main()
