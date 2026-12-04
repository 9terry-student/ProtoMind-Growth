"""Markdown tables from runs_fkc002/analysis/verdicts_<part>.json (layout fixed before
results were inspected).  Run: python -m fkc002.analysis.tables <part> [out.md]"""
import json
import os
import sys

import numpy as np

from fkc002.experiments import exp_e2, exp_e3, exp_e5
from fkc002.experiments.common import ALIAS, INSTANCES
from fkc002.experiments.runner import RUNS

SEEDS = range(3)


def name(w):
    return ALIAS.get(w, w)


def fmt(x, d=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def mean(xs, d=3):
    xs = [x for x in xs if x is not None]
    return fmt(float(np.mean(xs)), d) if xs else "—"


def seeds(xs):
    return "/".join(fmt(x, 0) if isinstance(x, (int, float)) and float(x).is_integer() else fmt(x, 2) for x in xs)


def md(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pc_min(row):
    vals = [p for p in row["PC"].values() if p is not None]
    return min(vals) if vals else None


def verdict_table(v):
    rows = []
    for k, x in v.items():
        if isinstance(x, dict) and "verdict" in x:
            rows.append((k, x["verdict"]))
        elif isinstance(x, dict):
            rows += [(f"{k}.{k2}", y["verdict"]) for k2, y in x.items() if isinstance(y, dict) and "verdict" in y]
    return md(["판정 항목", "결과"], rows)


def e1(v):
    t = v["E1_table"]
    rows = []
    for w in INSTANCES:
        r = {c: [t[f"{w}|{c}|s{s}"] for s in SEEDS] for c in ("FKC2", "FKC1", "QS")}
        if any(x is None for xs in r.values() for x in xs):
            rows.append([name(w)] + ["(결측)"] * 9)
            continue
        f2 = r["FKC2"]
        rows.append([name(w), seeds([x["n_theory"] for x in f2]), seeds([x["n_theory"] for x in r["FKC1"]]),
                     seeds([x["n_theory"] for x in r["QS"]]),
                     mean([pc_min(x) for x in f2]), mean([pc_min(x) for x in r["FKC1"]]),
                     mean([pc_min(x) for x in r["QS"]]),
                     sum(x["R_status"] == "COMPLETE" for x in f2),
                     "/".join((x["stop"] or "budget").split("_")[0][:5] for x in f2),
                     mean([x["agent_t"] for x in f2], 0)])
    return md(["인스턴스", "이론 FKC2", "이론 FKC1", "이론 QS", "PC최소 FKC2", "PC최소 FKC1", "PC최소 QS",
               "R COMPLETE(FKC2)", "FKC2 종료", "FKC2 CPU초"], rows)


def e3(v):
    rows = []
    for w in exp_e3.WORLDS:
        r = v["H6_rows"][w]
        f = [r.get(f"FKC2_{s}") for s in ("cold", "warm")]
        g = [r.get(f"FKC1_{s}") for s in ("cold", "warm")]
        if None in f or None in g:
            rows.append([name(w)] + ["(결측)"] * 8)
            continue
        frac = [f"{sum(x['derivable'])}/{sum(x['checked'])}" for x in (f[1], g[1])]
        rows.append([name(w), seeds(f[0]["t"]), seeds(f[1]["t"]), mean(f[1]["pc_before"]),
                     seeds(f[0]["new_axioms"]) + " → " + seeds(f[1]["new_axioms"]), seeds(f[1]["new_certified"]),
                     r["interpretation"], seeds(g[0]["t"]) + " / " + seeds(g[1]["t"]), " · ".join(frac)])
    return md(["세계", "FKC2 cold 초", "FKC2 warm 초", "warm 사전 PC", "새 공리 cold→warm", "warm 새 인증 공리",
               "해석", "FKC1 cold / warm 초", "도출 가능 FKC2 · FKC1"], rows)


def e4(v):
    rows = []
    for jid, r in sorted(v["H7"]["rows"].items()):
        st = {x["m"]: x for x in r["steps"]}
        rows.append([jid, fmt(r["restore"], 2)] + [f"{'인증' if st[m]['certified'] else '미인증'} · 새 법칙 "
                                                   f"{st[m]['new_laws']} · PC {fmt(st[m]['pc_after'].get(str(m)), 3)}"
                                                   for m in (4, 5)])
    return md(["실행", "복원 CPU초", "m=4", "m=5"], rows)


def e5(v):
    rows = []
    for n in exp_e5.TESTS:
        r = v["H8"]["rows"][n]
        if None in (r["COLD"], r["LIB"], r["LIB_RAND"]):
            rows.append([n] + ["(결측)"] * 6)
            continue
        rows.append([n, seeds(r["COLD"]["time"]), seeds(r["LIB"]["time"]), seeds(r["LIB_RAND"]["time"]),
                     seeds([int(x) for x in r["lib_faster"]]), seeds([int(x) for x in r["rand_faster"]]),
                     f"{seeds(r['LIB']['library_added'])} / {seeds(r['LIB']['library_tests'])}"])
    return md(["시험 세계", "COLD 초", "LIB 초", "LIB_RAND 초", "LIB 더 빠름", "RAND 더 빠름", "LIB 추가/시험"], rows)


def e2(v):
    t = v["E2_table"]
    rows = []
    for w in exp_e2.WORLDS:
        for c in ["FKC2"] + exp_e2.CONDS:
            r = [t.get(f"{w}|{c}|s{s}") for s in SEEDS]
            if None in r:
                rows.append([name(w), c] + ["(결측)"] * 4)
                continue
            rows.append([name(w), "FULL" if c == "FKC2" else c, seeds([x["n_theory"] for x in r]),
                         mean([pc_min(x) for x in r]), sum(x["R_status"] == "COMPLETE" for x in r),
                         mean([x["agent_t"] for x in r], 0)])
    return md(["세계", "조건", "이론 크기", "PC최소", "R COMPLETE", "CPU초"], rows)


def main():
    part = sys.argv[1]
    v = json.load(open(os.path.join(RUNS, "analysis", f"verdicts_{part}.json"), encoding="utf-8"))
    out = ["## 판정", verdict_table(v), "", "## 비용", "```", json.dumps(v["ledger"], indent=1), "```"]
    for key, fn, title in (("E1_table", e1, "E1"), ("H6_rows", e3, "E3"), ("H7", e4, "E4"),
                           ("H8", e5, "E5"), ("E2_table", e2, "E2")):
        if key in v:
            out += ["", f"## {title}", fn(v)]
    text = "\n".join(out) + "\n"
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
