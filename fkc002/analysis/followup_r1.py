"""R1 exploratory follow-up verdicts (registry/FKC002_FOLLOWUP_R1.json), written before
any R1 run.  CONT is paired by seed with E1 FKC2 (FULL) and E1 QS.
Run: python -m fkc002.analysis.followup_r1  ->  runs_fkc002/analysis/followup_r1.{json,md}"""
import json
import os

import numpy as np

from fkc002.analysis.tables import md, mean, name, pc_min, seeds
from fkc002.analysis.verdicts import SEEDS, load, missing, run_row, unsound
from fkc002.experiments import exp_r1
from fkc002.experiments.runner import RUNS

MARGIN = 0.01
GAP = ["IMPF", "NAND", "NOR", "R3_11"]   # E1: seed-mean FKC2 PC_min < QS PC_min - 0.01 (fixed before R1)


def label6(passing, miss, veto):
    if veto:
        return veto
    if miss:
        return "UNRESOLVED"
    return "SUPPORT" if passing >= 5 else "PARTIAL" if passing >= 3 else "NOT_SUPPORTED"


def cont_row(run):
    row = run_row(run)
    summary = run["summary"]
    first = summary["first_exhausted"]
    probes = sum(level["probes"] for level in summary["levels"].values())
    remaining = probes - summary["probes_at_first_exhaustion"] if first and first[1] == "STAGNATION_RECOGNIZED" else 0
    return dict(row, first_exhausted=first, probes_after_stagnation=remaining)


def main():
    e1, _ = load("e1")
    r1, failed = load("r1")
    cpu = sum(r["run_meta"]["cpu"] for r in r1.values()) + sum(f["cpu"] for f in failed)
    rows = {}
    for w in exp_r1.WORLDS:
        rows[w] = {c: [summarize(runs[k]) if k in runs else None
                       for k in (f"{p}_{w}_{c}_s{s}" for s in SEEDS)]
                   for c, runs, p, summarize in (("FKC2", e1, "e1", run_row), ("QS", e1, "e1", run_row),
                                                  ("CONT", r1, "r1", cont_row))}
    all_cont = [j["id"] for j in exp_r1.jobs()]
    bad = unsound(r1)
    veto = "NOT_SUPPORTED" if bad else None
    miss_cont = missing(r1, all_cont)
    miss_full = missing(e1, [f"e1_{w}_FKC2_s{s}" for w in exp_r1.RICH for s in SEEDS])
    miss_qs = missing(e1, [f"e1_{w}_QS_s{s}" for w in GAP for s in SEEDS])
    out = dict(ledger=dict(jobs=len(r1), failed=[f["job"]["id"] for f in failed], absent=miss_cont,
                           cpu_h=round(cpu / 3600, 3)),
               unsound_runs=bad, missing_runs=miss_cont + miss_full + miss_qs, gap_instances=GAP, rows=rows)
    n_a = n_b = n_c = 0
    closed = []
    per = {}
    for w in exp_r1.RICH:
        f, q, k = rows[w]["FKC2"], rows[w]["QS"], rows[w]["CONT"]
        p = {}
        if None not in k:
            p["probes_after_stagnation"] = [x["probes_after_stagnation"] for x in k]
            n_a += all(x > 0 for x in p["probes_after_stagnation"])
        if None not in f + k:
            p.update(cont_pc_gt_full=[pc_min(x) > pc_min(y) for x, y in zip(k, f)],
                     pc_delta=[pc_min(x) - pc_min(y) for x, y in zip(k, f)],
                     theory_ratio=[x["n_theory"] / y["n_theory"] for x, y in zip(k, f)])
            n_b += all(p["cont_pc_gt_full"])
            n_c += all(r <= 1.25 for r in p["theory_ratio"])
        if None not in q + k:
            mk, mq = float(np.mean([pc_min(x) for x in k])), float(np.mean([pc_min(x) for x in q]))
            p.update(cont_pc_mean=mk, qs_pc_mean=mq, cont_minus_qs=mk - mq)
            if w in GAP and mk >= mq - MARGIN:
                closed.append(w)
        per[w] = p
    out["per_instance"] = per
    m_fc = miss_cont + miss_full
    out["R1a"] = dict(verdict=label6(n_a, miss_cont, veto), instances_passing=n_a)
    out["R1b"] = dict(verdict=label6(n_b, m_fc, veto), instances_passing=n_b)
    out["R1c"] = dict(verdict=label6(n_c, m_fc, veto), instances_passing=n_c)
    d_ = veto or ("UNRESOLVED" if miss_cont + miss_qs else
                  "SUPPORT" if len(closed) == len(GAP) else "PARTIAL" if closed else "NOT_SUPPORTED")
    out["R1d"] = dict(verdict=d_, instances_passing=len(closed), closed=closed, margin=MARGIN)
    d = os.path.join(RUNS, "analysis")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "followup_r1.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=str)
    tab = []
    for w in exp_r1.WORLDS:
        r = rows[w]
        if None in r["FKC2"] + r["QS"] + r["CONT"]:
            tab.append([name(w)] + ["(결측)"] * 8)
            continue
        tab.append([name(w)] + [seeds([x["n_theory"] for x in r[x_]]) for x_ in ("FKC2", "CONT", "QS")]
                   + [mean([pc_min(x) for x in r[x_]]) for x_ in ("FKC2", "CONT", "QS")]
                   + ["/".join(str(len(x["certified_levels"])) for x in r[x_]) for x_ in ("FKC2", "CONT")])
    text = ["## 판정 [탐색적]", md(["항목", "결과", "통과 인스턴스 (R1a–c: 풍부 6개 중, R1d: 격차 4개 중)"],
                                  [(k, out[k]["verdict"], out[k]["instances_passing"])
                                   for k in ("R1a", "R1b", "R1c", "R1d")]),
            "", "## 비용", "```", json.dumps(out["ledger"], indent=1), "```", "", "## R1",
            md(["인스턴스", "이론 FULL", "이론 CONT", "이론 QS", "PC최소 FULL", "PC최소 CONT", "PC최소 QS",
                "인증 수준 수 FULL", "인증 수준 수 CONT"], tab)]
    with open(os.path.join(d, "followup_r1.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(text) + "\n")
    print({k: out[k]["verdict"] for k in ("R1a", "R1b", "R1c", "R1d")}, "ledger", out["ledger"])


if __name__ == "__main__":
    main()
