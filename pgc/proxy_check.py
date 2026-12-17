"""INQ-001 design v6 section 10: does the 16-leaf translation proxy separate the phenomena the Core
actually identified in the existing flat lifetimes (PGC-001 confirmatory)? Evaluator-side, no Core run.

Usage: python -m pgc.proxy_check pgc/results/confirmatory_v2 --save pgc/results/inq001_proxy_flat.json
"""

import argparse
import json
import os

from .evaluate import MAX_LEAVES, check_explanation, expand_sk
from .sk_translate import leaves, translate
from .world import World, expr_str

SEEDS = range(9201, 9211)
CONDITIONS = ("full", "noreuse", "gen1", "probe_random")
CUT = 16
AUC_MIN = 0.75
RATE_GAP_MIN = 0.25


def auc(pos, neg):
    """P(a random identified phenomenon has the smaller translation) + half the ties."""
    if not pos or not neg:
        return None
    return sum((p < n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(xs, ys):
    if len(xs) < 3:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return sxy / (sx * sy) if sx and sy else None


def phenomena(result_dir, seed, cond, world, trans):
    d = json.load(open(os.path.join(result_dir, f"{seed}_{cond}.json"), encoding="utf-8"))
    recorded = {p["pid"]: p["expr"] for p in d["evaluator"]["world"]}
    if any(recorded[p.pid] != expr_str(p.expr) for p in world.phenomena):
        raise ValueError(f"world {seed} differs from the record")
    core = d["core"]
    correct = set(d["evaluator"]["score"]["correct_final"])
    logs = core["period_logs"]
    rows = []
    for ph in core["phenomena"]:
        pid = ph["pid"]
        row = {"seed": seed, "pid": pid, "arity": ph["arity"], "leaves_translation": trans[pid],
               "identified": pid in correct}
        if row["identified"]:
            _, raw = expand_sk(core["atoms"], ph["explanation_tree"])
            est = [e for e in core["events"] if e["type"] == "establish" and e["pid"] == pid
                   and e["eid"] == ph["explanation"]][-1]
            row.update({"leaves_core_raw": raw, "raw_capped": raw > MAX_LEAVES,
                        "size_library_at_establishment": est["size"], "period": est["period"],
                        "allocs_at_establishment": logs[est["period"] - 1]["allocs"],
                        "seen_at_establishment": logs[est["period"] - 1]["seen"]})
        rows.append(row)
    return rows


def summarize(rows):
    pos = [r["leaves_translation"] for r in rows if r["identified"]]
    neg = [r["leaves_translation"] for r in rows if not r["identified"]]
    small = [r for r in rows if r["leaves_translation"] <= CUT]
    large = [r for r in rows if r["leaves_translation"] > CUT]
    rate = lambda rs: sum(r["identified"] for r in rs) / len(rs) if rs else None
    a = auc(pos, neg)
    gap = rate(small) - rate(large) if small and large else None
    ident = [r for r in rows if r["identified"]]
    by_world = {}
    for s in sorted({r["seed"] for r in rows}):
        w = [r for r in rows if r["seed"] == s]
        by_world[s] = auc([r["leaves_translation"] for r in w if r["identified"]],
                          [r["leaves_translation"] for r in w if not r["identified"]])
    return {
        "phenomena": len(rows), "identified": len(pos),
        "auc": a, "rate_le_cut": rate(small), "n_le_cut": len(small), "rate_gt_cut": rate(large), "n_gt_cut": len(large),
        "rate_gap": gap,
        "reading": None if a is None or gap is None else
        ("separates" if a >= AUC_MIN and gap >= RATE_GAP_MIN else "does not separate"),
        "auc_by_world": by_world,
        "identified_raw_below_translation": (sum(r["leaves_core_raw"] < r["leaves_translation"] for r in ident) / len(ident)
                                             if ident else None),
        "spearman_translation_vs_core_raw": spearman([r["leaves_translation"] for r in ident], [r["leaves_core_raw"] for r in ident]),
        "spearman_translation_vs_library_size": spearman([r["leaves_translation"] for r in ident],
                                                         [r["size_library_at_establishment"] for r in ident]),
        "spearman_translation_vs_allocs": spearman([r["leaves_translation"] for r in ident],
                                                   [r["allocs_at_establishment"] for r in ident]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--save")
    args = ap.parse_args()
    rows, semantic = {c: [] for c in CONDITIONS}, []
    for seed in SEEDS:
        world = World(seed, family="flat")
        trans = {}
        for p in world.phenomena:
            t = translate(p.expr, p.arity)
            trans[p.pid] = leaves(t)
            r = check_explanation(p, t)
            semantic.append({"seed": seed, "pid": p.pid, **r})
        for c in CONDITIONS:
            rows[c] += phenomena(args.result_dir, seed, c, world, trans)
    out = {
        "rules": {"cut": CUT, "auc_min": AUC_MIN, "rate_gap_min": RATE_GAP_MIN},
        "translation_check": {"phenomena": len(semantic), "correct": sum(s["correct"] for s in semantic),
                              "with_mismatch": sum(s["mismatched"] > 0 for s in semantic),
                              "unresolved_inputs": sum(s["unresolved"] for s in semantic),
                              "fallback_inputs": sum(s["fallback"] for s in semantic)},
        "summary": {c: summarize(rows[c]) for c in CONDITIONS},
        "rows": rows,
    }
    if args.save:
        with open(args.save, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in ("translation_check", "summary")}, indent=1))


if __name__ == "__main__":
    main()
