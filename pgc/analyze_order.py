"""Pre-registered PGC-002 analysis: library (full, gen1) x search order (size, contrib).
Decision rules are fixed in pgc/registry/PREREGISTRATION_PGC002.md."""

import argparse
import itertools
import json
import statistics

from .analyze import correct_by_period, cpu_matched_correct, decide, load, n_correct, n_false

N_WORLDS = 10
N_PHENOMENA = 32
CEILING = 0.9 * N_PHENOMENA
CONDS = ("full", "gen1", "full_contrib", "gen1_contrib")


def sign_flip_p_two_sided(diffs):
    obs = abs(sum(diffs))
    hits = 0
    total = 0
    for signs in itertools.product((1, -1), repeat=len(diffs)):
        total += 1
        if abs(sum(s * d for s, d in zip(signs, diffs))) >= obs:
            hits += 1
    return hits / total


def contrast(docs, seeds, terms, metric):
    """Per-world sum of coef * metric(condition); decided with the PGC-001 rule."""
    rows = []
    for s in seeds:
        vals = {c: metric(docs[(s, c)]) for c, _ in terms}
        d = sum(k * vals[c] for c, k in terms)
        rows.append((s, vals, None, d))
    res = decide(rows)
    res["p_two_sided"] = sign_flip_p_two_sided([r[3] for r in rows])
    res["losses"] = sum(1 for r in rows if r[3] < 0)
    return res


def correct_depths(d):
    depth = {w["pid"]: w["depth"] for w in d["evaluator"]["world"]}
    return [depth[p] for p in d["evaluator"]["score"]["correct_final"]]


def n_correct_deep(d):
    return sum(1 for x in correct_depths(d) if x >= 2)


def n_correct_using_gen2(d):
    """Correct final explanations whose construction tree at establishment contains an acquired
    atom of generation >= 2. The final record cannot be used: a promoted explanation is itself
    an atom there and its tree collapses to that atom."""
    atoms = d["core"]["atoms"]
    correct = set(d["evaluator"]["score"]["correct_final"])
    trees = {}
    for ev in d["core"]["events"]:
        if ev["type"] == "establish":
            trees[ev["pid"]] = ev["tree"]
        elif ev["type"] == "retract":
            trees.pop(ev["pid"], None)
    n = 0
    for pid in correct:
        stack = [trees[pid]]
        hit = False
        while stack and not hit:
            t = stack.pop()
            if isinstance(t, list):
                stack.extend(t)
            elif t is not None and atoms[str(t)].get("generation", 0) >= 2:
                hit = True
        n += hit
    return n


def process(d):
    logs = d["core"]["period_logs"]
    newly = [lg["period"] for lg in logs if lg["newly_established"] > 0]
    return {
        "visited": logs[-1]["visited"],
        "allocs": d["core"]["totals"]["allocs"],
        "observations": d["core"]["totals"]["observations"],
        "max_size_by_period": [lg["max_size"] for lg in logs],
        "full_cost_by_period": [lg["full_cost"] for lg in logs],
        "budget_stop_periods": sum(1 for lg in logs if lg["budget_stop"]),
        "last_period_with_new_establishment": max(newly, default=0),
        "library": len(d["core"]["library_order"]),
        "order_cpu_sec": logs[-1]["order_cpu_sec"],
        "core_cpu_sec": logs[-1]["cpu_sec"],
        "false_establish": n_false(d),
        "retractions": d["evaluator"]["score"]["n_retractions"],
    }


def cpu_matched(docs, seeds, treat, control):
    rows = []
    for s in seeds:
        budget = docs[(s, control)]["core"]["period_logs"][-1]["cpu_sec"]
        t = cpu_matched_correct(docs[(s, treat)], budget)
        c = n_correct(docs[(s, control)])
        rows.append((s, t, c, t - c))
    return decide(rows)


def analyze(out_dir):
    docs = load(out_dir)
    seeds = sorted({s for s, _ in docs})
    complete = [s for s in seeds if all((s, c) in docs for c in CONDS)]
    out = {"seeds": seeds, "complete_seeds": complete, "complete_ok": len(complete) == N_WORLDS}
    per = {}
    for s in complete:
        per[s] = {}
        for c in CONDS:
            d = docs[(s, c)]
            per[s][c] = {"correct": n_correct(d), "correct_depth_ge2": n_correct_deep(d),
                         "correct_using_gen2_atom": n_correct_using_gen2(d),
                         "correct_by_period": correct_by_period(d), **process(d)}
    out["per_world"] = per
    if not complete:
        return out
    means = {c: statistics.mean(n_correct(docs[(s, c)]) for s in complete) for c in CONDS}
    out["mean_correct"] = means
    out["ceiling"] = {c: means[c] >= CEILING for c in CONDS}
    out["H1_interaction"] = contrast(docs, complete, [("full_contrib", 1), ("gen1_contrib", -1),
                                                      ("full", -1), ("gen1", 1)], n_correct)
    out["H2_full_vs_gen1_contrib"] = contrast(docs, complete, [("full_contrib", 1), ("gen1_contrib", -1)], n_correct)
    out["H3_contrib_vs_size_full"] = contrast(docs, complete, [("full_contrib", 1), ("full", -1)], n_correct)
    out["H4_contrib_vs_size_gen1"] = contrast(docs, complete, [("gen1_contrib", 1), ("gen1", -1)], n_correct)
    out["R_full_vs_gen1_size"] = contrast(docs, complete, [("full", 1), ("gen1", -1)], n_correct)
    out["secondary"] = {
        "deep_interaction": contrast(docs, complete, [("full_contrib", 1), ("gen1_contrib", -1),
                                                      ("full", -1), ("gen1", 1)], n_correct_deep),
        "false_establish_contrib_minus_size_full": contrast(docs, complete, [("full_contrib", 1), ("full", -1)], n_false),
        "false_establish_contrib_minus_size_gen1": contrast(docs, complete, [("gen1_contrib", 1), ("gen1", -1)], n_false),
        "cpu_matched_H2": cpu_matched(docs, complete, "full_contrib", "gen1_contrib"),
        "cpu_matched_H3": cpu_matched(docs, complete, "full_contrib", "full"),
    }
    h1, h2, h3, h4 = (out[k]["supported"] for k in ("H1_interaction", "H2_full_vs_gen1_contrib",
                                                     "H3_contrib_vs_size_full", "H4_contrib_vs_size_gen1"))
    saturated = any(out["ceiling"].values())
    if h1 and h2:
        reading = "masked: higher-generation value appears only under contribution order"
    elif h3 and h4 and not h1:
        reading = "general search improvement, not a higher-generation effect"
    elif h1 and h3 and not h2:
        reading = "contribution order relieves the larger library, but full does not exceed gen1"
    elif saturated:
        reading = "inconclusive: at least one condition at ceiling"
    else:
        reading = "no registered pattern; read each hypothesis separately"
    out["registered_reading"] = reading
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--save")
    args = ap.parse_args()
    text = json.dumps(analyze(args.out_dir), indent=1, default=str)
    if args.save:
        with open(args.save, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text)


if __name__ == "__main__":
    main()