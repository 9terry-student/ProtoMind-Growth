"""Pre-registered PGC-001 analysis. Reads one JSON per (world, condition) and applies the
fixed decision rules in pgc/registry/PREREGISTRATION.md."""

import argparse
import itertools
import json
import os
import statistics

N_WORLDS = 10
MIN_WINS = 7
ALPHA = 0.05
DEPTH_TARGET = 3
DEPTH_WORLDS = 5
CONDS = ("full", "noreuse", "intrinsic", "random", "probe_random", "gen1")


def load(out_dir):
    docs = {}
    for name in os.listdir(out_dir):
        if name.endswith(".json"):
            with open(os.path.join(out_dir, name), encoding="utf-8") as fh:
                d = json.load(fh)
            docs[(d["world_seed"], d["condition"])] = d
    return docs


def sign_flip_p(diffs):
    """Exact one-sided p for mean(diffs) > 0 under random sign flips."""
    obs = sum(diffs)
    n = len(diffs)
    hits = 0
    total = 0
    for signs in itertools.product((1, -1), repeat=n):
        total += 1
        if sum(s * d for s, d in zip(signs, diffs)) >= obs:
            hits += 1
    return hits / total


def decide(rows):
    diffs = [r[3] for r in rows]
    wins = sum(1 for d in diffs if d > 0)
    p = sign_flip_p(diffs)
    return {
        "rows": rows,
        "wins": wins,
        "ties": sum(1 for d in diffs if d == 0),
        "mean_diff": statistics.mean(diffs),
        "p_one_sided": p,
        "supported": wins >= MIN_WINS and p <= ALPHA and statistics.mean(diffs) > 0,
    }


def paired(docs, seeds, a, b, metric):
    rows = []
    for s in seeds:
        va = metric(docs[(s, a)])
        vb = metric(docs[(s, b)])
        rows.append((s, va, vb, va - vb))
    return decide(rows)


def cpu_matched(docs, seeds, control):
    """full's correct count at the last period whose cumulative Core CPU <= control's total Core CPU."""
    rows = []
    for s in seeds:
        budget_cpu = docs[(s, control)]["core"]["period_logs"][-1]["cpu_sec"]
        f = cpu_matched_correct(docs[(s, "full")], budget_cpu)
        c = n_correct(docs[(s, control)])
        rows.append((s, f, c, f - c))
    return decide(rows)


def n_correct(d):
    return d["evaluator"]["score"]["n_correct_final"]


def n_false(d):
    return d["evaluator"]["score"]["n_false_establish_events"]


def correct_chain_depth(d, flag):
    nec = d["evaluator"]["necessity"]
    if not nec:
        return 0
    atoms = nec["atoms"]
    ok = d["evaluator"]["score"]["atom_correct"]
    memo = {}

    def depth(a):
        if a not in memo:
            memo[a] = 1
            best = 1
            for b, v in atoms[a]["parents"].items():
                if v[flag] and b in atoms and ok.get(b):
                    best = max(best, 1 + depth(b))
            memo[a] = best
        return memo[a]

    return max((depth(a) for a in atoms if ok.get(a)), default=0)


def generation_profile(d):
    """Counts of explanation atoms by provenance generation, all and evaluator-correct."""
    ok = d["evaluator"]["score"]["atom_correct"]
    allg, corr = {}, {}
    for k, m in d["core"]["atoms"].items():
        if m["source"] != "explanation":
            continue
        g = m["generation"]
        allg[g] = allg.get(g, 0) + 1
        if ok.get(k):
            corr[g] = corr.get(g, 0) + 1
    return {"all": dict(sorted(allg.items())), "correct": dict(sorted(corr.items()))}


def correct_by_period(d):
    """Evaluator-correct established phenomena at the end of each period, replaying events."""
    verdict = {(e["pid"], e["eid"], e["period"]): e["correct"] for e in d["evaluator"]["score"]["establish_events"]}
    state = {}
    counts = {}
    events = d["core"]["events"]
    i = 0
    for lg in d["core"]["period_logs"]:
        p = lg["period"]
        while i < len(events) and events[i]["period"] <= p:
            ev = events[i]
            if ev["type"] == "establish":
                state[ev["pid"]] = verdict[(ev["pid"], ev["eid"], ev["period"])]
            elif ev["type"] == "retract":
                state[ev["pid"]] = False
            i += 1
        counts[p] = sum(1 for v in state.values() if v)
    return counts


def cpu_matched_correct(d, cpu_budget):
    """Correct count at the last period whose cumulative Core CPU does not exceed cpu_budget."""
    by_p = correct_by_period(d)
    best = 0
    for lg in d["core"]["period_logs"]:
        if lg["cpu_sec"] <= cpu_budget:
            best = by_p[lg["period"]]
    return best


def analyze(out_dir):
    docs = load(out_dir)
    seeds = sorted({s for s, _ in docs})
    conds = sorted({c for _, c in docs})
    per = {}
    for s in seeds:
        per[s] = {}
        for c in conds:
            d = docs.get((s, c))
            if d is None:
                continue
            sc = d["evaluator"]["score"]
            per[s][c] = {
                "correct": sc["n_correct_final"],
                "wrong_final": sc["n_wrong_final"],
                "unresolved_final": len(sc["unresolved_final"]),
                "fallback_inputs_final": sc["n_fallback_inputs_final"],
                "false_establish": sc["n_false_establish_events"],
                "unresolved_establish": sc["n_unresolved_establish_events"],
                "retractions": sc["n_retractions"],
                "library": len(d["core"]["library_order"]),
                "evals": d["core"]["totals"]["evals"],
                "allocs": d["core"]["totals"]["allocs"],
                "observations": d["core"]["totals"]["observations"],
                "core_cpu_sec": d["core"]["period_logs"][-1]["cpu_sec"],
                "total_cpu_sec": d["cost"]["total_cpu_sec"],
                "correct_levels": sc["correct_levels"],
            }
            if c in ("full", "gen1"):
                gens = generation_profile(d)
                per[s][c]["generations_all"] = gens["all"]
                per[s][c]["generations_correct"] = gens["correct"]
            if c == "full":
                per[s][c]["single_parent_dl_chain_depth"] = correct_chain_depth(d, "dl_necessary")
                per[s][c]["single_parent_frontier_chain_depth"] = correct_chain_depth(d, "frontier_necessary")
    complete = [s for s in seeds if all((s, c) in docs for c in CONDS)]
    out = {"seeds": seeds, "complete_seeds": complete, "complete_ok": len(complete) == N_WORLDS, "per_world": per}
    if complete:
        out["H1_full_vs_noreuse"] = paired(docs, complete, "full", "noreuse", n_correct)
        out["H2a_full_vs_intrinsic"] = paired(docs, complete, "full", "intrinsic", n_correct)
        out["H2b_full_vs_random"] = paired(docs, complete, "full", "random", n_correct)
        dl_depths = [correct_chain_depth(docs[(s, "full")], "dl_necessary") for s in complete]
        out["H3a_structural_chain_depth"] = {
            "dl_depths": dl_depths,
            "frontier_depths": [correct_chain_depth(docs[(s, "full")], "frontier_necessary") for s in complete],
            "worlds_depth_ge_target": sum(1 for x in dl_depths if x >= DEPTH_TARGET),
            "supported": sum(1 for x in dl_depths if x >= DEPTH_TARGET) >= DEPTH_WORLDS,
        }
        out["H3b_full_vs_gen1"] = paired(docs, complete, "full", "gen1", n_correct)
        out["cpu_matched_robustness"] = {c: cpu_matched(docs, complete, c) for c in ("noreuse", "intrinsic", "random", "gen1")}
        out["correct_by_period"] = {f"{s}_{c}": correct_by_period(docs[(s, c)]) for s in complete for c in CONDS}
        out["H4_probe_design"] = {
            "false_establish_random_minus_full": paired(docs, complete, "probe_random", "full", n_false),
            "correct_full_minus_random": paired(docs, complete, "full", "probe_random", n_correct),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--save")
    args = ap.parse_args()
    res = analyze(args.out_dir)
    text = json.dumps(res, indent=1, default=str)
    if args.save:
        with open(args.save, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
