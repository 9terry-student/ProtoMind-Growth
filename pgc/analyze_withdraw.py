"""Pre-registered PGC-004 analysis: after a shared history, the acquired atoms that explain
parents of open derived phenomena are kept, replaced by matched controls, or removed.
Decision rules are fixed in pgc/registry/PREREGISTRATION_PGC004.md."""

import argparse
import json
import statistics

from .analyze import load, n_correct, n_false
from .analyze_order import contrast, process

N_WORLDS = 10
ARMS = ("full_keep", "full_control", "full_remove")
HISTORY_KEYS = ("full_cost", "started_cost", "max_size", "budget_stop", "seen", "visited", "library",
                "evals", "allocs", "fails", "bank", "probes", "observations", "established",
                "newly_established")


def eligible(d):
    return set(d["evaluator"]["intervention"]["eligible"])


def correct(d):
    return set(d["evaluator"]["score"]["correct_final"])


def n_eligible_correct(d):
    return len(eligible(d) & correct(d))


def n_eligible_deep_correct(d):
    depth = {w["pid"]: w["depth"] for w in d["evaluator"]["world"]}
    return sum(1 for p in eligible(d) & correct(d) if depth[p] >= 2)


def n_other_correct(d):
    return len(correct(d) - eligible(d))


def final_trees(d):
    trees = {}
    for ev in d["core"]["events"]:
        if ev["type"] == "establish":
            trees[ev["pid"]] = ev["tree"]
        elif ev["type"] == "retract":
            trees.pop(ev["pid"], None)
    return trees


def leaves(t):
    if isinstance(t, list):
        return [a for x in t for a in leaves(x)]
    return [t]


def correct_using(d, pids, atoms):
    trees = final_trees(d)
    return sum(1 for p in set(pids) & correct(d) if set(leaves(trees[p])) & atoms)


def eligible_correct_using(d, atoms):
    return correct_using(d, eligible(d), atoms)


def descendants(d, roots):
    """Acquired atoms outside `roots` whose first construction depended, through any chain of
    first-construction parents, on an atom in `roots`."""
    atoms = d["core"]["atoms"]
    memo = {}

    def hit(a):
        if a not in memo:
            memo[a] = False
            memo[a] = any(b in roots or hit(b) for b in atoms[str(a)].get("first_parents", []))
        return memo[a]

    return {int(a) for a, m in atoms.items() if m["source"] == "explanation" and int(a) not in roots and hit(int(a))}


def history_identical(docs, s, arms=ARMS):
    """Every arm shares the first arm's record up to the fork: the same per-period logs (CPU
    excluded), the same events and the same intervention selection."""
    k = docs[(s, arms[0])]["evaluator"]["intervention"]["fork_period"]

    def view(d):
        return (d["evaluator"]["intervention"],
                [{x: lg[x] for x in HISTORY_KEYS} for lg in d["core"]["period_logs"][:k]],
                [ev for ev in d["core"]["events"] if ev["period"] <= k])

    ref = view(docs[(s, arms[0])])
    return all(view(docs[(s, a)]) == ref for a in arms[1:])


def at_floor(sum_keep, n_worlds):
    return sum_keep < n_worlds


def at_ceiling(sum_keep, sum_control, sum_eligible):
    return 10 * sum_keep >= 9 * sum_eligible and 10 * sum_control >= 9 * sum_eligible


def per_lifetime(d):
    atoms = d["core"]["atoms"]
    parent = set(d["evaluator"]["intervention"]["parent_atoms"])
    controls = {int(a) for a, m in atoms.items() if m["source"] == "control_matched_size"}
    withdrawn = {int(a) for a, m in atoms.items() if "withdrawn_period" in m}
    k = d["evaluator"]["intervention"]["fork_period"]
    logs = d["core"]["period_logs"]
    wd = [ev for ev in d["core"]["events"] if ev["type"] == "withdraw"]
    return {"eligible": len(eligible(d)), "eligible_correct": n_eligible_correct(d),
            "purged_candidates": wd[0]["purged_candidates"] if wd else 0,
            "eligible_correct_using_descendant": eligible_correct_using(d, descendants(d, parent)),
            "eligible_deep_correct": n_eligible_deep_correct(d), "other_correct": n_other_correct(d),
            "correct": n_correct(d), "parent_atoms": len(parent), "withdrawn": len(withdrawn),
            "controls": len(controls),
            "eligible_correct_using_parent_atom": eligible_correct_using(d, parent - withdrawn),
            "eligible_correct_using_control": eligible_correct_using(d, controls),
            "visited_after_fork": logs[-1]["visited"] - logs[k - 1]["visited"],
            "max_size_after_fork": [lg["max_size"] for lg in logs[k:]],
            "full_cost_after_fork": [lg["full_cost"] for lg in logs[k:]],
            "false_establish": n_false(d), **process(d)}


def registered_reading(floor, ceiling, primary):
    if floor:
        return "inconclusive at floor: the keep arm identified almost no eligible phenomenon"
    if ceiling:
        return "inconclusive at ceiling: keep and control arms both identified almost every eligible phenomenon"
    if primary:
        return ("parent knowledge needed as a building block: withdrawing the parent atoms at matched "
                "library size cost discoveries of their open children")
    return "not shown that the parent atoms were needed beyond matched controls"


def analyze(out_dir):
    docs = load(out_dir)
    seeds = sorted({s for s, _ in docs})
    complete = [s for s in seeds if all((s, a) in docs for a in ARMS)]
    out = {"seeds": seeds, "complete_seeds": complete, "complete_ok": len(complete) == N_WORLDS}
    out["incomplete_seeds"] = [s for s in seeds if s not in complete]
    out["history_not_identical"] = [s for s in complete if not history_identical(docs, s)]
    out["per_world"] = {s: {a: per_lifetime(docs[(s, a)]) for a in ARMS} for s in complete}
    if not complete or out["incomplete_seeds"] or out["history_not_identical"]:
        return out
    per = out["per_world"]
    sums = {a: sum(per[s][a]["eligible_correct"] for s in complete) for a in ARMS}
    sum_elig = sum(per[s][ARMS[0]]["eligible"] for s in complete)
    out["mean_eligible"] = sum_elig / len(complete)
    out["mean_eligible_correct"] = {a: sums[a] / len(complete) for a in ARMS}
    floor = at_floor(sums["full_keep"], len(complete))
    ceiling = at_ceiling(sums["full_keep"], sums["full_control"], sum_elig)
    out["floor"], out["ceiling"] = floor, ceiling
    out["H_keep_vs_control"] = contrast(docs, complete, [("full_keep", 1), ("full_control", -1)], n_eligible_correct)
    out["secondary"] = {
        "keep_vs_remove": contrast(docs, complete, [("full_keep", 1), ("full_remove", -1)], n_eligible_correct),
        "remove_vs_control": contrast(docs, complete, [("full_remove", 1), ("full_control", -1)], n_eligible_correct),
        "keep_vs_control_deep": contrast(docs, complete, [("full_keep", 1), ("full_control", -1)], n_eligible_deep_correct),
        "keep_vs_control_other": contrast(docs, complete, [("full_keep", 1), ("full_control", -1)], n_other_correct),
        "keep_eligible_correct_using_parent_atom": sum(per[s]["full_keep"]["eligible_correct_using_parent_atom"] for s in complete),
        "control_eligible_correct_using_control": sum(per[s]["full_control"]["eligible_correct_using_control"] for s in complete),
        "eligible_correct_using_descendant": {a: sum(per[s][a]["eligible_correct_using_descendant"] for s in complete) for a in ARMS},
        "visited_after_fork": {a: statistics.mean(per[s][a]["visited_after_fork"] for s in complete) for a in ARMS},
        "core_cpu_sec": {a: statistics.mean(per[s][a]["core_cpu_sec"] for s in complete) for a in ARMS},
        "observations": {a: [per[s][a]["observations"] for s in complete] for a in ARMS},
    }
    out["registered_reading"] = registered_reading(floor, ceiling, out["H_keep_vs_control"]["supported"])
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
