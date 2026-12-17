"""Pre-registered PGC-005 analysis: after a shared history the acquired parent atoms are split
into two matched halves A and B; each arm withdraws one half, with size-matched controls or
without. Decision rules are fixed in pgc/registry/PREREGISTRATION_PGC005.md."""

import argparse
import json
import statistics

from .analyze import load, n_correct, n_false
from .analyze_order import contrast, process
from .analyze_withdraw import correct, correct_using, descendants, history_identical

N_WORLDS = 10
CONTROL = ("split_a_control", "split_b_control")
REMOVE = ("split_a_remove", "split_b_remove")
ARMS = CONTROL + REMOVE
HALF = {"split_a_control": "A", "split_b_control": "B", "split_a_remove": "A", "split_b_remove": "B"}


def split(d):
    return d["evaluator"]["intervention"]


def group(d, g):
    return set(split(d)["targets_" + g])


def n_group(d, g):
    return len(group(d, g) & correct(d))


def target_difference(d):
    """targets_A identified minus targets_B identified; the primary contrast is its B-arm minus
    A-arm difference, i.e. (B(T_A) - A(T_A)) - (B(T_B) - A(T_B))."""
    return n_group(d, "A") - n_group(d, "B")


def n_unscored_children(d):
    """Children whose parent links span both halves or touch a kept parent atom."""
    return len(set(split(d)["unscored"]) & correct(d))


def n_other(d):
    """Phenomena that are not children at the fork (roots, established ones, derived ones
    without an established parent atom)."""
    children = {int(p) for p in split(d)["parent_links"]}
    return len(correct(d) - children)


def per_lifetime(d, arm):
    iv = split(d)
    own, other = HALF[arm], "B" if HALF[arm] == "A" else "A"
    gone = set(iv[own])
    kept_parents = set(iv[other]) | set(iv["kept"])
    atoms = d["core"]["atoms"]
    controls = {int(a) for a, m in atoms.items() if m["source"] == "control_matched_size"}
    retained = descendants(d, set(iv["parent_atoms"])) - gone
    own_desc = descendants(d, gone)
    k = iv["fork_period"]
    logs = d["core"]["period_logs"]
    wd = [ev for ev in d["core"]["events"] if ev["type"] == "withdraw"]
    return {"own_targets": len(group(d, own)), "own_targets_correct": n_group(d, own),
            "other_targets": len(group(d, other)), "other_targets_correct": n_group(d, other),
            "unscored_children_correct": n_unscored_children(d), "other_correct": n_other(d),
            "correct": n_correct(d),
            "withdrawn": wd[0]["atoms"] if wd else [], "controls": len(controls),
            "dropped_candidates": wd[0]["purged_candidates"] if wd else 0,
            "own_descendants_retained": len(own_desc),
            "own_targets_correct_using_own_descendant": correct_using(d, group(d, own), own_desc),
            "own_targets_correct_using_other_parent_atoms": correct_using(d, group(d, own), kept_parents),
            "other_targets_correct_using_their_parent_atoms": correct_using(d, group(d, other), set(iv[other])),
            "targets_correct_using_control": correct_using(d, group(d, "A") | group(d, "B"), controls),
            "parent_descendants_retained": len(retained),
            "visited_after_fork": logs[-1]["visited"] - logs[k - 1]["visited"],
            "max_size_after_fork": [lg["max_size"] for lg in logs[k:]],
            "false_establish": n_false(d), **process(d)}


def at_floor(sum_own_kept, n_worlds):
    return sum_own_kept < n_worlds


def at_ceiling(sum_own_kept, sum_own_withdrawn, sum_targets):
    return 10 * sum_own_kept >= 9 * sum_targets and 10 * sum_own_withdrawn >= 9 * sum_targets


def registered_reading(floor, ceiling, primary):
    if floor:
        return "inconclusive at floor: targets were almost never identified even with their own parent atoms kept"
    if ceiling:
        return "inconclusive at ceiling: targets were almost all identified whichever half was withdrawn"
    if primary:
        return ("specific: withdrawing a phenomenon's own parent atoms, with the hypotheses built on them, "
                "cost its identification more than withdrawing a matched set of other parent atoms")
    return "specificity not shown: the loss from withdrawal is not shown to fall more on the children of the withdrawn atoms"


def analyze(out_dir):
    docs = load(out_dir)
    seeds = sorted({s for s, _ in docs})
    complete = [s for s in seeds if all((s, a) in docs for a in ARMS)]
    out = {"seeds": seeds, "complete_seeds": complete, "complete_ok": len(complete) == N_WORLDS,
           "incomplete_seeds": [s for s in seeds if s not in complete]}
    out["history_not_identical"] = [s for s in complete if not history_identical(docs, s, ARMS)]
    out["per_world"] = {s: {"split": {k: split(docs[(s, ARMS[0])])[k] for k in
                                      ("A", "B", "kept", "targets_A", "targets_B", "unscored", "hypotheses_A",
                                       "hypotheses_B", "imbalance", "fallback", "no_split")},
                            **{a: per_lifetime(docs[(s, a)], a) for a in ARMS}} for s in complete}
    if not complete or out["incomplete_seeds"] or out["history_not_identical"]:
        return out
    per = out["per_world"]
    own_kept = sum(n_group(docs[(s, "split_b_control")], "A") + n_group(docs[(s, "split_a_control")], "B") for s in complete)
    own_gone = sum(n_group(docs[(s, "split_a_control")], "A") + n_group(docs[(s, "split_b_control")], "B") for s in complete)
    n_targets = sum(len(per[s]["split"]["targets_A"]) + len(per[s]["split"]["targets_B"]) for s in complete)
    floor, ceiling = at_floor(own_kept, len(complete)), at_ceiling(own_kept, own_gone, n_targets)
    out.update({"targets": n_targets, "targets_identified_own_parents_kept": own_kept,
                "targets_identified_own_parents_withdrawn": own_gone, "floor": floor, "ceiling": ceiling,
                "fallback_worlds": [s for s in complete if per[s]["split"]["fallback"]],
                "no_split_worlds": [s for s in complete if per[s]["split"]["no_split"]]})
    out["H_specificity"] = contrast(docs, complete, [("split_b_control", 1), ("split_a_control", -1)], target_difference)
    out["secondary"] = {
        "specificity_without_controls": contrast(docs, complete, [("split_b_remove", 1), ("split_a_remove", -1)],
                                                 target_difference),
        "targets_A_B_minus_A_control": contrast(docs, complete, [("split_b_control", 1), ("split_a_control", -1)],
                                                lambda d: n_group(d, "A")),
        "targets_B_A_minus_B_control": contrast(docs, complete, [("split_a_control", 1), ("split_b_control", -1)],
                                                lambda d: n_group(d, "B")),
        "unscored_children_B_minus_A_control": contrast(docs, complete, [("split_b_control", 1), ("split_a_control", -1)],
                                                        n_unscored_children),
        "other_B_minus_A_control": contrast(docs, complete, [("split_b_control", 1), ("split_a_control", -1)], n_other),
        "control_tokens_A_remove_minus_control": contrast(docs, complete, [("split_a_remove", 1), ("split_a_control", -1)], n_correct),
        "control_tokens_B_remove_minus_control": contrast(docs, complete, [("split_b_remove", 1), ("split_b_control", -1)], n_correct),
        "totals": {a: {k: sum(per[s][a][k] for s in complete) for k in
                       ("own_targets_correct", "other_targets_correct", "unscored_children_correct", "other_correct",
                        "dropped_candidates",
                        "own_descendants_retained", "own_targets_correct_using_own_descendant",
                        "own_targets_correct_using_other_parent_atoms", "other_targets_correct_using_their_parent_atoms",
                        "targets_correct_using_control")} for a in ARMS},
        "visited_after_fork": {a: statistics.mean(per[s][a]["visited_after_fork"] for s in complete) for a in ARMS},
        "core_cpu_sec": {a: statistics.mean(per[s][a]["core_cpu_sec"] for s in complete) for a in ARMS},
        "observations": {a: [per[s][a]["observations"] for s in complete] for a in ARMS},
        "library": {a: [per[s][a]["library"] for s in complete] for a in ARMS},
    }
    out["registered_reading"] = registered_reading(floor, ceiling, out["H_specificity"]["supported"])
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
