"""Pre-registered PGC-003 analysis: library (full, gen1) x stepping stones (hier, hier_ablate).
Decision rules are fixed in pgc/registry/PREREGISTRATION_PGC003.md."""

import argparse
import json
import statistics

from .analyze import ALPHA, load, n_correct, n_false
from .analyze_order import contrast, cpu_matched, process

N_WORLDS = 10
CONDS = ("full", "gen1")
FAMILY_OF = {"hier": "hier", "ablate": "hier_ablate"}
ARMS = tuple(f"{c}@{f}" for f in FAMILY_OF for c in CONDS)


def check_families(raw):
    wrong = sorted((fam, s, c, d["world_family"]) for fam, dd in raw.items()
                   for (s, c), d in dd.items() if d["world_family"] != FAMILY_OF[fam])
    if wrong:
        raise ValueError(f"lifetimes from the wrong world family: {wrong[:5]}")


def at_ceiling(sum_correct, sum_targets):
    """Mean targets correct >= 90 % of the mean target count, in exact integer arithmetic."""
    return 10 * sum_correct >= 9 * sum_targets


def registered_reading(ceiling, h1, h2, h3):
    if ceiling:
        return "inconclusive: a hier arm is at ceiling on the targets"
    if not h3:
        return "stepping stones did not measurably help full; H1 is not read as a stepping-stone effect"
    if h1 and h2:
        return "stepping-stone dependent: the full-library advantage on derived phenomena needs their stepping stones in the world"
    if h2:
        return "full beats gen1 on derived phenomena, but the advantage is not shown to depend on the stepping stones"
    return "no registered pattern; read each hypothesis separately"


def targets(d):
    """Phenomena of derivation depth >= 2 that are not fillers: identical in both families."""
    return {w["pid"] for w in d["evaluator"]["world"] if w["depth"] >= 2 and not w["filler"]}


def correct_in(d, pids):
    return len(pids & set(d["evaluator"]["score"]["correct_final"]))


def n_targets(d):
    return correct_in(d, targets(d))


def n_nontargets(d):
    return n_correct(d) - n_targets(d)


def parent_atom_use(d, pids):
    """(correct phenomena in pids that have a parent in the world, those whose establishment
    tree contains an acquired atom that explains one of those parents)."""
    world = {w["pid"]: w for w in d["evaluator"]["world"]}
    explains = {}
    for a, m in d["core"]["atoms"].items():
        explains[int(a)] = set(m.get("pids", []))
    trees = {}
    for ev in d["core"]["events"]:
        if ev["type"] == "establish":
            trees[ev["pid"]] = ev["tree"]
        elif ev["type"] == "retract":
            trees.pop(ev["pid"], None)
    with_parent = used = 0
    for pid in pids & set(d["evaluator"]["score"]["correct_final"]):
        parents = set(world[pid]["parents"])
        if not parents:
            continue
        with_parent += 1
        stack = [trees[pid]]
        while stack:
            t = stack.pop()
            if isinstance(t, list):
                stack.extend(t)
            elif t is not None and explains.get(t, set()) & parents:
                used += 1
                break
    return with_parent, used


def holm(results, alpha=ALPHA):
    """Holm step-down over the primary family; a hypothesis keeps 'supported' only if its
    p-value also passes its Holm threshold."""
    order = sorted(results, key=lambda k: results[k]["p_one_sided"])
    passing = True
    for i, k in enumerate(order):
        thr = alpha / (len(order) - i)
        passing = passing and results[k]["p_one_sided"] <= thr
        results[k]["holm_threshold"] = thr
        results[k]["supported"] = results[k]["supported"] and passing
    return results


def analyze(hier_dir, ablate_dir):
    raw = {"hier": load(hier_dir), "ablate": load(ablate_dir)}
    check_families(raw)
    docs = {}
    for fam, dd in raw.items():
        for (s, c), d in dd.items():
            docs[(s, f"{c}@{fam}")] = d
    seeds = sorted({s for s, _ in docs})
    complete = [s for s in seeds if all((s, a) in docs for a in ARMS)]
    out = {"seeds": seeds, "complete_seeds": complete, "complete_ok": len(complete) == N_WORLDS}
    mismatch = []
    for s in complete:
        tg = {a: targets(docs[(s, a)]) for a in ARMS}
        exprs = {a: {w["pid"]: w["expr"] for w in docs[(s, a)]["evaluator"]["world"]} for a in ARMS}
        base = ARMS[0]
        for a in ARMS[1:]:
            if tg[a] != tg[base] or any(exprs[a][p] != exprs[base][p] for p in tg[base]):
                mismatch.append((s, a))
    out["target_mismatch"] = mismatch
    per = {}
    for s in complete:
        per[s] = {}
        for a in ARMS:
            d = docs[(s, a)]
            tg = targets(d)
            wp, used = parent_atom_use(d, tg)
            per[s][a] = {"n_targets": len(tg), "targets_correct": n_targets(d),
                         "nontargets_correct": n_nontargets(d), "correct": n_correct(d),
                         "targets_correct_with_parent": wp, "targets_using_parent_atom": used,
                         "false_establish": n_false(d), **process(d)}
    out["per_world"] = per
    if not complete or mismatch:
        return out
    sum_tg = sum(per[s][ARMS[0]]["n_targets"] for s in complete)
    out["mean_targets"] = statistics.mean(per[s][ARMS[0]]["n_targets"] for s in complete)
    out["mean_targets_correct"] = {a: statistics.mean(per[s][a]["targets_correct"] for s in complete) for a in ARMS}
    out["ceiling"] = {a: at_ceiling(sum(per[s][a]["targets_correct"] for s in complete), sum_tg) for a in ARMS}
    primary = {
        "H1_interaction": contrast(docs, complete, [("full@hier", 1), ("gen1@hier", -1),
                                                    ("full@ablate", -1), ("gen1@ablate", 1)], n_targets),
        "H2_full_vs_gen1_targets_hier": contrast(docs, complete, [("full@hier", 1), ("gen1@hier", -1)], n_targets),
    }
    out.update(holm(primary))
    out["H3_stepping_stones_help_full"] = contrast(docs, complete, [("full@hier", 1), ("full@ablate", -1)], n_targets)
    out["secondary"] = {
        "full_vs_gen1_targets_ablate": contrast(docs, complete, [("full@ablate", 1), ("gen1@ablate", -1)], n_targets),
        "full_vs_gen1_nontargets_hier": contrast(docs, complete, [("full@hier", 1), ("gen1@hier", -1)], n_nontargets),
        "full_vs_gen1_all_hier": contrast(docs, complete, [("full@hier", 1), ("gen1@hier", -1)], n_correct),
        "stepping_stones_help_gen1": contrast(docs, complete, [("gen1@hier", 1), ("gen1@ablate", -1)], n_targets),
        "parent_atom_use_hier": {a: {"correct_with_parent": sum(per[s][a]["targets_correct_with_parent"] for s in complete),
                                     "using_parent_atom": sum(per[s][a]["targets_using_parent_atom"] for s in complete)}
                                 for a in ("full@hier", "gen1@hier")},
        "observations": {a: [per[s][a]["observations"] for s in complete] for a in ARMS},
        "core_cpu_sec": {a: [per[s][a]["core_cpu_sec"] for s in complete] for a in ARMS},
        "cpu_matched_all_hier": cpu_matched(docs, complete, "full@hier", "gen1@hier"),
    }
    out["registered_reading"] = registered_reading(
        any(out["ceiling"][a] for a in ("full@hier", "gen1@hier")),
        out["H1_interaction"]["supported"], out["H2_full_vs_gen1_targets_hier"]["supported"],
        out["H3_stepping_stones_help_full"]["supported"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hier_dir")
    ap.add_argument("ablate_dir")
    ap.add_argument("--save")
    args = ap.parse_args()
    text = json.dumps(analyze(args.hier_dir, args.ablate_dir), indent=1, default=str)
    if args.save:
        with open(args.save, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
