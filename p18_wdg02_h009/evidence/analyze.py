"""Analyze the H009 development panel using world roots as paired units."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def analyze(roots, comparisons, rng, bootstrap, alpha, margin):
    results = []
    for hypothesis, family, left, right, metric, subset in comparisons:
        lv, rv, seeds = [], [], []
        for world in roots.get(family, []):
            if "cells" in world:
                k, budgets = subset
                a = [x[metric] for x in world["cells"] if x["K"] == k
                     and x["n_post_steps"] in budgets and x["arm"] == left]
                b = [x[metric] for x in world["cells"] if x["K"] == k
                     and x["n_post_steps"] in budgets and x["arm"] == right]
                if len(a) != len(budgets) or len(b) != len(budgets):
                    raise ValueError("Incomplete budget set")
                lval, rval = np.mean(a), np.mean(b)
            else:
                views = world["arms"] | world.get("post_discovery_interventions", {})
                lval, rval = views[left][metric], views[right][metric]
            lv.append(lval)
            rv.append(rval)
            seeds.append(world["seed"])
        if not seeds:
            continue
        d = np.array(lv) - np.array(rv)
        sd = d.std(ddof=1) if len(d) > 1 else 0.0
        ci = np.quantile(rng.choice(d, (bootstrap, len(d)), replace=True).mean(axis=1),
                         [alpha / 2, 1 - alpha / 2]).tolist()
        p = float(wilcoxon(d, alternative="two-sided").pvalue) if np.any(d != 0) else 1.0
        results.append(dict(hypothesis=hypothesis, family=family, left=left, right=right,
                            metric=metric, subset=subset, n_worlds=len(d), seeds=seeds,
                            left_mean=float(np.mean(lv)), right_mean=float(np.mean(rv)),
                            mean_difference=float(d.mean()), bootstrap_ci95=ci,
                            dz=float(d.mean() / sd) if sd else None,
                            left_smaller=int(np.sum(d < 0)), ties=int(np.sum(d == 0)),
                            wilcoxon_p=p, ci_inside_mse_margin=(
                                bool(ci[0] > -margin and ci[1] < margin)
                                if metric.endswith("mse") else None)))
    for hypothesis in {r["hypothesis"] for r in results}:
        group = sorted((r for r in results if r["hypothesis"] == hypothesis),
                       key=lambda r: r["wilcoxon_p"])
        running_max = 0.0
        for i, result in enumerate(group):
            running_max = max(running_max, min(1.0, (len(group) - i) * result["wilcoxon_p"]))
            result["holm_p_within_hypothesis"] = running_max
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.out / "H009_PROTOCOL.json").read_text(encoding="utf-8"))
    roots = {}
    flat = []
    counts = {}
    for phase in protocol["phases"]:
        folder = args.raw / f"{phase}_v1"
        for path in sorted(folder.glob("H9*.json")):
            r = json.loads(path.read_text(encoding="utf-8"))["result"]
            roots.setdefault(r["family"], []).append(r)
            counts[phase] = counts.get(phase, 0) + 1
            common = dict(phase=phase, family=r["family"], seed=r["seed"])
            if "cells" in r:
                flat.extend(common | x for x in r["cells"])
            else:
                for arm, x in r["arms"].items():
                    flat.append(common | dict(arm=arm) | x)
                for arm, x in r.get("post_discovery_interventions", {}).items():
                    flat.append(common | dict(arm=arm) | x)
    fields = list(dict.fromkeys(key for row in flat for key in row))
    with (args.out / "WORLD_METRICS.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in flat:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list))
                             else v for k, v in row.items()})
    comparisons = []
    a = "CORE_SHARED_REVISION"
    b = "COMPOSITION_FULL"
    c = "FAILURE_CONTENT_FULL"
    d = "CUMULATIVE_FULL"
    for rival in ("INDEP_RIDGE_REV", "HIERARCHICAL_SHRINKAGE", "MULTITASK_NEURAL_REV",
                  "FIXED_LOWRANK_REV", "MULTI_OUTPUT_RIDGE"):
        comparisons.append(("H9-A", "H9A_SHARED_CLEAN", a, rival, "mse", (24, [1, 3, 6])))
    for family in ("H9A_SHARED_CORR_NOISE", "H9A_PRIVATE_SHIFT_ONLY", "H9A_MISSPECIFIED_SHARING"):
        comparisons.append(("H9-A", family, a, "INDEP_RIDGE_REV", "mse", (24, [1, 3, 6])))
    for rival in protocol["phases"]["phase1"]["arms"][1:-1]:
        for metric in ("mse", "goal_mean_regret"):
            comparisons.append(("H9-B", "H9_COMP_ABC", b, rival, metric, None))
    for family in ("H9C_FM_MULTI_DIR", "H9C_FM_REVALID", "H9C_FM_MISAPPLIED_TRAP"):
        for rival in protocol["phases"]["phase3"]["arms"][1:]:
            comparisons.append(("H9-C", family, c, rival, "mse", None))
            if rival in {"FAILURE_CONTENT_SHUFFLED", "FAILURE_EXISTS_ONLY", "GLOBAL_LEVERAGE"}:
                comparisons.append(("H9-C", family, c, rival, "ref_dir_query_rate", None))
    for rival in ("REPLAY_NEURAL_WITH_REVISION", "MODULAR_NEURAL"):
        comparisons.append(("H9-D", "H9_COMP_ABC", rival, b, "mse", None))
        for metric in ("stage_d_mse", "stage_d_goal_regret", "stage_d_zeroshot_mse"):
            comparisons.append(("H9-D", "H9D_UNSEEN_COMBO", rival, d, metric, None))
    for left, right in ((b, "STATIC_WITH_REVISION"), ("CONTENT_SWAP", b)):
        comparisons.append(("H9-E", "H9_FALSE_COMP_TRAP", left, right, "mse", None))
    comparisons += [
        ("H9-E", "H9A_MISSPECIFIED_SHARING", a, "INDEP_RIDGE_REV", "mse", (24, [1, 3, 6])),
        ("H9-E", "H9C_FM_MISAPPLIED_TRAP", c, "FAILURE_CONTENT_BLOCK", "mse", None),
    ]
    for rival in ("INF_BLOCK_RELEVANT", "INF_BLOCK_UNRELATED", "INF_CONTENT_SWAP",
                  "INF_PERTURB_CONCEPT", "INF_RESTORE_ORIGINAL"):
        comparisons.append(("H9-F", "H9_COMP_ABC", rival, b, "mse", None))
    for family in ("H9D_UPSTREAM_REFUTED", "H9D_UNSEEN_COMBO"):
        for rival in ("PRE_DISCOVERY_BLOCK_C1", "POST_DISCOVERY_BLOCK_C1", "RESTORE_C1_PRE_C"):
            for metric in ("stage_c_mse", "stage_d_mse", "stage_d_goal_regret"):
                comparisons.append(("H9-F", family, d, rival, metric, None))
    effects = analyze(roots, comparisons, np.random.default_rng(14009),
                      protocol["bootstrap_samples"], protocol["alpha"],
                      protocol["equivalence_margin_mse"])
    summaries = {}
    for f, worlds in roots.items():
        summaries[f] = {"n_worlds": len(worlds)}
        if "arms" not in worlds[0]:
            continue
        for arm in worlds[0]["arms"]:
            rows = [w["arms"][arm] for w in worlds]
            report = {}
            for key in ("mse", "stage_c_mse", "stage_d_mse", "stage_d_zeroshot_mse",
                        "stage_d_y2_preserved_mse", "goal_mean_regret", "stage_d_goal_regret",
                        "wall_cpu_s", "param_count", "hold_rate_all", "hold_rate_unident",
                        "hold_rate_ident", "ref_dir_query_rate", "reapproved_in_d",
                        "compositional_approved", "c_comp_approved", "d_shift_detected",
                        "exact_restore_match_d"):
                if key in rows[0]:
                    report[key] = float(np.mean([r[key] for r in rows]))
            parent_key = "used_parent_cids" if "used_parent_cids" in rows[0] else "c_used_parents"
            if parent_key in rows[0]:
                report["distinct_parents_count"] = dict(Counter(len(set(r[parent_key])) for r in rows))
            for key in ("d_preserved_channels", "d_revised_upstream_cid"):
                if key in rows[0]:
                    report[key] = [r[key] for r in rows]
            summaries[f][arm] = report
    bundle = {"world_counts": counts, "row_count": len(flat), "paired_effects": effects,
              "world_family_arm_summary": summaries}
    (args.out / "evidence" / "DEVELOPMENT_ANALYSIS.json").write_text(
        json.dumps(bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(counts, len(flat), len(effects))


if __name__ == "__main__":
    main()
