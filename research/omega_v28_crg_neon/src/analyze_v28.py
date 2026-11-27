"""Root-paired estimates for prospective DEV forks, transitions and costs."""
import itertools
import json
import statistics

import numpy as np

from run_v28 import CONFIG, K1, SWITCH, STUDY, ARMS, CHECKS, WINDOW
from infra_v26 import atomic_write_json

RUN_IDS = ("crgMain001", "crgControls001", "crgRegress001")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(items):
    return statistics.fmean(items)


def paired(values):
    roots = sorted(values)
    if not roots:
        return {"n": 0, "root_values": {}}
    data = np.array([values[r] for r in roots])
    avg = float(data.mean())
    rng = np.random.default_rng(28001)
    draws = rng.choice(data, size=(10000, len(roots)), replace=True).mean(axis=1)
    signs = np.array(list(itertools.product((-1, 1), repeat=len(roots))))
    randomization = (signs @ data) / len(roots)
    return {"n": len(roots), "mean": avg, "wins": int((data > 1e-10).sum()), "ties": int((abs(data) <= 1e-10).sum()),
            "losses": int((data < -1e-10).sum()), "interval_95": np.quantile(draws, (0.025, 0.975)).tolist(),
            "sign_flip_p": float((np.abs(randomization) >= abs(avg) - 1e-12).mean()),
            "root_values": {str(root): float(values[root]) for root in roots}}


def holm(estimates):
    candidates = sorted((e for e in estimates if "sign_flip_p" in e), key=lambda e: e["sign_flip_p"])
    previous = 0.0
    for i, e in enumerate(candidates):
        previous = max(previous, min(1., (len(candidates) - i) * e["sign_flip_p"]))
        e["holm_p"] = previous


def load(name):
    path = STUDY / "runs" / name
    complete = read(path / "completion.json")
    rows = [read(p) for p in sorted(path.glob("*__*.json"))]
    if len(rows) != complete["jobs"] or complete["failed"] or any(row.get("error") for row in rows):
        raise RuntimeError(f"Incomplete or failed run {name}")
    return rows


def target_mean(data, mode, unit):
    return mean(data["curve"][str(i)][mode]["focal"]["fixed_nll"] for i in unit)


def edgestats(rows):
    active = [j for j in rows if j.get("edge_trials")]
    arms = {}
    for arm in ARMS:
        focal_rows = [(j["root"], j["edge_trials"][arm]) for j in active]
        def versus_normal(getter):
            return paired({j["root"]: getter(j["edge_trials"][arm]) - getter(j["edge_trials"]["Normal"]) for j in active})
        arms[arm] = {
            "b0_real_vs_normal": versus_normal(lambda d: target_mean(d, "real", (0,))),
            "common_real_fixed_nll_vs_normal": versus_normal(lambda d: target_mean(d, "real", range(1, 9))),
            "common_blocked_fixed_nll_vs_normal": versus_normal(lambda d: target_mean(d, "blocked", range(1, 9))),
            "focal_only_real_gain": paired({
                root: mean(d["curve"][str(b)]["real"]["background"]["fixed_nll"]
                           - d["curve"][str(b)]["real"]["focal"]["fixed_nll"] for b in range(1, 9))
                for root, d in focal_rows
            }),
            "certified_restricted": sum(d["outcome"]["certified_32"] for _, d in focal_rows),
            "certified_lifetime": sum(d["outcome"]["certified_full"] for _, d in focal_rows),
            "cost_to_certification": {str(root): [d["outcome"]["cert_time_32"], d["outcome"]["cert_censored_32"]]
                                      for root, d in focal_rows},
            "policy_certification_effect_vs_normal": paired({
                j["root"]: int(j["edge_trials"][arm]["outcome"]["certified_32"])
                - int(j["edge_trials"]["Normal"]["outcome"]["certified_32"]) if j.get("edge_trials") else 0 for j in rows
            }),
            "policy_ood_nll_vs_normal": paired({j["root"]: j["edge_trials"][arm]["novel"]["fixed_nll"]
                                               - j["native_lifetime"]["novel"]["fixed_nll"]
                                               if j.get("edge_trials") and arm != "Normal" else 0 for j in rows}),
            "policy_ood_interventional_mse_vs_normal": paired({j["root"]: j["edge_trials"][arm]["intervention_mse"]
                                                              - j["native_lifetime"]["intervention_mse"]
                                                              if j.get("edge_trials") and arm != "Normal" else 0 for j in rows}),
            "reuse_proposals": sum(len(d["outcome"]["future_proposals_using_focal"]) for _, d in focal_rows),
            "reuse_certified": sum(len(d["outcome"]["future_certified_using_focal"]) for _, d in focal_rows),
        }
    restore = paired({j["root"]: target_mean(j["edge_trials"]["EdgeBlocked"], "real", range(5, 9))
                      - target_mean(j["edge_trials"]["EdgeRestored"], "real", range(5, 9)) for j in active})
    return {"n": len(rows), "eligible": len(active), "by_arm": arms, "restored_vs_blocked": restore,
            "restoration_survival": [j["root"] for j in active if j["edge_trials"]["EdgeRestored"]["restoration"]["survived"]],
            "active_early_evaluated": [j["root"] for j in active], "trigger_blocks": {
                str(j["root"]): [j["candidate"]["block"], j["candidate"]["key"], j["candidate"]["parent"]]
                for j in active},
            "first_selected_parent_among_depth1": {str(j["root"]): j["candidate"]["parent"] for j in active}}


def births(rows):
    active = [j for j in rows if j.get("parent_trials")]
    label = ("KeepEligible", "HideParentFromSelection")
    result = {"n": len(rows), "eligible": len(active)}
    for horizon in ("restricted", "full"):
        comparisons = {}
        for event in ("birth", "certification"):
            def scored(j, arm, field):
                if j.get("parent_trials"):
                    return j["parent_trials"][arm][horizon][event][field]
                return WINDOW if field == "time" else False
            def values(group):
                return {j["root"]: int(scored(j, label[0], "event")) - int(scored(j, label[1], "event")) for j in group}
            comparisons[event] = {
                "itt": paired(values(rows)), "conditional": paired(values(active)),
                "observed_by_arm": {a: sum(scored(j, a, "event") for j in active) for a in label},
                "time_saved_conditional": paired({j["root"]: scored(j, label[1], "time") -
                                                  scored(j, label[0], "time") for j in active}),
                "paired_observations": {str(j["root"]): {
                    a: j["parent_trials"][a][horizon][event] for a in label
                } for j in active},
            }
        result[horizon] = comparisons
    return result


def probe_summary(trials):
    return {
        "experience": mean(t["experience_cost"] for t in trials),
        "cpu_seconds": mean(t["cpu_time_cost"] for t in trials),
        "compute_proxy": mean(t["compute_cost_proxy"] for t in trials),
        "not_reached": mean(t["censored"] for t in trials),
        "test_b0": mean(t["curve"][0]["test"]["fixed_nll"] for t in trials),
        "test_final": mean(t["curve"][-1]["test"]["fixed_nll"] for t in trials),
        "test_final_nll": mean(t["curve"][-1]["test"]["nll"] for t in trials),
        "test_final_nmse": mean(t["curve"][-1]["test"]["nmse"] for t in trials),
        "test_final_coverage": mean(t["curve"][-1]["test"]["coverage90"] for t in trials),
        "b0_adjusted_progress": mean(t["curve"][0]["test"]["fixed_nll"]
                                    - mean(row["test"]["fixed_nll"] for row in t["curve"][1:]) for t in trials),
        "test_auc": mean(mean(row["test"]["fixed_nll"] for row in t["curve"][1:]) for t in trials),
        "intervention_mse": mean(t["intervention_mse"] for t in trials),
    }


def efficiency(rows):
    detail = {}
    common = {}
    for row in rows:
        for block, arms in row.get("probes", {}).items():
            for name, tests in arms.items():
                detail.setdefault(name, {}).setdefault(row["root"], {})[block] = probe_summary(tests)
                common.setdefault((row["root"], block), {})[name] = tests
    if not detail:
        return {}
    comparators = sorted(set(detail) - {"CRG"})
    print_table = {}
    for arm, records in detail.items():
        print_table[arm] = {
            str(stage): {metric: mean(data[str(stage)][metric] for data in records.values())
                         for metric in next(iter(records.values()))[str(stage)]}
            for stage in CHECKS
        }
    matches = True
    matched_cost = {}
    for (root, step), tables in common.items():
        groups = list(tables.values())
        matches = matches and all([t["data_sha256"] for t in group] ==
                                  [t["data_sha256"] for t in groups[0]] for group in groups)
        for quantity in ("compute_proxy", "training_cpu"):
            for prob in range(len(groups[0])):
                budget = min(vals[prob]["curve"][-1][quantity] for vals in groups)
                mse_by_arm = {}
                for name, values in tables.items():
                    last = [t for t in values[prob]["curve"] if t[quantity] <= budget + 1e-9][-1]
                    mse_by_arm[name] = {"step": last["block"], "fixed_nll": last["test"]["fixed_nll"]}
                matched_cost[f"{root}/{step}/{quantity}/{prob}"] = {"budget": budget, "arms": mse_by_arm}
    comparisons = {}
    for candidate in comparators:
        joined = set(detail["CRG"]).intersection(detail[candidate])
        first, other = detail["CRG"], detail[candidate]

        def difference(field, start, end):
            return paired({r: first[r][str(start)][field] - first[r][str(end)][field]
                           - (other[r][str(start)][field] - other[r][str(end)][field]) for r in joined})

        comparisons[candidate] = {
            "restricted_experience_growth": difference("experience", 36, 120),
            "restricted_experience_growth_36_72": difference("experience", 36, 72),
            "restricted_experience_growth_72_120": difference("experience", 72, 120),
            "fixed_nll_growth": difference("test_final", 36, 120),
            "fixed_nll_final": paired({r: other[r]["120"]["test_final"] - first[r]["120"]["test_final"] for r in joined}),
            "process_cpu_cost_growth": difference("cpu_seconds", 36, 120),
        }
    return {"means": print_table, "root_level": detail, "same_probe_hashes": matches, "same_budget": matched_cost,
            "contrasts": comparisons}


def lifetimes(rows):
    result = {}
    for arm in sorted({j["arm"] for j in rows}):
        all_runs = [j["native_lifetime"] for j in rows if j["arm"] == arm]
        depths = [{(e["cid"],e["rev"]): e["depth"] for e in j["events"]
                   if e["action"] == "SPAWN_REVISION"} for j in all_runs]
        counts = {}
        for action in ("SPAWN_REVISION", "PROMOTE_PROVISIONAL", "PROMOTE_CERTIFIED_IMMUTABLE",
                       "RETIRE_SHADOW_HOLD", "DEMOTE_SUPERSEDED", "REACTIVATE_REVISION"):
            counts[action] = [sum(e["action"] == action and
                                  lookup.get((e.get("cid"),e.get("rev"))) == d
                                  for j, lookup in zip(all_runs, depths) for e in j["events"]) for d in range(4)]
        result[arm] = {"n": len(all_runs), "depth_events": counts, "counts": {
            "root_depth1": sum(any(r["depth"] == 1 for r in j["archive"]) for j in all_runs),
            "root_depth2": sum(any(r["depth"] == 2 for r in j["archive"]) for j in all_runs),
            "root_depth3": sum(any(r["depth"] == 3 for r in j["archive"]) for j in all_runs),
            "post_change_e3_branches": sum(any(e.get("reason") == "COUNTEREXAMPLE_REVISION"
                and e["action"] == "SPAWN_REVISION" and e["block"] >= 19 for e in j["events"]) for j in all_runs),
        }, "native": {metric: mean(j["end"][metric] for j in all_runs) for metric in all_runs[0]["end"]},
            "novel": {metric: mean(j["novel"][metric] for j in all_runs) for metric in all_runs[0]["novel"]},
            "mean_intervention_mse": mean(j["intervention_mse"] for j in all_runs),
            "training_cpu_seconds": mean(j["training_cpu_seconds"] for j in all_runs),
            "resources": {axis: mean(j["resources"][axis] for j in all_runs)
                          for axis in ("active_params","max_params","memory_bytes_est","train_flops_est",
                                       "parent_call_flops_est","env_steps_train")},
            "max_archived_witness_drift": max(j["resources"]["max_certified_witness_drift"] for j in all_runs)}
    return result


def integration(rows):
    left = {j["root"]: j for j in rows if j["arm"] == "CRG"}
    right = {j["root"]: j for j in rows if j["arm"] == "Orthogonal"}
    roots = sorted(set(left).intersection(right))
    return {"fixed_nll": paired({r: left[r]["native_lifetime"]["end"]["fixed_nll"] -
                                 right[r]["native_lifetime"]["end"]["fixed_nll"] for r in roots}),
            "nll": paired({r: left[r]["native_lifetime"]["end"]["nll"] -
                           right[r]["native_lifetime"]["end"]["nll"] for r in roots}),
            "matched_lifetime_data": all(left[r]["data_sha256"] == right[r]["data_sha256"] for r in roots)}


def bottlenecks(rows):
    findings = {}
    acquisition = {}
    later = {}
    for row in rows:
        root = str(row["root"])
        ready = row.get("ready")
        events = row["native_lifetime"]["events"]
        if ready is not None:
            lower = ready["block"]
            upper = lower + WINDOW
            normal = [e for e in events if lower < e["block"] <= upper and e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE"]
            hidden = [e for e in row["parent_trials"]["HideParentFromSelection"]["lifetime"]["events"]
                      if lower < e["block"] <= upper and e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE"]
            acquisition[root] = len(normal) - len(hidden)
        else:
            acquisition[root] = 0
        if row.get("candidate"):
            state = "born_and_certified" if row["edge_trials"]["Normal"]["outcome"]["certified_full"] else "born_without_certificate"
        elif ready is None:
            state = "no_depth1_certificate_by_cutoff"
        else:
            selections = [e for e in row["native_lifetime"]["selection_log"] if ready["block"] < e["block"] <= 88]
            if not selections:
                state = "no_parent_selection_after_readiness"
            elif not any(s >= 0.025 and depth == 1 for e in selections for s, _, depth in e["scores"]):
                state = "no_depth1_parent_above_relevance_cutoff"
            else:
                state = "depth1_cleared_relevance_but_lost_selection"
        findings[root] = state
        depth2 = next((e for e in events if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE" and e["depth"] == 2), None)
        if depth2 is not None:
            selections = [e for e in row["native_lifetime"]["selection_log"] if e["block"] > depth2["block"]]
            later[root] = {
                "first_depth2": depth2["block"],
                "parent_selections_after_depth2": len(selections),
                "depth2_scores_above_threshold": sum(s >= 0.025 and depth == 2
                                                     for e in selections for s, _, depth in e["scores"]),
            }
    return {"stage_by_root": findings, "all_depth_certification_count_itt_keep_minus_hide": paired(acquisition),
            "opportunities_after_first_depth2": later}


def harder_cost(rows):
    by_arm = {}
    for row in rows:
        for block, arms in row["probes"].items():
            for arm, tests in arms.items():
                times, failures = [], []
                for item in tests:
                    mses = [r["validation"]["mse"] for r in item["curve"]]
                    reached = next((i for i in range(1, len(mses))
                                    if mses[i - 1] <= 0.04 and mses[i] <= 0.04), None)
                    times.append(128 * (len(mses) - 1 if reached is None else reached))
                    failures.append(reached is None)
                by_arm.setdefault(arm, {}).setdefault(row["root"], {})[block] = [mean(times), mean(failures)]
    means = {arm: {str(b): [mean(root[str(b)][m] for root in values.values()) for m in range(2)] for b in CHECKS}
             for arm, values in by_arm.items()}
    contrasts = {}
    normal = by_arm["CRG"]
    for arm in ("MonoActive", "FlatBank"):
        if arm not in by_arm:
            continue
        group = by_arm[arm]
        contrasts[arm] = paired({root: (normal[root]["36"][0] - normal[root]["120"][0]) -
                                  (group[root]["36"][0] - group[root]["120"][0]) for root in set(normal).intersection(group)})
    return {"means": means, "contrasts": contrasts, "rmse_threshold": 0.20}


def inference(rows):
    eligible = [row for row in rows if row.get("edge_trials")]
    return {
        "early_focal_reuse": paired({row["root"]: target_mean(row["edge_trials"]["Normal"], "blocked", range(1, 9))
                                     - target_mean(row["edge_trials"]["Normal"], "real", range(1, 9)) for row in eligible}),
        "final_ood_focal_reuse": paired({row["root"]: row["edge_trials"]["Normal"]["outcome"]["novel_common_eval"]["blocked"]["focal"]["fixed_nll"]
                                    - row["edge_trials"]["Normal"]["outcome"]["novel_common_eval"]["real"]["focal"]["fixed_nll"]
                                    for row in eligible}),
    }


def whole_bus(rows):
    return paired({r["root"]: target_mean(r["curves"]["AllParentInputsBlockedTraining"], "real", range(1, 9))
                   - target_mean(r["curves"]["Normal"], "real", range(1, 9)) for r in rows if r["eligible"]})


def study(main, controls, regress):
    new = set(CONFIG["new_dev"])
    result = {}
    primary = []
    for key, family, use_new in (("K1_new", K1, True), ("K1_legacy", K1, False), ("external", SWITCH, True)):
        target = [j for j in main if j["family"] == family and (j["root"] in new) == use_new]
        control = [j for j in controls if j["family"] == family and (j["root"] in new) == use_new]
        edge, birth = edgestats(target), births(target)
        ef, integ = efficiency(target + control), integration(target + control)
        result[key] = {"edge": edge, "birth": birth, "efficiency": ef, "integration": integ,
                       "lifetimes": lifetimes(target + control), "bottlenecks": bottlenecks(target),
                       "inference": inference(target), "harder_cost": harder_cost(target + control)}
        if use_new:
            primary.extend([edge["by_arm"]["EdgeBlocked"]["common_real_fixed_nll_vs_normal"],
                           birth["restricted"]["certification"]["itt"], integ["fixed_nll"]])
            if key == "K1_new":
                primary.extend(ef["contrasts"][arm]["restricted_experience_growth"] for arm in ("MonoActive", "FlatBank"))
    holm(primary)
    result["regressions"] = {family: lifetimes([j for j in regress if j["family"] == family])
                             for family in sorted({j["family"] for j in regress})}
    return result


if __name__ == "__main__":
    result = study(*(load(run_id) for run_id in RUN_IDS))
    followup = load("crgAllBus002")
    result["whole_bus"] = {group: whole_bus([r for r in followup if r["root"] in CONFIG[roots]])
                           for group, roots in (("new", "new_dev"), ("legacy", "legacy_dev"))}
    atomic_write_json(STUDY / "reports" / "summary_v28.json", result)
