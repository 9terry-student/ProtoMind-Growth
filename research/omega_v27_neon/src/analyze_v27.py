"""Summarize root-paired OMEGA v2.7 CPU results without pooling environments."""
import itertools
import json
import statistics
from pathlib import Path

import numpy as np

from run_v27 import CONTRACT_PATH, HERE, INTERLEAVED, K1
from infra_v26 import atomic_write_json

STUDY = HERE.parent
RUNS = STUDY / "runs"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(run_id):
    root = RUNS / run_id
    rows = [read(p) for p in sorted(root.glob("*__*.json"))]
    completion = read(root / "completion.json")
    if len(rows) != completion["jobs"] or completion["failed"] or any("error" in j for j in rows):
        raise RuntimeError(f"Incomplete run {run_id}")
    return rows


def mean(values):
    return statistics.fmean(values)


def paired(values):
    values = dict(values)
    data = np.array(list(values.values()), dtype=np.float64)
    n = len(data)
    if not n:
        return {"n": 0, "root_deltas": {}}
    rng = np.random.default_rng(27025)
    centered = float(data.mean())
    boot = rng.choice(data, size=(10000, n), replace=True).mean(axis=1)
    sign_stats = np.array(list(itertools.product((-1, 1), repeat=n))) @ data / n
    return {"n": n, "mean": centered, "wins": int((data > 1e-10).sum()),
            "bootstrap_95": np.quantile(boot, (0.025, 0.975)).tolist(),
            "root_deltas": {str(k): v for k, v in values.items()},
            "p_sign_flip": float((np.abs(sign_stats) >= abs(centered) - 1e-12).mean())}


def holm(rows):
    eligible = [r for r in rows if "p_sign_flip" in r]
    sorted_rows = sorted(eligible, key=lambda r: r["p_sign_flip"])
    monotone = 0.0
    for index, row in enumerate(sorted_rows):
        monotone = max(monotone, min(1.0, (len(sorted_rows) - index) * row["p_sign_flip"]))
        row["p_holm"] = monotone


def depth_count(row, depth):
    return sum(e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE" and e["depth"] == depth for e in row["event_log"])


def groups(rows, family):
    grouped = {}
    for j in rows:
        if j.get("family") == family:
            grouped.setdefault(j["arm"], {})[j["root"]] = j
    return grouped


def compare(left, right, feature, *, negate=False):
    if set(left) != set(right):
        raise ValueError("Unpaired arm roots")
    return paired((root, float(feature(left[root])) - float(feature(right[root]))) if not negate else
                  (root, float(feature(right[root])) - float(feature(left[root]))) for root in sorted(left))


def resource_mean(rows):
    keys = ("max_params", "active_params", "memory_bytes_est", "train_flops_est", "parent_call_flops_est",
            "eval_flops_est", "cand_eval_flops_est", "env_steps_train")
    return {k: mean(row["resources"][k] for row in rows) for k in keys} | {"wall_seconds": mean(j["wall_seconds"] for j in rows)}


def per_arm(by_arm):
    result = {}
    for arm, items in by_arm.items():
        rows = list(items.values())
        result[arm] = {
            "n": len(rows), "depth_by_root": {str(j["root"]): [depth_count(j, d) for d in range(3)] for j in rows},
            "depth2_roots": sum(not j["depth2_censored"] for j in rows),
            "useful_depth2_by_probe": {
                probe: [str(j["root"]) for j in rows if any(
                    k["depth"] >= 2 and k["child_removed_nats"] >= 0.03 and k["direct_call_blocked_nats"] >= 0.03
                    for k in j["lineage"][probe])]
                for probe in rows[0]["lineage"]
            },
            "time_depth2": {str(j["root"]): [j["time_to_depth2"], j["depth2_censored"]] for j in rows},
            "hold_updates": mean(j["hold_updates"] for j in rows),
            "resources": resource_mean(rows),
            "witness_max_abs_drift": max(j["resources"]["max_certified_witness_drift"] for j in rows),
            "components": {probe: {k: mean(j["components"][probe][k] for j in rows) for k in item}
                           for probe, item in rows[0]["components"].items()},
            "adaptation": {
                b: {mode: {
                    "auc": mean(j["adaptation"][b]["modes"][mode]["AUC_learn"] for j in rows),
                    "b0": mean(j["adaptation"][b]["modes"][mode]["nll_curve_same"][0] for j in rows),
                    "censored": sum(j["adaptation"][b]["modes"][mode]["N_tau_censored"] for j in rows),
                } for mode in checkpoint["modes"]} for b, checkpoint in rows[0]["adaptation"].items()
            },
        }
    return result


def timing(rows):
    result = {}
    for family in (K1, INTERLEAVED):
        arms = groups(rows, family)
        incidence = lambda j: not j["depth2_censored"]
        comparisons = {}
        for control, treatment in (("single36", "single108"), ("single36", "parallel36"),
                                   ("single108", "parallel108"), ("single108", "parallel_budget108")):
            comparisons[f"{treatment}_vs_{control}"] = compare(arms[treatment], arms[control], incidence)
        holm(comparisons.values())
        for control in ("nocomp108", "mono108"):
            for probe in ("matched", "unseen"):
                comparisons[f"single108_vs_{control}_{probe}"] = compare(
                    arms[control], arms["single108"], lambda j: j["components"][probe]["joint"],
                )
        contrasts = {}
        if family == K1:
            for arm in ("single108", "parallel108", "parallel_budget108", "nocomp108", "mono108"):
                def mode(j, block):
                    return j["adaptation"][str(block)]["modes"]["Normal"]
                contrasts[arm] = {
                    "b108_vs_b36_auc": paired((root, mode(j, 36)["AUC_learn"] - mode(j, 108)["AUC_learn"]) for root, j in arms[arm].items()),
                    "b108_vs_b36_b0_centered": paired(
                        (root, (mode(j, 108)["nll_curve_same"][0] - mode(j, 108)["AUC_learn"])
                         - (mode(j, 36)["nll_curve_same"][0] - mode(j, 36)["AUC_learn"])) for root, j in arms[arm].items()
                    ),
                }
        common_prefix = all(
            a["trajectory_per_block"][:36] == arms["single36"][root]["trajectory_per_block"]
            and a["fixed_sha"] == arms["single36"][root]["fixed_sha"]
            for items in arms.values() for root, a in items.items()
        )
        result[family] = {"arms": per_arm(arms), "comparisons": comparisons, "matched_input_hashes": common_prefix,
                          "adaptation_growth": contrasts}
    return result


def crossed_stats(rows, eligible):
    selected = [j for j in rows if j.get(eligible)]
    result = {"eligible": len(selected), "total": len(rows), "by_train_eval": {}}
    modes = sorted({mode for row in selected for mode in row["crossed"]["results"] if mode != "real"})
    for comp in modes:
        for eval_mode in ("real", "blocked", "flat_roots"):
            values = {}
            for j in selected:
                lookup = j["crossed"]["results"]
                if comp not in lookup or eval_mode not in lookup["real"]["curves"]:
                    continue
                control = lookup[comp]["curves"][eval_mode]
                real = lookup["real"]["curves"][eval_mode]
                values[j["root"]] = (mean(control[1:]) - mean(real[1:])) - (control[0] - real[0])
            if values:
                result["by_train_eval"][f"real_vs_{comp}_eval_{eval_mode}"] = paired(values)
    return result


def combine(rows):
    grouped = groups(rows, K1)
    stats = {}
    for arm in ("direct36", "orthogonal36", "convex36", "mono36"):
        stats[arm] = {
            "fixed_matched_nll": compare(grouped["single36"], grouped[arm], lambda j: j["components"]["matched"]["joint"]),
            "adaptation_nll": compare(grouped["single36"], grouped[arm], lambda j: j["adaptation"]["36"]["modes"]["Normal"]["AUC_learn"]),
            "native_backbone_nll": compare(grouped["single36"], grouped[arm], lambda j: j["components"]["native"]["backbone"]),
            "matched_experience": all(j["trajectory_per_block"] == grouped["single36"][r]["trajectory_per_block"]
                                      for r, j in grouped[arm].items()),
        }
    holm([v["fixed_matched_nll"] for v in stats.values()])
    return {"comparisons": stats, "arms": per_arm(grouped)}


def inquiry(rows):
    report = {}
    for family in sorted({j["family"] for j in rows}):
        samples = [j for j in rows if j["family"] == family]
        arms = {}
        pairs = {}
        for arm in samples[0]["policies"]:
            def vals(name):
                return [s["policies"][arm][name] for s in samples]
            records = [j["policies"][arm] for j in samples]
            arms[arm] = {
                "nll": mean(r["metrics"]["eval_nll"] for r in records),
                "nmse": mean(r["metrics"]["eval_nmse"] for r in records),
                "r2": mean(r["metrics"]["eval_r2"] for r in records),
                "coverage_90": mean(r["calibration"]["coverage_90"] for r in records),
                "intervention_mse": mean(vals("intervention_mse")),
                "decoy": mean(vals("decoy")), "probe": mean(vals("probe")),
                "questions": sum(len(r["question_trace"]) for r in records),
                "certs": sum(r["resources"]["n_certified_archive_total"] for r in records),
                "depth1_plus": sum(r["resources"]["n_func_comp_children_cert"] for r in records),
                "candidate_flop_proxy": mean(r["resources"]["cand_eval_flops_est"] for r in records),
            }
            if arm != "random":
                pairs[arm] = paired((j["root"], j["policies"]["random"]["metrics"]["eval_nll"] -
                                     j["policies"][arm]["metrics"]["eval_nll"]) for j in samples)
        extra = {}
        for arm in ("no_question", "no_competing", "random_question", "yoked_mono", "yoked_nocomp"):
            extra[arm] = paired((j["root"], j["policies"][arm]["metrics"]["eval_nll"] -
                                 j["policies"]["question"]["metrics"]["eval_nll"]) for j in samples)
        holm([pairs[k] for k in ("ratio", "question")] + list(extra.values()))
        yokes = all(s["policies"][p]["trajectory_hashes"] == s["policies"]["question"]["trajectory_hashes"]
                    for p in ("yoked_mono", "yoked_nocomp") for s in samples)
        same_no_question = all(j["policies"]["ratio"]["trajectory_hashes"] ==
                               j["policies"]["no_question"]["trajectory_hashes"] for j in samples)
        report[family] = {"arms": arms, "vs_random": pairs, "question_pairing": extra, "verified_yoke_input": yokes,
                          "ratio_equals_no_question": same_no_question}
    return report


def witness(rows):
    arms = groups(rows, "E3_counterexample_local")
    def branch(j):
        return any(e.get("reason") == "COUNTEREXAMPLE_REVISION" and e["block"] >= 19 for e in j["event_log"])
    return {
        "arms": per_arm(arms),
        "branch_roots": {arm: [root for root, j in collection.items() if branch(j)] for arm, collection in arms.items()},
        "branch_incidence": compare(arms["witness36"], arms["single36"], branch),
        "unchanged_scope_effect": compare(arms["single36"], arms["witness36"], lambda j: j["components"]["unchanged"]["joint"]),
        "changed_scope_effect": compare(arms["single36"], arms["witness36"], lambda j: j["components"]["changed"]["joint"]),
        "witness_trigger_roots": [root for root, j in arms["witness36"].items()
                                  if any(item["streak"] >= 2 for item in j["witness_trace"])],
    }


def rng_isolation(single, isolated):
    inherited = groups(single, K1)["single108"]
    safe = groups(isolated, K1)["single108"]
    certify = lambda j: not j["depth2_censored"]
    return {
        "arms": {"inherited": per_arm({"single108": inherited})["single108"],
                 "probe_rng_isolated": per_arm({"single108": safe})["single108"]},
        "isolated_vs_inherited": compare(safe, inherited, certify),
        "early_window": {str(r): j["time_to_depth2"] for r, j in safe.items()
                         if certify(j) and j["time_to_depth2"] <= 36},
        "changed_outcomes": sum(certify(inherited[r]) != certify(safe[r]) for r in safe),
        "matched_data": all(j["trajectory_per_block"] == inherited[r]["trajectory_per_block"] for r, j in safe.items()),
    }


def main():
    single = load("v27single001")
    mech = read(STUDY / "reports" / "mechanical_v27.json")
    audit = load("v27audit001")
    exact = load("v27audit002")
    follow = load("v27lineage002")
    report = {
        "timing": timing(single + load("v27timing001")),
        "combination": combine(single + load("v27combine001")),
        "regressions": {family: per_arm(groups(rows, family)) for rows in [load("v27regression001")]
                        for family in sorted({j["family"] for j in rows})},
        "inquiry": inquiry(load("v27inquiry001")),
        "witness": witness(load("v27witness001")),
        "rng_isolation": rng_isolation(single, load("v27rng003")),
        "legacy_audit_initial": crossed_stats(audit, "conditional_eligible"),
        "legacy_audit_exact_schedule": crossed_stats(exact, "conditional_eligible"),
        "lineage_followup": {arm: crossed_stats([j for j in follow if j["arm"] == arm], "eligible")
                             for arm in sorted({j["arm"] for j in follow})},
        "mechanical": mech["result"],
    }
    atomic_write_json(STUDY / "reports" / "summary_v27.json", report)


if __name__ == "__main__":
    main()
