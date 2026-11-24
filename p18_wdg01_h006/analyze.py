"""Comprehensive H006 analyzer: Oracle vs Learned Case 1-4 audit, paired root ablations,
causal counterfactuals, selection bias, failure catalog, and trace export."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from p18_open_concept_h004.wire import lock


def _goal_summary(goals):
    if not goals:
        return {"success": None, "actions": None, "regret": None, "wrong_rate": None}
    succ = float(np.mean([1.0 if g["success"] else 0.0 for g in goals]))
    acts = float(np.mean([g["actions"] for g in goals]))
    reg = float(np.mean([g["oracle_return"] - g["gain"] for g in goals]))
    steps = [s for g in goals for s in g["steps"]]
    wrong = float(np.mean([1.0 if s["wrong_action"] else 0.0 for s in steps])) if steps else 0.0
    return {"success": succ, "actions": acts, "regret": reg, "wrong_rate": wrong}


def _paired_stats(diffs):
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    pos = int(np.sum(arr > 1e-12))
    neg = int(np.sum(arr < -1e-12))
    eq = int(n - pos - neg)
    p_val = None
    if n >= 5 and (pos + neg) > 0:
        try:
            p_val = float(wilcoxon(arr, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            p_val = None
    return {
        "n_roots": n,
        "mean": float(np.mean(arr)) if n else None,
        "sd": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "min": float(np.min(arr)) if n else None,
        "max": float(np.max(arr)) if n else None,
        "positive_roots": pos,
        "negative_roots": neg,
        "equal_roots": eq,
        "wilcoxon_p": p_val,
    }


def classify_case(learned_full, learned_block, oracle_full, oracle_block, thresh=0.005):
    """Apply Section 5 Case 1-4 decision logic on a single world root."""
    oracle_gain = oracle_block - oracle_full
    learned_gain = learned_block - learned_full
    oracle_ok = oracle_gain > thresh
    learned_ok = learned_gain > thresh
    if oracle_ok and learned_ok:
        return "CASE_3_OPEN_MAP_AND_REUSE_EFFECTIVE"
    if oracle_ok and not learned_ok:
        return "CASE_1_MAPPING_ESTIMATION_BOTTLENECK"
    if not oracle_ok:
        return "CASE_2_REPRESENTATION_OR_TRANSFER_LIMIT"
    return "CASE_4_NO_FUNCTIONAL_REUSE"


def analyze_run(run_dir: Path, out_dir: Path, is_w4: bool = False):
    run_dir = run_dir.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    run_meta = json.loads((run_dir / "RUN.json").read_bytes())
    cfg = run_meta["protocol"]["budget"]
    c_final = str(cfg["C"])

    rows = []
    by_fam_root = defaultdict(dict)
    continuity_lines = []
    dep_lines = []
    causal_records = []
    oracle_records = []
    failures = []

    for root_dir in sorted(run_dir.iterdir()):
        if not root_dir.is_dir() or root_dir.name.startswith("tune_"):
            continue
        for arm_dir in sorted(root_dir.iterdir()):
            res_path = arm_dir / "result.json"
            if not res_path.exists():
                continue
            res = json.loads(res_path.read_bytes())
            fam = res["family"]
            seed = res["seed"]
            arm = res["arm"]
            ev = res["evaluation"]
            scores = ev["scores"]
            res_cost = res["resource"]
            fmap = res.get("final_map") or {}
            tmap = ev.get("mapping_to_A") or {}

            # Traces
            for step in res.get("lineage", []):
                continuity_lines.append({"case": f"{fam}_{seed}/{arm}", **step})
            for evt in res.get("dependency_events", []):
                dep_lines.append({"family": fam, "root": seed, "arm": arm, **evt})

            gs = _goal_summary(ev["goals"].get("selected", []))
            ret = ev.get("retention", {})
            ret_a = ret["A"]["mse"] if "A" in ret else None
            ret_b = ret["B"]["mse"] if "B" in ret else None

            fit_mse = fmap.get("fit_mse") or [None, None]
            ver_mse = fmap.get("verify_mse") or [None, None]
            bias_gap = fmap.get("selection_bias_gap") or [None, None]
            ent = fmap.get("action_entropies") or [None, None, None]

            rec = {
                "family": fam,
                "seed": seed,
                "arm": arm,
                "arm_scope": "CORE_EXECUTION",
                "mse_C00": scores["0"]["selected"]["mse"],
                "mse_C12": scores["12"]["selected"]["mse"] if "12" in scores else None,
                "mse_C18": scores["18"]["selected"]["mse"] if "18" in scores else None,
                "mse_C24": scores[c_final]["selected"]["mse"],
                "ch0_mse": scores[c_final]["selected"]["channels"][0],
                "ch1_mse": scores[c_final]["selected"]["channels"][1],
                "goal_success": gs["success"],
                "goal_actions": gs["actions"],
                "goal_regret": gs["regret"],
                "goal_wrong_rate": gs["wrong_rate"],
                "retention_A_mse": ret_a,
                "retention_B_mse": ret_b,
                "retention_exact_match": res.get("retention_exact_match"),
                "active_ch0": bool(res["final_routing"][0]),
                "active_ch1": bool(res["final_routing"][1]),
                "held_ch0": 0 in res.get("quarantined", []),
                "held_ch1": 1 in res.get("quarantined", []),
                "abstentions": res_cost.get("abstentions", 0),
                "map_kind": fmap.get("kind"),
                "map_confidence": fmap.get("confidence"),
                "fit_mse_mean": float(np.mean(fit_mse)) if all(v is not None for v in fit_mse) else None,
                "verify_mse_mean": float(np.mean(ver_mse)) if all(v is not None for v in ver_mse) else None,
                "selection_bias_gap_mean": float(np.mean(bias_gap)) if all(v is not None for v in bias_gap) else None,
                "mean_action_entropy": float(np.mean(ent)) if all(v is not None for v in ent) else None,
                "sensor_frob_err": None,
                "active_sensor_frob_err": None,
                "action_exact": None,
                "func_equiv_mse": None,
                "true_dist_to_signed_perms": tmap.get("min_dist_to_signed_perms"),
                "learner_cpu_s": res_cost["learner_cpu_seconds"],
                "inherited_cpu_s": res_cost["inherited_learner_cpu_seconds"],
                "total_cpu_s": res_cost["learner_cpu_seconds"] + res_cost["inherited_learner_cpu_seconds"],
                "learner_rss_mb": res_cost["learner_peak_sampled_rss"] / (1024 * 1024),
                "query_actions": res_cost["query_actions"],
                "source_samples": res_cost["source_samples"],
                "w4_shift_step": tmap.get("w4_shift_step"),
                "w4_shift_mode": tmap.get("w4_shift_mode"),
            }
            rows.append(rec)
            by_fam_root[(fam, seed)][arm] = rec

            # Add evaluator-only Oracle diagnostic rows & Causal interventions from LEARNED_MAP_FULL
            if arm == "LEARNED_MAP_FULL":
                od = res.get("oracle_diagnostic")
                if od:
                    me = od["mapping_errors"][c_final]
                    rec["sensor_frob_err"] = me["sensor_frob_error"]
                    rec["active_sensor_frob_err"] = me["active_sensor_frob_error"]
                    rec["action_exact"] = me["action_exact_match"]
                    rec["func_equiv_mse"] = me["functional_equivalence_mse"]

                    for o_arm in ("ORACLE_MAP_FULL", "ORACLE_MAP_BLOCK", "ORACLE_SENSOR_ONLY", "ORACLE_ACTION_ONLY"):
                        ogs = _goal_summary(od["goals"].get(o_arm, []))
                        orec = {
                            "family": fam,
                            "seed": seed,
                            "arm": o_arm,
                            "arm_scope": "EVALUATOR_ONLY_DIAGNOSTIC",
                            "mse_C00": od["scores"]["0"][o_arm]["mse"],
                            "mse_C12": od["scores"]["12"][o_arm]["mse"] if "12" in od["scores"] else None,
                            "mse_C18": od["scores"]["18"][o_arm]["mse"] if "18" in od["scores"] else None,
                            "mse_C24": od["scores"][c_final][o_arm]["mse"],
                            "ch0_mse": od["scores"][c_final][o_arm]["channels"][0],
                            "ch1_mse": od["scores"][c_final][o_arm]["channels"][1],
                            "goal_success": ogs["success"],
                            "goal_actions": ogs["actions"],
                            "goal_regret": ogs["regret"],
                            "goal_wrong_rate": ogs["wrong_rate"],
                            "retention_A_mse": ret_a,
                            "retention_B_mse": ret_b,
                            "retention_exact_match": True,
                            "active_ch0": o_arm != "ORACLE_MAP_BLOCK",
                            "active_ch1": o_arm != "ORACLE_MAP_BLOCK",
                            "held_ch0": False,
                            "held_ch1": False,
                            "abstentions": 0,
                            "map_kind": o_arm,
                            "map_confidence": 1.0,
                            "fit_mse_mean": None,
                            "verify_mse_mean": None,
                            "selection_bias_gap_mean": None,
                            "mean_action_entropy": 0.0,
                            "sensor_frob_err": 0.0 if "SENSOR" in o_arm or "MAP" in o_arm else me["sensor_frob_error"],
                            "active_sensor_frob_err": 0.0 if "SENSOR" in o_arm or "MAP" in o_arm else me["active_sensor_frob_error"],
                            "action_exact": True if "ACTION" in o_arm or "MAP" in o_arm else me["action_exact_match"],
                            "func_equiv_mse": 0.0 if "MAP_FULL" in o_arm else me["functional_equivalence_mse"],
                            "true_dist_to_signed_perms": tmap.get("min_dist_to_signed_perms"),
                            "learner_cpu_s": 0.0,
                            "inherited_cpu_s": res_cost["inherited_learner_cpu_seconds"],
                            "total_cpu_s": res_cost["inherited_learner_cpu_seconds"],
                            "learner_rss_mb": 0.0,
                            "query_actions": res_cost["query_actions"],
                            "source_samples": res_cost["source_samples"],
                            "w4_shift_step": tmap.get("w4_shift_step"),
                            "w4_shift_mode": tmap.get("w4_shift_mode"),
                        }
                        rows.append(orec)
                        by_fam_root[(fam, seed)][o_arm] = orec

                # Causal counterfactual interventions (Section 7)
                c_views = scores[c_final]
                if "block_both" in c_views:
                    base_mse = c_views["selected"]["mse"]
                    base_ch = c_views["selected"]["channels"]
                    base_gs = _goal_summary(ev["goals"].get("selected", []))
                    iv = {}
                    for vname in (
                        "block_channel_0",
                        "block_channel_1",
                        "block_both",
                        "restore_channel_0",
                        "map_perturb",
                        "content_swap_unrelated",
                        "item_remove_ch0",
                        "item_restore_ch0",
                        "unrelated_item_remove",
                    ):
                        if vname in c_views:
                            vgs = _goal_summary(ev["goals"].get(vname, [])) if vname in ev["goals"] else None
                            iv[vname] = {
                                "mse": c_views[vname]["mse"],
                                "mse_delta": c_views[vname]["mse"] - base_mse,
                                "ch_delta": [c_views[vname]["channels"][c] - base_ch[c] for c in (0, 1)],
                                "goal_success_delta": (vgs["success"] - base_gs["success"]) if vgs and vgs["success"] is not None else None,
                                "goal_regret_delta": (vgs["regret"] - base_gs["regret"]) if vgs and vgs["regret"] is not None else None,
                            }
                    causal_records.append({
                        "family": fam,
                        "seed": seed,
                        "active_routing": res["final_routing"],
                        "unrelated_item_remove_max_abs_diff": res.get("unrelated_item_remove_max_abs_diff"),
                        "interventions": iv,
                    })

    # Per-world Oracle vs Learned Case 1-4 audit (at C12, C18, C24) & Failure catalog
    families = sorted({fam for fam, _ in by_fam_root})
    case_counts_by_family = {f: defaultdict(int) for f in families}
    case_counts_c12 = {f: defaultdict(int) for f in families}
    case_counts_c18 = {f: defaultdict(int) for f in families}
    for (fam, seed), arms_dict in sorted(by_fam_root.items()):
        if "LEARNED_MAP_FULL" not in arms_dict or "ORACLE_MAP_FULL" not in arms_dict:
            continue
        lf = arms_dict["LEARNED_MAP_FULL"]
        lb = arms_dict["LEARNED_MAP_BLOCK"]
        of = arms_dict["ORACLE_MAP_FULL"]
        ob = arms_dict["ORACLE_MAP_BLOCK"]
        osens = arms_dict["ORACLE_SENSOR_ONLY"]
        oact = arms_dict["ORACLE_ACTION_ONLY"]
        case = classify_case(lf["mse_C24"], lb["mse_C24"], of["mse_C24"], ob["mse_C24"])
        case_c12 = classify_case(lf["mse_C12"], lb["mse_C12"], of["mse_C12"], ob["mse_C12"])
        case_c18 = classify_case(lf["mse_C18"], lb["mse_C18"], of["mse_C18"], ob["mse_C18"])
        case_counts_by_family[fam][case] += 1
        case_counts_c12[fam][case_c12] += 1
        case_counts_c18[fam][case_c18] += 1

        # Sensor vs Action error attribution (Section 6)
        gap_to_oracle = lf["mse_C24"] - of["mse_C24"]
        sensor_fix = lf["mse_C24"] - osens["mse_C24"]
        action_fix = lf["mse_C24"] - oact["mse_C24"]
        if gap_to_oracle <= 0.005:
            err_cause = "NO_SIGNIFICANT_MAPPING_GAP"
        elif sensor_fix > 0.5 * gap_to_oracle and action_fix <= 0.25 * gap_to_oracle:
            err_cause = "SENSOR_MAPPING_ERROR"
        elif action_fix > 0.5 * gap_to_oracle and sensor_fix <= 0.25 * gap_to_oracle:
            err_cause = "ACTION_MAPPING_ERROR"
        else:
            err_cause = "JOINT_OR_NONTRANSFERABLE"

        orec = {
            "family": fam,
            "seed": seed,
            "case": case,
            "case_C12": case_c12,
            "case_C18": case_c18,
            "error_cause": err_cause,
            "learned_full_mse": lf["mse_C24"],
            "learned_block_mse": lb["mse_C24"],
            "oracle_full_mse": of["mse_C24"],
            "oracle_block_mse": ob["mse_C24"],
            "oracle_sensor_only_mse": osens["mse_C24"],
            "oracle_action_only_mse": oact["mse_C24"],
            "learned_goal_success": lf["goal_success"],
            "oracle_goal_success": of["goal_success"],
            "block_goal_success": lb["goal_success"],
            "map_kind": lf["map_kind"],
            "active_sensor_frob_err": lf["active_sensor_frob_err"],
            "action_exact": lf["action_exact"],
            "func_equiv_mse": lf["func_equiv_mse"],
            "fit_mse": lf["fit_mse_mean"],
            "verify_mse": lf["verify_mse_mean"],
            "selection_bias_gap": lf["selection_bias_gap_mean"],
            "active_routing": [lf["active_ch0"], lf["active_ch1"]],
        }
        oracle_records.append(orec)

        # Log explicit failure cases & counterexamples
        if case == "CASE_1_MAPPING_ESTIMATION_BOTTLENECK" and fam not in ("W2", "W1c_unrec"):
            failures.append({"type": "MAPPING_BOTTLENECK", **orec})
        if fam == "W2" and (lf["active_ch0"] or lf["active_ch1"]):
            failures.append({"type": "FALSE_INTEGRATION_ON_W2", **orec})
        if fam == "W1c_unrec" and (lf["active_ch0"] or lf["active_ch1"]):
            failures.append({"type": "OVERCONFIDENT_ACCEPT_ON_UNREC", **orec})
        for nn_arm in ("PRETRAINED_NEURAL_ADAPT", "PRETRAINED_NEURAL_TOTAL", "NONINTEGRATING"):
            if nn_arm in arms_dict and arms_dict[nn_arm]["mse_C24"] + 0.002 < lf["mse_C24"]:
                failures.append({
                    "type": f"{nn_arm}_BEATS_LEARNED_MAP_FULL",
                    "family": fam,
                    "seed": seed,
                    "learned_full_mse": lf["mse_C24"],
                    "rival_mse": arms_dict[nn_arm]["mse_C24"],
                    "learned_goal": lf["goal_success"],
                    "rival_goal": arms_dict[nn_arm]["goal_success"],
                })

    # Family x Arm aggregate table
    fam_arm_summary = {}
    for fam in families:
        fam_arm_summary[fam] = {}
        arm_names = sorted({arm for (f, _), d in by_fam_root.items() if f == fam for arm in d})
        for arm in arm_names:
            recs = [d[arm] for (f, _), d in sorted(by_fam_root.items()) if f == fam and arm in d]
            def _mean(k):
                vals = [r[k] for r in recs if r[k] is not None]
                return float(np.mean(vals)) if vals else None
            fam_arm_summary[fam][arm] = {
                "n_roots": len(recs),
                "mse_C00": _mean("mse_C00"),
                "mse_C12": _mean("mse_C12"),
                "mse_C18": _mean("mse_C18"),
                "mse_C24": _mean("mse_C24"),
                "goal_success": _mean("goal_success"),
                "goal_regret": _mean("goal_regret"),
                "goal_wrong_rate": _mean("goal_wrong_rate"),
                "retention_A_mse": _mean("retention_A_mse"),
                "retention_B_mse": _mean("retention_B_mse"),
                "active_ch0_rate": _mean("active_ch0"),
                "active_ch1_rate": _mean("active_ch1"),
                "held_ch0_rate": _mean("held_ch0"),
                "held_ch1_rate": _mean("held_ch1"),
                "fit_mse_mean": _mean("fit_mse_mean"),
                "verify_mse_mean": _mean("verify_mse_mean"),
                "selection_bias_gap_mean": _mean("selection_bias_gap_mean"),
                "func_equiv_mse": _mean("func_equiv_mse"),
                "active_sensor_frob_err": _mean("active_sensor_frob_err"),
                "action_exact_rate": _mean("action_exact"),
                "mean_action_entropy": _mean("mean_action_entropy"),
                "learner_cpu_s": _mean("learner_cpu_s"),
                "total_cpu_s": _mean("total_cpu_s"),
                "learner_rss_mb": _mean("learner_rss_mb"),
                "linear_selected_rate": float(np.mean([1.0 if r["map_kind"] == "LINEAR" else 0.0 for r in recs])) if recs else None,
            }

    # Paired root contrasts: LEARNED_MAP_FULL minus other arms
    paired = {}
    for fam in families:
        paired[fam] = {}
        seeds = sorted([s for f, s in by_fam_root if f == fam])
        others = sorted({a for s in seeds for a in by_fam_root[(fam, s)] if a != "LEARNED_MAP_FULL"})
        for other in others:
            pairs = [(by_fam_root[(fam, s)]["LEARNED_MAP_FULL"], by_fam_root[(fam, s)][other])
                     for s in seeds if "LEARNED_MAP_FULL" in by_fam_root[(fam, s)] and other in by_fam_root[(fam, s)]]
            if not pairs:
                continue
            paired[fam][other] = {
                "mse_C24_diff": _paired_stats([a["mse_C24"] - b["mse_C24"] for a, b in pairs]),
                "mse_C18_diff": _paired_stats([a["mse_C18"] - b["mse_C18"] for a, b in pairs if a["mse_C18"] is not None]),
                "goal_success_diff": _paired_stats([a["goal_success"] - b["goal_success"] for a, b in pairs if a["goal_success"] is not None]),
                "goal_regret_diff": _paired_stats([a["goal_regret"] - b["goal_regret"] for a, b in pairs if a["goal_regret"] is not None]),
            }

    # Write CSV & JSON artifacts
    if rows:
        csv_path = out_dir / "WORLD_METRICS.csv"
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    def _write_json(path, obj):
        path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    _write_json(out_dir / "ORACLE_VS_LEARNED_AUDIT.json", {
        "case_counts_by_family_C24": {f: dict(d) for f, d in case_counts_by_family.items()},
        "case_counts_by_family_C18": {f: dict(d) for f, d in case_counts_c18.items()},
        "case_counts_by_family_C12": {f: dict(d) for f, d in case_counts_c12.items()},
        "per_world": oracle_records,
    })
    _write_json(out_dir / "TRANSFER_ABLATIONS.json", {
        "family_arm_summary": fam_arm_summary,
        "paired_full_minus_other": paired,
    })
    _write_json(out_dir / "CAUSAL_INTERVENTIONS.json", {"records": causal_records})
    _write_json(out_dir / "FAILURE_AND_COUNTEREXAMPLES.json", {"count": len(failures), "cases": failures})

    with (out_dir / "CORE_CONTINUITY_TRACE.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for line in continuity_lines:
            f.write(json.dumps(line, sort_keys=True) + "\n")
    with (out_dir / "KNOWLEDGE_DEPENDENCY_TRACE.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for line in dep_lines:
            f.write(json.dumps(line, sort_keys=True) + "\n")

    # Print crisp console summary
    print(f"\n=== SUMMARY ({run_dir.name}) ===")
    for fam in families:
        s = fam_arm_summary[fam]
        lf = s.get("LEARNED_MAP_FULL", {})
        lb = s.get("LEARNED_MAP_BLOCK", {})
        of = s.get("ORACLE_MAP_FULL", {})
        old = s.get("OLD_FINITE_MAP", {})
        sc = s.get("SCRATCH_C", {})
        nna = s.get("PRETRAINED_NEURAL_ADAPT", {})
        nnt = s.get("PRETRAINED_NEURAL_TOTAL", {})
        ni = s.get("NONINTEGRATING", {})
        def fmt(d, k="mse_C24"):
            v = d.get(k)
            return f"{v:.5f}" if v is not None else "   -   "
        def fmtg(d):
            v = d.get("goal_success")
            return f"{100*v:4.1f}%" if v is not None else "  -  "
        print(
            f"{fam:10s} | LF={fmt(lf)}({fmtg(lf)}) OF={fmt(of)}({fmtg(of)}) LB={fmt(lb)}({fmtg(lb)}) "
            f"OLD={fmt(old)} SCR={fmt(sc)} NNA={fmt(nna)}({fmtg(nna)}) NNT={fmt(nnt)}({fmtg(nnt)}) NI={fmt(ni)} "
            f"| route=[{lf.get('active_ch0_rate',0):.2f},{lf.get('active_ch1_rate',0):.2f}] cases={dict(case_counts_by_family[fam])}"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--w4", action="store_true")
    a = p.parse_args()
    analyze_run(a.run_dir, a.out_dir, is_w4=a.w4)


if __name__ == "__main__":
    main()
