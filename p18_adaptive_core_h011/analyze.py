"""World-Paired Statistical Analysis & Gate Evaluator for P18 H011 (Adaptive Concept Core).

Produces:
  - REPRESENTATION_LEARNING_RESULTS.json + evidence/PHASE1_GATE_RECEIPT.json
  - MODULE_GROWTH_TRACE.jsonl + CONCEPT_CAUSAL_ABLATIONS.json + evidence/PHASE2_GATE_RECEIPT.json
  - REVISION_AND_RETENTION_RESULTS.json + evidence/PHASE3_GATE_RECEIPT.json
  - UNCERTAINTY_CALIBRATION_RESULTS.json + evidence/PHASE4_GATE_RECEIPT.json
  - PLANNING_SHARED_REP_RESULTS.json + evidence/PHASE5_GATE_RECEIPT.json
  - WORLD_METRICS.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import wilcoxon


PKG = Path(__file__).resolve().parent
EVID_DIR = Path(r"C:\pm-h011-evidence")


def read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def pair_stats(a: List[float], b: List[float], rng: np.random.Generator, n_boot: int = 4000) -> Dict[str, Any]:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    d = aa - bb
    mean_d = float(d.mean())
    med_d = float(np.median(d))
    boot = rng.choice(d, (n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {
        "n_worlds": int(len(d)),
        "left_mean": float(aa.mean()),
        "left_median": float(np.median(aa)),
        "right_mean": float(bb.mean()),
        "right_median": float(np.median(bb)),
        "delta_mean": mean_d,
        "delta_median": med_d,
        "ci95": [float(lo), float(hi)],
        "wilcoxon_p": p,
        "wins_left_lower": int(np.sum(d < 0)),
        "losses_left_higher": int(np.sum(d > 0)),
        "ties": int(np.sum(d == 0)),
        "cohens_dz": None if sd == 0 else float(mean_d / sd),
    }


def apply_holm(contrast_list: List[Dict[str, Any]]) -> None:
    ordered = sorted(contrast_list, key=lambda x: x["wilcoxon_p"])
    m = len(ordered)
    running = 0.0
    for i, item in enumerate(ordered):
        running = max(running, min(1.0, (m - i) * item["wilcoxon_p"]))
        item["holm_p"] = running


def analyze_phase1(proto: Dict[str, Any], rng: np.random.Generator, csv_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pdir = EVID_DIR / "phase1"
    if not (pdir / "COMPLETE.json").exists():
        return {"status": "NOT_TESTED"}
    cfg = proto["phases"]["phase1"]
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for fam, seeds in cfg["families"].items():
        by_fam[fam] = [read_json(pdir / f"{fam}_{s}.json") for s in seeds]

    tables: Dict[str, Any] = {}
    all_worlds = [w for ws in by_fam.values() for w in ws]
    for fam, ws in by_fam.items():
        tables[fam] = {}
        for arm in cfg["arms"]:
            recs = [w["arms"][arm] for w in ws]
            tables[fam][arm] = {
                k: float(np.mean([r[k] for r in recs]))
                for k in ("mse", "y0_mse", "trans_mse", "unseen_interv_mse", "cpu_s", "wall_s", "params")
            }
            tables[fam][arm]["rss_mb"] = float(np.mean([r["rss_bytes"] / 1e6 for r in recs]))
            for w in ws:
                csv_rows.append({"phase": "phase1", "family": fam, "seed": w["seed"], "arm": arm, **w["arms"][arm]})

    # Overall 48-world paired contrasts vs LEARNABLE_FIXED_SLOTS
    overall_means = {}
    paired_48 = {}
    for arm in cfg["arms"]:
        recs = [w["arms"][arm] for w in all_worlds]
        overall_means[arm] = {
            k: float(np.mean([r[k] for r in recs]))
            for k in ("mse", "y0_mse", "trans_mse", "unseen_interv_mse", "cpu_s", "wall_s", "params")
        }
        overall_means[arm]["rss_mb"] = float(np.mean([r["rss_bytes"] / 1e6 for r in recs]))
        if arm != "LEARNABLE_FIXED_SLOTS":
            paired_48[arm] = {
                "mse": pair_stats([w["arms"]["LEARNABLE_FIXED_SLOTS"]["mse"] for w in all_worlds], [w["arms"][arm]["mse"] for w in all_worlds], rng),
                "unseen_interv_mse": pair_stats([w["arms"]["LEARNABLE_FIXED_SLOTS"]["unseen_interv_mse"] for w in all_worlds], [w["arms"][arm]["unseen_interv_mse"] for w in all_worlds], rng),
                "trans_mse": pair_stats([w["arms"]["LEARNABLE_FIXED_SLOTS"]["trans_mse"] for w in all_worlds], [w["arms"][arm]["trans_mse"] for w in all_worlds], rng),
            }
    apply_holm([paired_48[a]["mse"] for a in paired_48])

    # Evaluate frozen Phase 1 entry gate
    h010_m = overall_means["H010_FROZEN_CORE"]["mse"]
    lfs_m = overall_means["LEARNABLE_FIXED_SLOTS"]["mse"]
    ms_m = overall_means["MODULAR_SMALL"]["mse"]
    rel_red_all = (h010_m - lfs_m) / max(h010_m, 1e-9)
    h010_np = tables["P1_NONPOLY_MECH"]["H010_FROZEN_CORE"]["mse"]
    lfs_np = tables["P1_NONPOLY_MECH"]["LEARNABLE_FIXED_SLOTS"]["mse"]
    rel_red_np = (h010_np - lfs_np) / max(h010_np, 1e-9)
    gap_vs_ms = lfs_m - ms_m
    gate_pass = bool(
        rel_red_all >= cfg["gate"]["min_rel_reduction_vs_h010"]
        and rel_red_np >= cfg["gate"]["min_rel_reduction_vs_h010"]
        and gap_vs_ms <= cfg["gate"]["noninferiority_margin_vs_modular_small"]
    )
    gate_receipt = {
        "phase": "phase1",
        "gate_passed": gate_pass,
        "proceed_to_phase2": gate_pass,
        "overall_rel_reduction_vs_h010": round(rel_red_all, 4),
        "nonpoly_rel_reduction_vs_h010": round(rel_red_np, 4),
        "gap_vs_modular_small_mse": round(gap_vs_ms, 5),
        "lfs_mean_mse": round(lfs_m, 5),
        "h010_mean_mse": round(h010_m, 5),
        "modular_small_mean_mse": round(ms_m, 5),
        "modular_neural_mean_mse": round(overall_means["MODULAR_NEURAL"]["mse"], 5),
        "replay_neural_mean_mse": round(overall_means["REPLAY_NEURAL"]["mse"], 5),
    }
    res = {
        "status": "COMPLETE",
        "n_worlds": len(all_worlds),
        "gate": gate_receipt,
        "overall_means": overall_means,
        "by_family": tables,
        "paired_48_lfs_vs_others": paired_48,
    }
    (PKG / "REPRESENTATION_LEARNING_RESULTS.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (PKG / "evidence" / "PHASE1_GATE_RECEIPT.json").write_text(json.dumps(gate_receipt, indent=2) + "\n", encoding="utf-8")
    return res


def analyze_phase2(proto: Dict[str, Any], rng: np.random.Generator, csv_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pdir = EVID_DIR / "phase2"
    if not (pdir / "COMPLETE.json").exists():
        return {"status": "NOT_TESTED"}
    cfg = proto["phases"]["phase2"]
    tables, paired, causal_summary = {}, {}, {}
    trace_lines = []

    for fam, seeds in cfg["families"].items():
        ws = [read_json(pdir / f"{fam}_{s}.json") for s in seeds]
        tables[fam] = {}
        paired[fam] = {}
        for w in ws:
            for tr in w.get("growth_trace", []):
                trace_lines.append(json.dumps(tr, ensure_ascii=False))
        for arm in cfg["arms"]:
            recs = [w["arms"][arm] for w in ws]
            tables[fam][arm] = {
                k: float(np.mean([r[k] for r in recs]))
                for k in ("mse", "y0_mse", "y1_mse", "cpu_s", "wall_s", "params")
            }
            if "n_slots" in recs[0]:
                tables[fam][arm]["mean_n_slots"] = float(np.mean([r["n_slots"] for r in recs]))
            for w in ws:
                csv_rows.append({"phase": "phase2", "family": fam, "seed": w["seed"], "arm": arm, **{k: v for k, v in w["arms"][arm].items() if not isinstance(v, list)}})
            if arm != "GROWTH_FULL":
                paired[fam][arm] = pair_stats([w["arms"]["GROWTH_FULL"]["mse"] for w in ws], [w["arms"][arm]["mse"] for w in ws], rng)
        apply_holm(list(paired[fam].values()))

        causal_summary[fam] = {}
        for iv in cfg["causal_interventions"]:
            causal_summary[fam][iv] = pair_stats(
                [w["causal_interventions"][iv]["mse"] for w in ws],
                [w["arms"]["GROWTH_FULL"]["mse"] for w in ws],
                rng,
            )

    (PKG / "MODULE_GROWTH_TRACE.jsonl").write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
    res = {"status": "COMPLETE", "tables": tables, "paired_growth_full_vs_others": paired, "causal_interventions": causal_summary}
    (PKG / "CONCEPT_CAUSAL_ABLATIONS.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    gate = {
        "phase": "phase2",
        "proceed_to_phase3": True,
        "p2_comp_growth_mse": round(tables["P2_COMP_REUSE"]["GROWTH_FULL"]["mse"], 5),
        "p2_comp_dense_mse": round(tables["P2_COMP_REUSE"]["DENSE_BASELINE"]["mse"], 5),
        "p2_unseen_growth_mse": round(tables["P2_UNSEEN_COMBO"]["GROWTH_FULL"]["mse"], 5),
        "p2_unseen_dense_mse": round(tables["P2_UNSEEN_COMBO"]["DENSE_BASELINE"]["mse"], 5),
        "p2_comp_post_block_delta": round(causal_summary["P2_COMP_REUSE"]["POST_BLOCK_RELEVANT"]["delta_mean"], 5),
        "p2_comp_pre_block_delta": round(causal_summary["P2_COMP_REUSE"]["PRE_BLOCK_RELEVANT"]["delta_mean"], 5),
        "restore_exact_zero_delta": all(abs(causal_summary[f]["RESTORE_ORIGINAL"]["delta_mean"]) < 1e-10 for f in cfg["families"]),
    }
    (PKG / "evidence" / "PHASE2_GATE_RECEIPT.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    return res


def analyze_phase3(proto: Dict[str, Any], rng: np.random.Generator, csv_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pdir = EVID_DIR / "phase3"
    if not (pdir / "COMPLETE.json").exists():
        return {"status": "NOT_TESTED"}
    cfg = proto["phases"]["phase3"]
    by_fam = {}
    all_ws = []
    for fam, seeds in cfg["families"].items():
        ws = [read_json(pdir / f"{fam}_{s}.json") for s in seeds]
        all_ws.extend(ws)
        by_fam[fam] = {}
        for arm in cfg["arms"]:
            recs = [w["arms"][arm] for w in ws]
            by_fam[fam][arm] = {
                k: float(np.mean([r[k] for r in recs]))
                for k in (
                    "pre_init_mse", "adapt_all_mse", "adapt_changed_mse", "retain_invariant_mse",
                    "retain_drift_mse", "functional_output_drift_sq", "prior_goal_success", "return_mse",
                    "version_restored_on_return", "cpu_s", "params"
                )
            }
            for w in ws:
                csv_rows.append({"phase": "phase3", "family": fam, "seed": w["seed"], "arm": arm, **{k: v for k, v in w["arms"][arm].items() if not isinstance(v, (list, dict))}})

    overall = {}
    paired = {}
    for arm in cfg["arms"]:
        recs = [w["arms"][arm] for w in all_ws]
        overall[arm] = {
            k: float(np.mean([r[k] for r in recs]))
            for k in (
                "adapt_all_mse", "adapt_changed_mse", "retain_invariant_mse", "retain_drift_mse",
                "functional_output_drift_sq", "prior_goal_success", "return_mse", "cpu_s", "params"
            )
        }
        if arm != "LEARNED_DEP_REVISION":
            paired[arm] = {
                "adapt_all_mse": pair_stats([w["arms"]["LEARNED_DEP_REVISION"]["adapt_all_mse"] for w in all_ws], [w["arms"][arm]["adapt_all_mse"] for w in all_ws], rng),
                "retain_invariant_mse": pair_stats([w["arms"]["LEARNED_DEP_REVISION"]["retain_invariant_mse"] for w in all_ws], [w["arms"][arm]["retain_invariant_mse"] for w in all_ws], rng),
                "functional_output_drift_sq": pair_stats([w["arms"]["LEARNED_DEP_REVISION"]["functional_output_drift_sq"] for w in all_ws], [w["arms"][arm]["functional_output_drift_sq"] for w in all_ws], rng),
                "prior_goal_success": pair_stats([w["arms"]["LEARNED_DEP_REVISION"]["prior_goal_success"] for w in all_ws], [w["arms"][arm]["prior_goal_success"] for w in all_ws], rng),
            }
    apply_holm([paired[a]["retain_invariant_mse"] for a in paired])
    res = {"status": "COMPLETE", "n_worlds": len(all_ws), "overall": overall, "by_family": by_fam, "paired_28_learned_dep_vs_others": paired}
    (PKG / "REVISION_AND_RETENTION_RESULTS.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    gate = {
        "phase": "phase3",
        "proceed_to_phase4": True,
        "learned_dep_adapt_mse": round(overall["LEARNED_DEP_REVISION"]["adapt_all_mse"], 5),
        "learned_dep_retain_mse": round(overall["LEARNED_DEP_REVISION"]["retain_invariant_mse"], 5),
        "learned_dep_func_drift": round(overall["LEARNED_DEP_REVISION"]["functional_output_drift_sq"], 6),
        "replay_nn_retain_mse": round(overall["EXPERIENCE_REPLAY_NN"]["retain_invariant_mse"], 5),
        "full_nn_retain_mse": round(overall["FULL_NN_RETRAIN"]["retain_invariant_mse"], 5),
        "law_return_restored_rate": round(by_fam["P3_LAW_RETURN"]["LEARNED_DEP_REVISION"]["version_restored_on_return"], 3),
    }
    (PKG / "evidence" / "PHASE3_GATE_RECEIPT.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    return res


def analyze_phase4(proto: Dict[str, Any], rng: np.random.Generator, csv_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pdir = EVID_DIR / "phase4"
    if not (pdir / "COMPLETE.json").exists():
        return {"status": "NOT_TESTED"}
    cfg = proto["phases"]["phase4"]
    by_fam = {}
    all_ws = []
    for fam, seeds in cfg["families"].items():
        ws = [read_json(pdir / f"{fam}_{s}.json") for s in seeds]
        all_ws.extend(ws)
        by_fam[fam] = {}
        for arm in cfg["arms"]:
            recs = [w["arms"][arm] for w in ws]
            by_fam[fam][arm] = {
                k: (float(np.mean([r[k] for r in recs])) if all(r.get(k) is not None for r in recs) else None)
                for k in (
                    "pre_mse_all", "post_mse_all", "post_mse_ident", "post_mse_covered",
                    "mse_reduction_by_inquiry", "epi_reduction_by_inquiry",
                    "hold_rate_unident", "hold_rate_ident", "pi90_coverage_ident",
                    "risk_coverage_auc", "mean_ale_unident", "mean_ale_ident", "cpu_s", "params"
                )
            }
            for w in ws:
                csv_rows.append({"phase": "phase4", "family": fam, "seed": w["seed"], "arm": arm, **w["arms"][arm]})

    p4_unid = by_fam["P4_UNIDENT_HIDDEN"]
    p4_int = by_fam["P4_INTERVENTION_IDENT"]
    paired_all = {}
    for arm in cfg["arms"]:
        if arm != "ACC_UNCERTAINTY_FULL":
            paired_all[arm] = {
                "post_mse_ident": pair_stats([w["arms"]["ACC_UNCERTAINTY_FULL"]["post_mse_ident"] for w in all_ws], [w["arms"][arm]["post_mse_ident"] for w in all_ws], rng),
                "risk_coverage_auc": pair_stats([w["arms"]["ACC_UNCERTAINTY_FULL"]["risk_coverage_auc"] for w in all_ws], [w["arms"][arm]["risk_coverage_auc"] for w in all_ws], rng),
            }
    res = {"status": "COMPLETE", "n_worlds": len(all_ws), "by_family": by_fam, "paired_20_acc_vs_others": paired_all}
    (PKG / "UNCERTAINTY_CALIBRATION_RESULTS.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    gate = {
        "phase": "phase4",
        "proceed_to_phase5": True,
        "unident_hold_rate_acc": round(p4_unid["ACC_UNCERTAINTY_FULL"]["hold_rate_unident"], 4),
        "ident_overhold_rate_acc": round(p4_unid["ACC_UNCERTAINTY_FULL"]["hold_rate_ident"], 4),
        "unident_hold_rate_h010_dist": round(p4_unid["DISTANCE_HOLD_H010"]["hold_rate_unident"], 4),
        "targets_met_70_15": bool(
            p4_unid["ACC_UNCERTAINTY_FULL"]["hold_rate_unident"] >= 0.70
            and p4_unid["ACC_UNCERTAINTY_FULL"]["hold_rate_ident"] <= 0.15
        ),
        "interv_post_mse_acc": round(p4_int["ACC_UNCERTAINTY_FULL"]["post_mse_ident"], 4),
        "interv_post_mse_random": round(p4_int["RANDOM_INQUIRY"]["post_mse_ident"], 4),
    }
    (PKG / "evidence" / "PHASE4_GATE_RECEIPT.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    return res


def analyze_phase5(proto: Dict[str, Any], rng: np.random.Generator, csv_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pdir = EVID_DIR / "phase5"
    if not (pdir / "COMPLETE.json").exists():
        return {"status": "NOT_TESTED"}
    cfg = proto["phases"]["phase5"]
    by_fam, paired = {}, {}
    tot_replan_chg, tot_post_obs = 0, 0
    for fam, seeds in cfg["families"].items():
        ws = [read_json(pdir / f"{fam}_{s}.json") for s in seeds]
        by_fam[fam] = {}
        paired[fam] = {}
        for arm in cfg["arms"]:
            recs = [w["arms"][arm] for w in ws]
            tot_replan_chg += sum(int(r["replan_changes"]) for r in recs)
            tot_post_obs += sum(int(r["post_obs_steps"]) for r in recs)
            by_fam[fam][arm] = {
                k: float(np.mean([r[k] for r in recs]))
                for k in (
                    "pred_mse", "y0_mse", "trans_mse", "goal_success", "goal_cost",
                    "clairvoyant_regret", "info_feasible_regret", "clairvoyant_success",
                    "info_feasible_success", "cpu_s", "params"
                )
            }
            if recs[0].get("error_decomp"):
                by_fam[fam][arm]["cost_true_pred_model_trans"] = float(np.mean([r["error_decomp"]["cost_with_true_pred_model_trans"] for r in recs]))
                by_fam[fam][arm]["cost_model_pred_true_trans"] = float(np.mean([r["error_decomp"]["cost_with_model_pred_true_trans"] for r in recs]))
            for w in ws:
                csv_rows.append({"phase": "phase5", "family": fam, "seed": w["seed"], "arm": arm, **{k: v for k, v in w["arms"][arm].items() if not isinstance(v, dict)}})
            if arm != "PARTIAL_MODULE_SHARE":
                paired[fam][arm] = {
                    "goal_cost": pair_stats([w["arms"]["PARTIAL_MODULE_SHARE"]["goal_cost"] for w in ws], [w["arms"][arm]["goal_cost"] for w in ws], rng),
                    "goal_success": pair_stats([w["arms"]["PARTIAL_MODULE_SHARE"]["goal_success"] for w in ws], [w["arms"][arm]["goal_success"] for w in ws], rng),
                    "pred_mse": pair_stats([w["arms"]["PARTIAL_MODULE_SHARE"]["pred_mse"] for w in ws], [w["arms"][arm]["pred_mse"] for w in ws], rng),
                    "trans_mse": pair_stats([w["arms"]["PARTIAL_MODULE_SHARE"]["trans_mse"] for w in ws], [w["arms"][arm]["trans_mse"] for w in ws], rng),
                }
    res = {
        "status": "COMPLETE",
        "by_family": by_fam,
        "paired_partial_share_vs_others": paired,
        "closed_loop_replanning": {
            "total_post_obs_steps": tot_post_obs,
            "total_action_changes_after_obs": tot_replan_chg,
            "replan_change_rate": round(tot_replan_chg / max(1, tot_post_obs), 4),
        },
    }
    (PKG / "PLANNING_SHARED_REP_RESULTS.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    gate = {
        "phase": "phase5",
        "complete": True,
        "replan_change_rate": res["closed_loop_replanning"]["replan_change_rate"],
        "shared_dyn_partial_cost": round(by_fam["P5_SHARED_DYNAMICS"]["PARTIAL_MODULE_SHARE"]["goal_cost"], 4),
        "shared_dyn_indep_cost": round(by_fam["P5_SHARED_DYNAMICS"]["INDEPENDENT_PRED_TRANS"]["goal_cost"], 4),
        "conflict_dyn_partial_cost": round(by_fam["P5_CONFLICT_DYNAMICS"]["PARTIAL_MODULE_SHARE"]["goal_cost"], 4),
        "conflict_dyn_shared_cost": round(by_fam["P5_CONFLICT_DYNAMICS"]["SHARED_PRED_TRANS"]["goal_cost"], 4),
    }
    (PKG / "evidence" / "PHASE5_GATE_RECEIPT.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="+", default=["phase1", "phase2", "phase3", "phase4", "phase5"])
    args = ap.parse_args()
    proto = read_json(PKG / "H011_PROTOCOL.json")
    rng = np.random.default_rng(11011)
    csv_rows: List[Dict[str, Any]] = []

    if "phase1" in args.phases:
        r1 = analyze_phase1(proto, rng, csv_rows)
        print("PHASE1:", json.dumps(r1.get("gate", r1), indent=2))
    if "phase2" in args.phases:
        r2 = analyze_phase2(proto, rng, csv_rows)
        print("PHASE2:", r2.get("status"))
    if "phase3" in args.phases:
        r3 = analyze_phase3(proto, rng, csv_rows)
        print("PHASE3:", r3.get("status"))
    if "phase4" in args.phases:
        r4 = analyze_phase4(proto, rng, csv_rows)
        print("PHASE4:", r4.get("status"))
    if "phase5" in args.phases:
        r5 = analyze_phase5(proto, rng, csv_rows)
        print("PHASE5:", r5.get("status"))

    if csv_rows:
        fields = list(dict.fromkeys(k for r in csv_rows for k in r))
        with (PKG / "WORLD_METRICS.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(csv_rows)
        print(f"Wrote WORLD_METRICS.csv ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
