"""Sealed evaluator for H-B-INQUIRY-008: Shared Sealed Holdout Panel, Semantic Equivalence,
6-Criteria Novel Representation Audit, and GROW-ABLATE Causal Interventions.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import psutil

from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new
from .representation import eval_tree_dict
from .world import RepresentationWorld, int_to_bits

EPS = 1e-6


def cell_metrics(p_pred, cell):
    p = min(max(float(p_pred), EPS), 1.0 - EPS)
    y_bar = cell["ones"] / float(cell["draws"])
    b = y_bar * (1.0 - p) ** 2 + (1.0 - y_bar) * (p ** 2)
    ll = -(y_bar * math.log(p) + (1.0 - y_bar) * math.log(1.0 - p))
    exb = (p - cell["truth"]) ** 2
    return b, ll, exb


def score_shared_sealed_and_secondary(forecasts, full_panel, sealed_contexts, seen_live_set, disc_actions, sem_cfg):
    """Primary metric: SHARED SEALED HOLDOUT PANEL (16 contexts x 4 actions = 64 cells), identical across all arms.
    Secondary metric: per-policy unvisited live cells (explicitly labeled secondary).
    """
    n_ctx = len(full_panel)
    n_act = len(full_panel[0])
    sealed_set = set(sealed_contexts)
    disc_set = set(disc_actions)

    def _agg(pairs):
        if not pairs:
            return {"brier": None, "log_loss": None, "excess_brier": None, "n_cells": 0}
        sb = sll = sexb = 0.0
        for c, a in pairs:
            b, ll, exb = cell_metrics(forecasts[c][a], full_panel[c][a])
            sb += b; sll += ll; sexb += exb
        n = len(pairs)
        return {"brier": sb / n, "log_loss": sll / n, "excess_brier": sexb / n, "n_cells": n}

    sealed_pairs = [(c, a) for c in sealed_contexts for a in range(n_act)]
    sealed_disc_pairs = [(c, a) for c in sealed_contexts for a in disc_actions]
    live_unseen_pairs = [
        (c, a) for c in range(n_ctx) if c not in sealed_set for a in range(n_act) if (c, a) not in seen_live_set
    ]
    all_pairs = [(c, a) for c in range(n_ctx) for a in range(n_act)]

    # Semantic equivalence per discoverable action (syntax-independent!)
    agree_min = float(sem_cfg["holdout_decision_agreement_min"])
    exb_max = float(sem_cfg["holdout_excess_brier_max"])
    sens_thr = float(sem_cfg["sensor_sensitivity_threshold"])
    k = int(round(math.log2(n_ctx)))

    sem_equiv_count = 0
    sem_sensor_match_count = 0
    per_action_sem = {}
    for a in disc_actions:
        agree = 0
        exb_sum = 0.0
        for c in sealed_contexts:
            p_hat = float(forecasts[c][a])
            p_true = float(full_panel[c][a]["truth"])
            if (p_hat >= 0.5) == (p_true >= 0.5):
                agree += 1
            exb_sum += (p_hat - p_true) ** 2
        agree_rate = agree / float(len(sealed_contexts))
        exb_mean = exb_sum / float(len(sealed_contexts))
        is_sem_equiv = (agree_rate >= agree_min) and (exb_mean <= exb_max)
        if is_sem_equiv:
            sem_equiv_count += 1

        # Effective semantic sensor support (function sensitivity across all 64 contexts)
        pred_deps = []
        true_deps = []
        for s in range(k):
            bm = 1 << (k - 1 - s)
            md_p = max(abs(float(forecasts[c][a]) - float(forecasts[c ^ bm][a])) for c in range(n_ctx))
            md_t = max(abs(float(full_panel[c][a]["truth"]) - float(full_panel[c ^ bm][a]["truth"])) for c in range(n_ctx))
            if md_p >= sens_thr:
                pred_deps.append(s)
            if md_t >= sens_thr:
                true_deps.append(s)
        sensor_match = (pred_deps == true_deps)
        if sensor_match:
            sem_sensor_match_count += 1
        per_action_sem[str(a)] = {
            "sealed_decision_agreement": agree_rate,
            "sealed_excess_brier": exb_mean,
            "semantically_equivalent": is_sem_equiv,
            "pred_semantic_sensors": pred_deps,
            "true_semantic_sensors": true_deps,
            "semantic_sensor_exact_match": sensor_match,
        }

    return {
        "shared_sealed_holdout": _agg(sealed_pairs),
        "shared_sealed_discoverable": _agg(sealed_disc_pairs),
        "secondary_unvisited_live": _agg(live_unseen_pairs),
        "all_cells": _agg(all_pairs),
        "semantic_equivalent_actions": sem_equiv_count,
        "semantic_sensor_matches": sem_sensor_match_count,
        "discoverable_actions_count": len(disc_actions),
        "semantic_equivalence_rate": (sem_equiv_count / len(disc_actions)) if disc_actions else None,
        "semantic_sensor_match_rate": (sem_sensor_match_count / len(disc_actions)) if disc_actions else None,
        "per_action_semantic": per_action_sem,
    }


def audit_growth_6_criteria_and_ablations(growth_export, full_panel, sealed_contexts, disc_actions, sem_cfg, world_family):
    """Audit Section 7's 6 strict criteria for every retained structure + execute GROW-ABLATE
    causal interventions (ABLATE_ALL_GROWN, ABLATE_REUSE_ONLY, and single-node ablations).
    """
    trees = growth_export["trees"]
    concepts = growth_export["concepts"]
    genealogy = growth_export["genealogy"]
    n_act = len(trees)
    n_ctx = len(full_panel)
    k = int(round(math.log2(n_ctx)))
    ctx_bits = np.array([int_to_bits(c, k) for c in range(n_ctx)], dtype=np.int32)
    ctables = {int(cid): np.array(m["table"], dtype=np.int32) for cid, m in concepts.items()}

    def _eval_sealed_action(tree_dict, action, **ablate_kw):
        preds = eval_tree_dict(tree_dict, ctx_bits, ctables, **ablate_kw)
        sb = sexb = 0.0
        for c in sealed_contexts:
            b, _, exb = cell_metrics(preds[c], full_panel[c][action])
            sb += b; sexb += exb
        n = len(sealed_contexts)
        return sb / n, sexb / n

    def _eval_sealed_all(**ablate_kw):
        sb = sll = sexb = 0.0
        n = 0
        for a in range(n_act):
            preds = eval_tree_dict(trees[a], ctx_bits, ctables, **ablate_kw)
            for c in sealed_contexts:
                b, ll, exb = cell_metrics(preds[c], full_panel[c][a])
                sb += b; sll += ll; sexb += exb; n += 1
        return {"brier": sb / n, "log_loss": sll / n, "excess_brier": sexb / n}

    base_sealed = _eval_sealed_all()
    ablate_all = _eval_sealed_all(ablate_all=True)
    ablate_reuse = _eval_sealed_all(ablate_reuse=True)

    # Index proposal genealogy by proposal_id
    prop_events = {g["proposal_id"]: g for g in genealogy if g["event"] == "CANDIDATE_PROPOSED"}
    ret_events = {g["proposal_id"]: g for g in genealogy if g["event"] == "STRUCTURE_RETAINED"}

    # Walk all retained internal nodes across actions and test all 6 criteria of Section 7
    simplicity_tol = float(sem_cfg["simplicity_tolerance_brier"])
    ablate_min = float(sem_cfg["ablation_degradation_min_brier"])
    disc_set = set(disc_actions)

    node_audits = []
    verified_6criteria_count = 0
    false_structure_approvals = 0
    non_minimal_nodes = 0
    reused_verified_count = 0

    def _walk_internal(node, action):
        if node["is_leaf"]:
            return []
        return [node] + _walk_internal(node["left"], action) + _walk_internal(node["right"], action)

    for a in range(n_act):
        base_a_b, base_a_exb = _eval_sealed_action(trees[a], a)
        const_a_b, const_a_exb = _eval_sealed_action(trees[a], a, ablate_all=True)
        internals = _walk_internal(trees[a], a)
        for nd in internals:
            nid = nd["node_id"]
            pid = nd.get("proposal_id")
            abl_b, abl_exb = _eval_sealed_action(trees[a], a, ablate_node_id=nid)
            delta_b = abl_b - base_a_b
            delta_exb = abl_exb - base_a_exb

            c1_absent_init = (nd.get("origin") != "COLD_START_CONST")
            c2_cause_traced = (pid in prop_events and prop_events[pid].get("trigger_cause") is not None)
            c3_competing_logged = (pid in prop_events and prop_events[pid].get("mean_competing_abs_gap") is not None)
            c4_holdout_improved = (base_a_b < const_a_b - 1e-6) and (delta_b > 0.0)
            c5_ablation_degrades = (delta_b >= ablate_min)
            # Simplicity check: collapsing this single node must NOT achieve within simplicity_tol of full tree
            c6_minimal = (delta_b > simplicity_tol)

            passes_all_6 = c1_absent_init and c2_cause_traced and c3_competing_logged and c4_holdout_improved and c5_ablation_degrades and c6_minimal
            if passes_all_6:
                verified_6criteria_count += 1
                if nd.get("is_reused_feature"):
                    reused_verified_count += 1
            if not c6_minimal:
                non_minimal_nodes += 1
            # False structure approval: retained split on iid_null OR on non-discoverable action OR harming/not helping sealed holdout
            is_false = (world_family == "iid_null") or (a not in disc_set) or (delta_exb <= -0.002)
            if is_false:
                false_structure_approvals += 1

            node_audits.append({
                "action": a,
                "node_id": nid,
                "proposal_id": pid,
                "feature": nd.get("feature"),
                "is_reused_feature": bool(nd.get("is_reused_feature", False)),
                "origin": nd.get("origin"),
                "ablation_delta_sealed_brier": delta_b,
                "ablation_delta_sealed_exb": delta_exb,
                "passes_all_6_criteria": passes_all_6,
                "is_false_approval": is_false,
                "is_minimal": c6_minimal,
            })

    return {
        "base_sealed": base_sealed,
        "ablate_all_grown": {
            **ablate_all,
            "degradation_brier": ablate_all["brier"] - base_sealed["brier"],
            "degradation_exb": ablate_all["excess_brier"] - base_sealed["excess_brier"],
        },
        "ablate_reuse_only": {
            **ablate_reuse,
            "degradation_brier": ablate_reuse["brier"] - base_sealed["brier"],
            "degradation_exb": ablate_reuse["excess_brier"] - base_sealed["excess_brier"],
        },
        "total_retained_internal_nodes": len(node_audits),
        "verified_6criteria_nodes": verified_6criteria_count,
        "reused_verified_6criteria_nodes": reused_verified_count,
        "non_minimal_nodes": non_minimal_nodes,
        "false_structure_approvals": false_structure_approvals,
        "proposals_logged": len(prop_events),
        "retentions_logged": len(ret_events),
        "rejections_logged": sum(1 for g in genealogy if g["event"] == "CANDIDATE_REJECTED"),
        "prunes_logged": sum(1 for g in genealogy if g["event"] == "STRUCTURE_PRUNED_ON_CONTRADICTION"),
        "concepts_registered": len(concepts),
        "node_audits": node_audits,
    }


def efficiency_class(brier_gain, delta_actions, tol=0.005):
    if brier_gain > tol:
        return "IMPROVED_AT_SAME_OR_LOWER_COST" if delta_actions <= 0 else "IMPROVED_AT_HIGHER_COST"
    if brier_gain < -tol:
        return "DEGRADED_WITH_COST_SAVING" if delta_actions < 0 else "DEGRADED_WITHOUT_COST_SAVING"
    return "SAME_ACCURACY_AT_LOWER_COST" if delta_actions < 0 else "SAME_ACCURACY_AT_SAME_OR_HIGHER_COST"


def evaluate_run(run_dir, stream_prefix="di8"):
    t0 = time.perf_counter()
    proc = psutil.Process()
    c0 = proc.cpu_times()

    out_dir = Path(run_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    collection = json.loads((out_dir / "collection.json").read_text(encoding="utf-8"))
    contract = manifest["contract"]
    arms = contract["online_arms"]
    sem_cfg = contract["semantic_equivalence"]
    eq_tol = float(contract["efficiency"]["equal_brier_tolerance"])

    worlds_map = {}
    full_panels = {}
    for wmeta in manifest["worlds"]:
        w = RepresentationWorld.generate(wmeta["family"], wmeta["ident"], contract["world_spec"])
        assert list(w.sealed_contexts) == wmeta["sealed_contexts"], "sealed holdout mismatch!"
        worlds_map[w.ident] = w
        full_panels[w.ident] = w.full_holdout_panel(draws=int(contract["holdout_draws"]), prefix=stream_prefix)

    per_world = {}
    for w_ident, world in worlds_map.items():
        per_world[w_ident] = {}
        panel = full_panels[w_ident]
        disc_actions = world.discoverable_actions()
        sealed_set = world.sealed_set

        for arm in arms:
            tag = f"{w_ident}.{arm}"
            jpath = out_dir / f"{tag}.jsonl"
            rpath = out_dir / f"{tag}.resource.json"
            records = list(verified_records(jpath))
            res = json.loads(rpath.read_text(encoding="utf-8"))
            if sha256(jpath.read_bytes()).hexdigest() != collection["journal_sha"][tag]:
                raise ValueError(f"journal sha mismatch for {tag}")

            seen_live = set()
            sealed_leaks = 0
            cp_readouts = {}
            final_ro = None
            finish_sum = None
            origin_counts = Counter()

            for rec in records:
                k = rec["kind"]
                b = rec["payload"]
                if k == "design_lock":
                    origin_counts[b.get("origin", "UNKNOWN")] += 1
                elif k == "prediction_lock":
                    c_idx = int(b["realized_idx"])
                    a_idx = int(b["action"])
                    if not b.get("sealed_blocked"):
                        if c_idx in sealed_set:
                            sealed_leaks += 1
                        seen_live.add((c_idx, a_idx))
                elif k == "probe_observation":
                    if b.get("status") == "OBSERVED" and b.get("bit") is None:
                        raise ValueError("missing observed bit")
                elif k == "checkpoint_readout":
                    cp_readouts[str(b["checkpoint_actions"])] = (b, set(seen_live))
                elif k == "final_readout":
                    final_ro = b
                elif k == "finish_summary":
                    finish_sum = b

            if sealed_leaks > 0:
                raise AssertionError(f"CRITICAL: sealed holdout leakage detected in {tag}!")

            final_scores = score_shared_sealed_and_secondary(
                final_ro["forecasts"], panel, world.sealed_contexts, seen_live, disc_actions, sem_cfg
            )
            cp_scores = {}
            for cp_k, (ro, seen_cp) in cp_readouts.items():
                sc = score_shared_sealed_and_secondary(
                    ro["forecasts"], panel, world.sealed_contexts, seen_cp, disc_actions, sem_cfg
                )
                cp_scores[cp_k] = {
                    "used_actions": ro["used_actions"],
                    "sealed_brier": sc["shared_sealed_holdout"]["brier"],
                    "sealed_log_loss": sc["shared_sealed_holdout"]["log_loss"],
                    "sealed_excess_brier": sc["shared_sealed_holdout"]["excess_brier"],
                }

            growth_audit = None
            if "growth_export" in finish_sum:
                growth_audit = audit_growth_6_criteria_and_ablations(
                    finish_sum["growth_export"], panel, world.sealed_contexts, disc_actions, sem_cfg, world.family
                )

            per_world[w_ident][arm] = {
                "world": w_ident,
                "family": world.family,
                "arm": arm,
                "sealed_leaks": sealed_leaks,
                "sealed_holdout_attempts": res["sealed_holdout_attempts"],
                "seen_live_unique_cells": len(seen_live),
                "final_scores": final_scores,
                "checkpoint_scores": cp_scores,
                "growth_audit": growth_audit,
                "access": {
                    "target_attempts": res["target_attempts"],
                    "target_hits": res["target_hits"],
                    "target_hit_rate": (res["target_hits"] / res["target_attempts"]) if res["target_attempts"] > 0 else None,
                    "mean_target_hamming": (res["target_hamming_sum"] / res["target_attempts"]) if res["target_attempts"] > 0 else None,
                },
                "origins": dict(origin_counts),
                "resources": {
                    "used_total_actions": res["used_total_actions"],
                    "unused_actions": res["unused_actions"],
                    "used_probe_actions": res["used_probe_actions"],
                    "used_setup_actions": res["used_setup_actions"],
                    "questions_asked": res["questions_asked"],
                    "promotions_count": res["promotions_count"],
                    "worker_cpu_seconds": res["worker_cpu_seconds"],
                    "worker_peak_rss_bytes": res["worker_peak_rss_bytes"],
                    "storage": res["final_storage"],
                },
            }

    def summarize(rows):
        n = len(rows)
        def avg(vals):
            cl = [v for v in vals if v is not None]
            return (sum(cl) / len(cl)) if cl else None

        sem_eq_ok = sum(r["final_scores"]["semantic_equivalent_actions"] for r in rows)
        sem_sen_ok = sum(r["final_scores"]["semantic_sensor_matches"] for r in rows)
        disc_tot = sum(r["final_scores"]["discoverable_actions_count"] for r in rows)
        out = {
            "n_worlds": n,
            "sealed_brier": avg([r["final_scores"]["shared_sealed_holdout"]["brier"] for r in rows]),
            "sealed_log_loss": avg([r["final_scores"]["shared_sealed_holdout"]["log_loss"] for r in rows]),
            "sealed_excess_brier": avg([r["final_scores"]["shared_sealed_holdout"]["excess_brier"] for r in rows]),
            "sealed_disc_brier": avg([r["final_scores"]["shared_sealed_discoverable"]["brier"] for r in rows]),
            "secondary_unvisited_live_brier": avg([r["final_scores"]["secondary_unvisited_live"]["brier"] for r in rows]),
            "all_brier": avg([r["final_scores"]["all_cells"]["brier"] for r in rows]),
            "semantic_equivalent_actions": sem_eq_ok,
            "semantic_sensor_matches": sem_sen_ok,
            "discoverable_actions_total": disc_tot,
            "semantic_equivalence_rate": (sem_eq_ok / disc_tot) if disc_tot > 0 else None,
            "semantic_sensor_match_rate": (sem_sen_ok / disc_tot) if disc_tot > 0 else None,
            "mean_used_actions": sum(r["resources"]["used_total_actions"] for r in rows) / n,
            "total_used_actions": sum(r["resources"]["used_total_actions"] for r in rows),
            "mean_probes": sum(r["resources"]["used_probe_actions"] for r in rows) / n,
            "sealed_holdout_attempts_total": sum(r["sealed_holdout_attempts"] for r in rows),
            "questions_asked_total": sum(r["resources"]["questions_asked"] for r in rows),
            "total_worker_cpu_seconds": sum(r["resources"]["worker_cpu_seconds"] for r in rows),
            "max_worker_rss_bytes": max(r["resources"]["worker_peak_rss_bytes"] for r in rows),
            "total_candidate_evaluations": sum(r["resources"]["storage"].get("candidate_evaluations", 0) for r in rows),
            "mean_internal_splits": sum(r["resources"]["storage"].get("total_internal_splits", 0) for r in rows) / n,
            "mean_table_or_nodes": sum(
                r["resources"]["storage"].get("total_nodes", r["resources"]["storage"].get("table_entries_used", 0))
                for r in rows
            ) / n,
        }
        ga_rows = [r["growth_audit"] for r in rows if r["growth_audit"] is not None]
        if ga_rows:
            out["growth_summary"] = {
                "proposals_total": sum(g["proposals_logged"] for g in ga_rows),
                "retentions_total": sum(g["retentions_logged"] for g in ga_rows),
                "rejections_total": sum(g["rejections_logged"] for g in ga_rows),
                "prunes_total": sum(g["prunes_logged"] for g in ga_rows),
                "concepts_registered_total": sum(g["concepts_registered"] for g in ga_rows),
                "retained_internal_nodes_total": sum(g["total_retained_internal_nodes"] for g in ga_rows),
                "verified_6criteria_nodes_total": sum(g["verified_6criteria_nodes"] for g in ga_rows),
                "reused_verified_6criteria_nodes_total": sum(g["reused_verified_6criteria_nodes"] for g in ga_rows),
                "non_minimal_nodes_total": sum(g["non_minimal_nodes"] for g in ga_rows),
                "false_structure_approvals_total": sum(g["false_structure_approvals"] for g in ga_rows),
                "mean_ablate_all_degradation": sum(g["ablate_all_grown"]["degradation_brier"] for g in ga_rows) / len(ga_rows),
                "mean_ablate_reuse_degradation": sum(g["ablate_reuse_only"]["degradation_brier"] for g in ga_rows) / len(ga_rows),
            }
        return out

    agg_overall = {arm: summarize([per_world[w][arm] for w in worlds_map]) for arm in arms}
    agg_by_family = {
        fam: {arm: summarize([per_world[w][arm] for w, obj in worlds_map.items() if obj.family == fam]) for arm in arms}
        for fam in contract["families"]
    }
    non_low_fams = set(contract["efficiency"]["non_low_order_structured_families"])
    agg_non_low = {
        arm: summarize([per_world[w][arm] for w, obj in worlds_map.items() if obj.family in non_low_fams])
        for arm in arms
    }

    # Paired contrasts on SHARED SEALED HOLDOUT PANEL (identical 64 cells across all arms!)
    contrast_specs = [
        ("grow_a_vs_fix_a", "GROW-A", "FIX-A"),
        ("grow_a_vs_fix_big", "GROW-A", "FIX-BIG-A"),
        ("grow_a_vs_tree_a", "GROW-A", "TREE-A"),
        ("grow_a_vs_rand_grow", "GROW-A", "RAND-GROW"),
        ("grow_q_vs_grow_a", "GROW-Q", "GROW-A"),
        ("grow_q_vs_fix_big", "GROW-Q", "FIX-BIG-A"),
        ("grow_q_vs_tree_a", "GROW-Q", "TREE-A"),
        ("grow_a_vs_grow_r", "GROW-A", "GROW-R"),
        ("grow_q_vs_grow_r", "GROW-Q", "GROW-R"),
    ]
    paired = []
    for w_ident, world in worlds_map.items():
        for cname, t_arm, c_arm in contrast_specs:
            tr = per_world[w_ident][t_arm]
            cr = per_world[w_ident][c_arm]
            gain_b = cr["final_scores"]["shared_sealed_holdout"]["brier"] - tr["final_scores"]["shared_sealed_holdout"]["brier"]
            gain_ll = cr["final_scores"]["shared_sealed_holdout"]["log_loss"] - tr["final_scores"]["shared_sealed_holdout"]["log_loss"]
            d_act = tr["resources"]["used_total_actions"] - cr["resources"]["used_total_actions"]
            d_cpu = tr["resources"]["worker_cpu_seconds"] - cr["resources"]["worker_cpu_seconds"]
            paired.append({
                "contrast": cname,
                "treatment": t_arm,
                "control": c_arm,
                "world": w_ident,
                "family": world.family,
                "gain_sealed_brier": gain_b,
                "gain_sealed_log_loss": gain_ll,
                "delta_actions": d_act,
                "delta_cpu": d_cpu,
                "efficiency_class": efficiency_class(gain_b, d_act, tol=eq_tol),
            })

    c1 = proc.cpu_times()
    eval_obj = {
        "status": "DEV_TESTED",
        "hypothesis": contract["hypothesis"],
        "world_count": len(worlds_map),
        "online_policy_executions": len(worlds_map) * len(arms),
        "sealed_holdout_leakage_count": 0,
        "aggregate_overall": agg_overall,
        "aggregate_non_low_order_structured": agg_non_low,
        "aggregate_by_family": agg_by_family,
        "paired_contrasts": paired,
        "worlds": per_world,
        "evaluator_cpu_seconds": (c1.user - c0.user) + (c1.system - c0.system),
        "evaluator_wall_seconds": time.perf_counter() - t0,
        "evaluator_peak_rss_bytes": getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss),
    }
    write_new(out_dir / "evaluation.json", eval_obj)
    return eval_obj


if __name__ == "__main__":
    ev = evaluate_run(sys.argv[1])
    print("Evaluation complete:", ev["status"], "leaks:", ev["sealed_holdout_leakage_count"])
