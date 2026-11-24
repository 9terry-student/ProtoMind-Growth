"""Sealed evaluator for H-B-INQUIRY-009:
- Separate evaluation of Model-Average vs Consolidated-Only predictions on the shared sealed 64-cell holdout panel
- Strict separation of independent proposals, independent consolidations, final internal nodes,
  independent verified concepts, stale concepts after retirement, true-relation approval rate,
  false proposal approval rate, and wrong concept registrations
- Three-way causal ablations (ablate_provisional, ablate_consolidated, ablate_reuse)
  + Equal-Experience Simpler Retrain Control (best depth-1 tree retrained on exact action experience)
- Full serialized byte footprint + CPU + peak RSS + candidate evals + sealed-block wasted actions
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

from inquiry_008.evaluate import cell_metrics, efficiency_class, score_shared_sealed_and_secondary
from inquiry_008.representation import _split_ll_gain, eval_tree_dict
from inquiry_008.world import RepresentationWorld, int_to_bits
from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new

EPS = 1e-6


def _fit_simpler_depth1_retrain(obs_list, ctx_bits, alpha=0.5):
    """Equal-experience simpler retrain control (Section 8): fits the best single depth-1 raw-sensor
    split (or constant if no positive LL gain) on the EXACT same experience observed by the action.
    """
    n_ctx, k = ctx_bits.shape
    if not obs_list:
        return np.full(n_ctx, 0.5, dtype=np.float64)
    ctxs = np.array([x[0] for x in obs_list], dtype=np.int32)
    ys = np.array([x[1] for x in obs_list], dtype=np.int32)
    n_all = len(ys)
    o_all = int(np.sum(ys))
    p_const = (o_all + alpha) / (n_all + 2.0 * alpha)
    best_s = None
    best_g = 0.0
    for s in range(k):
        g = _split_ll_gain(ctx_bits[ctxs, s], ys, alpha=alpha)
        if g > best_g:
            best_g = g
            best_s = s
    if best_s is None:
        return np.full(n_ctx, p_const, dtype=np.float64)
    v = ctx_bits[ctxs, best_s]
    m0 = v == 0; m1 = v == 1
    p0 = (int(np.sum(ys[m0])) + alpha) / (int(np.sum(m0)) + 2.0 * alpha)
    p1 = (int(np.sum(ys[m1])) + alpha) / (int(np.sum(m1)) + 2.0 * alpha)
    return np.where(ctx_bits[:, best_s] == 1, p1, p0)


def audit_provisional_and_consolidated(growth_export, final_ro, full_panel, sealed_contexts, disc_actions, world_family):
    """Comprehensive Section 8 & 9 audit separating independent proposals, consolidated proposals,
    nodes, independent concepts, stale concepts, false approvals, wrong concept registrations,
    3-way ablations (provisional / consolidated / reuse), and equal-experience depth-1 retrain control.
    """
    trees = growth_export["trees"]
    concepts = growth_export["concepts"]
    genealogy = growth_export["genealogy"]
    all_obs = growth_export["all_obs_by_action"]
    n_act = len(trees)
    n_ctx = len(full_panel)
    k = int(round(math.log2(n_ctx)))
    ctx_bits = np.array([int_to_bits(c, k) for c in range(n_ctx)], dtype=np.int32)
    ctables = {int(cid): np.array(m["table"], dtype=np.int32) for cid, m in concepts.items()}
    disc_set = set(disc_actions)

    def _sealed_brier_grid(grid):
        sb = sll = sexb = 0.0
        n = 0
        for c in sealed_contexts:
            for a in range(n_act):
                b, ll, exb = cell_metrics(grid[c][a], full_panel[c][a])
                sb += b; sll += ll; sexb += exb; n += 1
        return {"brier": sb / n, "log_loss": sll / n, "excess_brier": sexb / n}

    def _sealed_action_metrics(preds_vec, action):
        sb = sexb = 0.0
        for c in sealed_contexts:
            b, _, exb = cell_metrics(preds_vec[c], full_panel[c][action])
            sb += b; sexb += exb
        n = len(sealed_contexts)
        return sb / n, sexb / n

    # 1. Model-average vs Consolidated-Only vs Ablate-Consolidated vs Ablate-Reuse vs Simpler-Depth1-Retrain
    soft_grid = final_ro.get("soft_forecasts", final_ro["forecasts"])
    cons_grid = final_ro.get("consolidated_forecasts", final_ro["forecasts"])
    active_grid = final_ro["forecasts"]

    sc_active = _sealed_brier_grid(active_grid)
    sc_soft = _sealed_brier_grid(soft_grid)
    sc_cons = _sealed_brier_grid(cons_grid)

    g_no_cons = np.stack([eval_tree_dict(trees[a], ctx_bits, ctables, ablate_all=True) for a in range(n_act)], axis=1).tolist()
    g_no_reuse = np.stack([eval_tree_dict(trees[a], ctx_bits, ctables, ablate_reuse=True) for a in range(n_act)], axis=1).tolist()
    g_retrain_d1 = np.stack([_fit_simpler_depth1_retrain(all_obs[a], ctx_bits) for a in range(n_act)], axis=1).tolist()

    sc_no_cons = _sealed_brier_grid(g_no_cons)
    sc_no_reuse = _sealed_brier_grid(g_no_reuse)
    sc_retrain_d1 = _sealed_brier_grid(g_retrain_d1)

    # 2. Audit every INDEPENDENT CONSOLIDATED PROPOSAL (counted ONCE per proposal_id, NOT per tree node!)
    cons_events = [g for g in genealogy if g["event"] == "CONSOLIDATED"]
    prop_events = [g for g in genealogy if g["event"] == "PROVISIONAL_CREATED"]
    rej_events = [g for g in genealogy if g["event"] == "REJECTED"]
    ret_events = [g for g in genealogy if g["event"] == "RETIRED"]

    # Map proposal_id -> root node_id in final tree (if not later retired)
    def _find_nodes_by_pid(node, pid):
        if node["is_leaf"]:
            return []
        hits = [node["node_id"]] if node.get("proposal_id") == pid else []
        return hits + _find_nodes_by_pid(node["left"], pid) + _find_nodes_by_pid(node["right"], pid)

    false_proposal_approvals = 0
    valid_proposal_approvals = 0
    true_actions_with_valid_approval = set()
    proposal_audits = []
    for ce in cons_events:
        a = int(ce["action"])
        pid = int(ce["proposal_id"])
        # Measure sealed-panel impact of this consolidated proposal:
        # Compare post_consolidated_preds vs pre-creation existing preds (from PROVISIONAL_CREATED) or node ablation
        nids = _find_nodes_by_pid(trees[a], pid)
        if nids:
            # Top-most node for this proposal (collapsing it removes the entire depth-1 or depth-2 proposal!)
            top_nid = nids[0]
            base_preds = eval_tree_dict(trees[a], ctx_bits, ctables)
            abl_preds = eval_tree_dict(trees[a], ctx_bits, ctables, ablate_node_id=top_nid)
            b_base, exb_base = _sealed_action_metrics(base_preds, a)
            b_abl, exb_abl = _sealed_action_metrics(abl_preds, a)
            delta_exb = exb_abl - exb_base
            delta_b = b_abl - b_base
        else:
            # Later retired: evaluate from logged post_consolidated_preds vs constant 0.5
            b_base, exb_base = _sealed_action_metrics(ce["post_consolidated_preds"], a)
            delta_exb = 0.25 - exb_base
            delta_b = 0.25 - b_base

        is_false = (world_family == "iid_null") or (a not in disc_set) or (delta_exb <= -0.002)
        if is_false:
            false_proposal_approvals += 1
        else:
            valid_proposal_approvals += 1
            if a in disc_set and delta_exb > 0.002:
                true_actions_with_valid_approval.add(a)

        proposal_audits.append({
            "proposal_id": pid,
            "action": a,
            "is_reused": bool(ce.get("is_reused", False)),
            "delta_leaves": int(ce.get("delta_leaves", 1)),
            "ablation_delta_sealed_brier": delta_b,
            "ablation_delta_sealed_exb": delta_exb,
            "is_false_approval": is_false,
        })

    # 3. Audit WRONG CONCEPT REGISTRATIONS & STALE CONCEPTS (Sections 8 & 9)
    wrong_concepts = 0
    stale_concepts = 0
    for cid_s, cm in concepts.items():
        src_a = int(cm["source_action"])
        if cm.get("stale_after_retirement"):
            stale_concepts += 1
        # Concept is wrong if registered from iid_null / non-discoverable action OR its binary table
        # has <= 60% agreement (up to sign flip) with true action polarity on sealed holdout
        if world_family == "iid_null" or src_a not in disc_set:
            wrong_concepts += 1
        else:
            tab = cm["table"]
            ag = sum(1 for c in sealed_contexts if int(tab[c]) == int(full_panel[c][src_a]["truth"] >= 0.5)) / float(len(sealed_contexts))
            if max(ag, 1.0 - ag) < 0.65:
                wrong_concepts += 1

    # Count final internal nodes separately from independent consolidated proposals
    def _count_int(nd):
        return 0 if nd["is_leaf"] else 1 + _count_int(nd["left"]) + _count_int(nd["right"])
    final_internal_nodes = sum(_count_int(t) for t in trees)

    return {
        "active_sealed": sc_active,
        "soft_model_avg_sealed": sc_soft,
        "consolidated_only_sealed": sc_cons,
        "ablate_provisional_degradation_brier": sc_cons["brier"] - sc_soft["brier"],
        "ablate_consolidated_degradation_brier": sc_no_cons["brier"] - sc_cons["brier"],
        "ablate_reuse_degradation_brier": sc_no_reuse["brier"] - sc_cons["brier"],
        "equal_exp_simpler_depth1_retrain_brier": sc_retrain_d1["brier"],
        "gain_over_simpler_depth1_retrain_brier": sc_retrain_d1["brier"] - sc_active["brier"],
        "independent_proposals_total": len(prop_events),
        "independent_proposals_consolidated": len(cons_events),
        "independent_proposals_rejected": len(rej_events),
        "retired_events_total": len(ret_events),
        "final_internal_nodes": final_internal_nodes,
        "independent_verified_concepts": len(concepts),
        "stale_concepts_after_source_retirement": stale_concepts,
        "wrong_concept_registrations": wrong_concepts,
        "valid_proposal_approvals": valid_proposal_approvals,
        "false_proposal_approvals": false_proposal_approvals,
        "true_discoverable_actions_approved": len(true_actions_with_valid_approval),
        "discoverable_actions_total": len(disc_actions),
        "verification_delays": growth_export.get("verification_delays", []),
        "candidate_lifetimes": growth_export.get("candidate_lifetimes", []),
        "proposal_audits": proposal_audits,
    }


def evaluate_run(run_dir, stream_prefix="di9"):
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
        assert list(w.sealed_contexts) == wmeta["sealed_contexts"]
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
            pre_obs_b = pre_obs_ll = pre_obs_cons_b = 0.0
            pre_obs_n = 0
            pending_pred = None

            for rec in records:
                k = rec["kind"]
                b = rec["payload"]
                if k == "prediction_lock":
                    c_idx = int(b["realized_idx"])
                    a_idx = int(b["action"])
                    if not b.get("sealed_blocked"):
                        if c_idx in sealed_set:
                            sealed_leaks += 1
                        seen_live.add((c_idx, a_idx))
                        pending_pred = b
                    else:
                        pending_pred = None
                elif k == "probe_observation":
                    if b.get("status") == "OBSERVED" and pending_pred is not None:
                        y = int(b["bit"])
                        p = min(max(float(pending_pred["predicted_prob"]), EPS), 1.0 - EPS)
                        pc = min(max(float(pending_pred.get("consolidated_prob", p)), EPS), 1.0 - EPS)
                        pre_obs_b += (y - p) ** 2
                        pre_obs_cons_b += (y - pc) ** 2
                        pre_obs_ll += -(math.log(p) if y else math.log(1.0 - p))
                        pre_obs_n += 1
                    pending_pred = None
                elif k == "checkpoint_readout":
                    cp_readouts[str(b["checkpoint_actions"])] = (b, set(seen_live))
                elif k == "final_readout":
                    final_ro = b
                elif k == "finish_summary":
                    finish_sum = b

            if sealed_leaks > 0:
                raise AssertionError(f"CRITICAL: sealed holdout leak in {tag}")

            final_scores = score_shared_sealed_and_secondary(
                final_ro["forecasts"], panel, world.sealed_contexts, seen_live, disc_actions, sem_cfg
            )
            cons_scores = (
                score_shared_sealed_and_secondary(
                    final_ro["consolidated_forecasts"], panel, world.sealed_contexts, seen_live, disc_actions, sem_cfg
                )
                if "consolidated_forecasts" in final_ro
                else final_scores
            )

            cp_scores = {}
            for cp_k, (ro, seen_cp) in cp_readouts.items():
                sc = score_shared_sealed_and_secondary(ro["forecasts"], panel, world.sealed_contexts, seen_cp, disc_actions, sem_cfg)
                cp_scores[cp_k] = {
                    "used_actions": ro["used_actions"],
                    "sealed_brier": sc["shared_sealed_holdout"]["brier"],
                    "sealed_log_loss": sc["shared_sealed_holdout"]["log_loss"],
                }

            growth_audit = None
            if "growth_export" in finish_sum:
                growth_audit = audit_provisional_and_consolidated(
                    finish_sum["growth_export"], final_ro, panel, world.sealed_contexts, disc_actions, world.family
                )

            per_world[w_ident][arm] = {
                "world": w_ident,
                "family": world.family,
                "arm": arm,
                "sealed_leaks": sealed_leaks,
                "final_scores": final_scores,
                "consolidated_only_sealed_brier": cons_scores["shared_sealed_holdout"]["brier"],
                "consolidated_only_sealed_log_loss": cons_scores["shared_sealed_holdout"]["log_loss"],
                "pre_obs_online_brier": (pre_obs_b / pre_obs_n) if pre_obs_n > 0 else None,
                "pre_obs_online_cons_brier": (pre_obs_cons_b / pre_obs_n) if pre_obs_n > 0 else None,
                "pre_obs_online_ll": (pre_obs_ll / pre_obs_n) if pre_obs_n > 0 else None,
                "checkpoint_scores": cp_scores,
                "growth_audit": growth_audit,
                "resources": {
                    "used_total_actions": res["used_total_actions"],
                    "unused_actions": res["unused_actions"],
                    "used_probe_actions": res["used_probe_actions"],
                    "sealed_holdout_attempts": res["sealed_holdout_attempts"],
                    "sealed_blocked_wasted_actions": res["sealed_blocked_wasted_actions"],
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
        disc_tot = sum(r["final_scores"]["discoverable_actions_count"] for r in rows)
        out = {
            "n_worlds": n,
            "sealed_brier": avg([r["final_scores"]["shared_sealed_holdout"]["brier"] for r in rows]),
            "sealed_log_loss": avg([r["final_scores"]["shared_sealed_holdout"]["log_loss"] for r in rows]),
            "sealed_excess_brier": avg([r["final_scores"]["shared_sealed_holdout"]["excess_brier"] for r in rows]),
            "consolidated_only_sealed_brier": avg([r["consolidated_only_sealed_brier"] for r in rows]),
            "consolidated_only_sealed_log_loss": avg([r["consolidated_only_sealed_log_loss"] for r in rows]),
            "pre_obs_online_brier": avg([r["pre_obs_online_brier"] for r in rows]),
            "pre_obs_online_cons_brier": avg([r["pre_obs_online_cons_brier"] for r in rows]),
            "semantic_equivalent_actions": sem_eq_ok,
            "discoverable_actions_total": disc_tot,
            "semantic_equivalence_rate": (sem_eq_ok / disc_tot) if disc_tot > 0 else None,
            "mean_used_actions": sum(r["resources"]["used_total_actions"] for r in rows) / n,
            "mean_successful_probes": sum(r["resources"]["used_probe_actions"] for r in rows) / n,
            "sealed_holdout_attempts_total": sum(r["resources"]["sealed_holdout_attempts"] for r in rows),
            "sealed_blocked_wasted_actions_total": sum(r["resources"]["sealed_blocked_wasted_actions"] for r in rows),
            "total_worker_cpu_seconds": sum(r["resources"]["worker_cpu_seconds"] for r in rows),
            "max_worker_rss_bytes": max(r["resources"]["worker_peak_rss_bytes"] for r in rows),
            "total_candidate_evaluations": sum(r["resources"]["storage"].get("candidate_evaluations", 0) for r in rows),
            "mean_model_structure_bytes": sum(r["resources"]["storage"].get("model_structure_bytes", 0) for r in rows) / n,
            "mean_concept_table_bytes": sum(r["resources"]["storage"].get("concept_table_bytes", 0) for r in rows) / n,
            "mean_experience_buffer_bytes": sum(r["resources"]["storage"].get("experience_buffer_bytes", 0) for r in rows) / n,
            "mean_provisional_candidate_bytes": sum(r["resources"]["storage"].get("provisional_candidate_bytes", 0) for r in rows) / n,
            "mean_total_serialized_bytes": sum(r["resources"]["storage"].get("total_serialized_bytes", 0) for r in rows) / n,
        }
        ga = [r["growth_audit"] for r in rows if r["growth_audit"] is not None]
        if ga:
            all_delays = [d for g in ga for d in g["verification_delays"]]
            all_lifes = [d for g in ga for d in g["candidate_lifetimes"]]
            tot_cons = sum(g["independent_proposals_consolidated"] for g in ga)
            tot_false = sum(g["false_proposal_approvals"] for g in ga)
            tot_true_app = sum(g["true_discoverable_actions_approved"] for g in ga)
            tot_disc_act = sum(g["discoverable_actions_total"] for g in ga)
            out["growth_summary"] = {
                "independent_proposals_total": sum(g["independent_proposals_total"] for g in ga),
                "independent_proposals_consolidated": tot_cons,
                "independent_proposals_rejected": sum(g["independent_proposals_rejected"] for g in ga),
                "retired_events_total": sum(g["retired_events_total"] for g in ga),
                "final_internal_nodes_total": sum(g["final_internal_nodes"] for g in ga),
                "independent_verified_concepts_total": sum(g["independent_verified_concepts"] for g in ga),
                "stale_concepts_after_source_retirement_total": sum(g["stale_concepts_after_source_retirement"] for g in ga),
                "wrong_concept_registrations_total": sum(g["wrong_concept_registrations"] for g in ga),
                "valid_proposal_approvals_total": sum(g["valid_proposal_approvals"] for g in ga),
                "false_proposal_approvals_total": tot_false,
                "false_approval_rate_among_consolidated": (tot_false / tot_cons) if tot_cons > 0 else 0.0,
                "true_discoverable_action_approval_rate": (tot_true_app / tot_disc_act) if tot_disc_act > 0 else None,
                "mean_verification_delay": (sum(all_delays) / len(all_delays)) if all_delays else None,
                "mean_candidate_lifetime": (sum(all_lifes) / len(all_lifes)) if all_lifes else None,
                "mean_ablate_provisional_degradation": sum(g["ablate_provisional_degradation_brier"] for g in ga) / len(ga),
                "mean_ablate_consolidated_degradation": sum(g["ablate_consolidated_degradation_brier"] for g in ga) / len(ga),
                "mean_ablate_reuse_degradation": sum(g["ablate_reuse_degradation_brier"] for g in ga) / len(ga),
                "mean_simpler_depth1_retrain_brier": sum(g["equal_exp_simpler_depth1_retrain_brier"] for g in ga) / len(ga),
                "mean_gain_over_simpler_depth1_retrain": sum(g["gain_over_simpler_depth1_retrain_brier"] for g in ga) / len(ga),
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

    contrast_specs = [
        ("soft_pred_vs_hard_008", "SOFT-PRED", "HARD-008"),
        ("soft_act_vs_soft_pred", "SOFT-ACT", "SOFT-PRED"),
        ("hard_gate_vs_hard_008", "HARD-GATE", "HARD-008"),
        ("soft_gate_vs_soft_act", "SOFT-GATE", "SOFT-ACT"),
        ("soft_gate_vs_hard_gate", "SOFT-GATE", "HARD-GATE"),
        ("soft_gate_vs_hard_008", "SOFT-GATE", "HARD-008"),
        ("soft_gate_vs_rand_soft", "SOFT-GATE", "RAND-SOFT"),
        ("soft_gate_vs_tree_a", "SOFT-GATE", "TREE-A"),
        ("soft_gate_vs_tree_ens", "SOFT-GATE", "TREE-ENS"),
        ("soft_gate_vs_fix_big", "SOFT-GATE", "FIX-BIG-A"),
    ]
    paired = []
    for w_ident, world in worlds_map.items():
        for cname, t_arm, c_arm in contrast_specs:
            tr = per_world[w_ident][t_arm]
            cr = per_world[w_ident][c_arm]
            gain_b = cr["final_scores"]["shared_sealed_holdout"]["brier"] - tr["final_scores"]["shared_sealed_holdout"]["brier"]
            gain_ll = cr["final_scores"]["shared_sealed_holdout"]["log_loss"] - tr["final_scores"]["shared_sealed_holdout"]["log_loss"]
            gain_onl = (cr["pre_obs_online_brier"] - tr["pre_obs_online_brier"]) if (cr["pre_obs_online_brier"] is not None and tr["pre_obs_online_brier"] is not None) else 0.0
            d_act = tr["resources"]["used_total_actions"] - cr["resources"]["used_total_actions"]
            paired.append({
                "contrast": cname,
                "treatment": t_arm,
                "control": c_arm,
                "world": w_ident,
                "family": world.family,
                "gain_sealed_brier": gain_b,
                "gain_sealed_log_loss": gain_ll,
                "gain_pre_obs_brier": gain_onl,
                "delta_actions": d_act,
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
