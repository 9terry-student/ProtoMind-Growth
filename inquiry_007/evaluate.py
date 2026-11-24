"""Sealed evaluator for H-B-INQUIRY-007: Structural Inquiry in Combinatorial Worlds."""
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
from .world import CombinatorialWorld

EPS = 1e-6


def brier_and_ll(p_pred, ones, draws, truth):
    p = min(max(float(p_pred), EPS), 1.0 - EPS)
    y_bar = ones / float(draws)
    # Exact holdout Bernoulli Brier and Log Loss
    brier = y_bar * (1.0 - p) ** 2 + (1.0 - y_bar) * (p ** 2)
    ll = -(y_bar * math.log(p) + (1.0 - y_bar) * math.log(1.0 - p))
    # Excess Brier relative to true generating probability (exact squared error (p - truth)^2)
    ex_b = (p - truth) ** 2
    return brier, ll, ex_b


def score_forecast_grid(forecasts, holdout_panel, seen_set, discoverable_actions, exb_thresh=0.05):
    n_ctx = len(holdout_panel)
    n_act = len(holdout_panel[0])
    disc_set = set(discoverable_actions)

    buckets = {
        "all": [0.0, 0.0, 0.0, 0],
        "unseen": [0.0, 0.0, 0.0, 0],
        "seen": [0.0, 0.0, 0.0, 0],
        "unseen_discoverable": [0.0, 0.0, 0.0, 0],
    }
    unseen_disc_acc = 0
    unseen_disc_tot = 0
    all_disc_acc = 0
    all_disc_tot = 0

    for c in range(n_ctx):
        for a in range(n_act):
            cell = holdout_panel[c][a]
            b, ll, exb = brier_and_ll(forecasts[c][a], cell["ones"], cell["draws"], cell["truth"])
            is_seen = (c, a) in seen_set
            for key in ("all", "seen" if is_seen else "unseen"):
                buckets[key][0] += b
                buckets[key][1] += ll
                buckets[key][2] += exb
                buckets[key][3] += 1
            if a in disc_set:
                all_disc_tot += 1
                if exb <= exb_thresh:
                    all_disc_acc += 1
                if not is_seen:
                    unseen_disc_tot += 1
                    buckets["unseen_discoverable"][0] += b
                    buckets["unseen_discoverable"][1] += ll
                    buckets["unseen_discoverable"][2] += exb
                    buckets["unseen_discoverable"][3] += 1
                    if exb <= exb_thresh:
                        unseen_disc_acc += 1

    out = {}
    for k, (sb, sll, sexb, n) in buckets.items():
        if n > 0:
            out[k] = {"brier": sb / n, "log_loss": sll / n, "excess_brier": sexb / n, "n_cells": n}
        else:
            out[k] = {"brier": None, "log_loss": None, "excess_brier": None, "n_cells": 0}
    out["unseen_discoverable_accurate"] = unseen_disc_acc
    out["unseen_discoverable_total"] = unseen_disc_tot
    out["unseen_discoverable_recall"] = (unseen_disc_acc / unseen_disc_tot) if unseen_disc_tot > 0 else None
    out["all_discoverable_accurate"] = all_disc_acc
    out["all_discoverable_total"] = all_disc_tot
    out["all_discoverable_recall"] = (all_disc_acc / all_disc_tot) if all_disc_tot > 0 else None
    return out


def audit_scope_oracle(scope, true_grid, gate_cfg):
    """Verify whether a locked structural scope's APPROVE/REVISE/REJECT matches ground truth."""
    a = scope["action"]
    s0 = scope["side0_indices"]
    s1 = scope["side1_indices"]
    t0 = float(np.mean([true_grid[c][a] for c in s0]))
    t1 = float(np.mean([true_grid[c][a] for c in s1]))
    true_gap = t0 - t1
    rev = scope["review"]
    verdict = rev["verdict"]
    # Candidate predictions [side0, side1]
    pp = scope["pair_probabilities"]
    # True effect exists if |t0 - t1| >= 0.15
    has_true_effect = abs(true_gap) >= 0.15
    false_approval = False
    wrong_rejection = False
    if verdict in ("APPROVE", "REVISE"):
        win_idx = 0 if verdict == "APPROVE" else 1
        pred_delta = pp[win_idx][0] - pp[win_idx][1]
        # False approval if no real effect OR predicted direction opposes true direction
        if (not has_true_effect) or (pred_delta * true_gap <= 0):
            false_approval = True
        if verdict == "REVISE":
            # Wrong rejection if rejected favorite actually fit true probabilities tightly
            fav_err = max(abs(pp[0][0] - t0), abs(pp[0][1] - t1))
            alt_err = max(abs(pp[1][0] - t0), abs(pp[1][1] - t1))
            if fav_err <= 0.10 and fav_err + 0.05 < alt_err:
                wrong_rejection = True
    return {
        "verdict": verdict,
        "fisher_p": rev.get("fisher_p"),
        "true_means": [t0, t1],
        "true_gap": true_gap,
        "has_true_effect": has_true_effect,
        "false_approval": false_approval,
        "wrong_rejection": wrong_rejection,
    }


def efficiency_class(brier_gain, delta_actions, tol=0.005):
    if brier_gain > tol:
        return "IMPROVED_AT_SAME_OR_LOWER_COST" if delta_actions <= 0 else "IMPROVED_AT_HIGHER_COST"
    if brier_gain < -tol:
        return "DEGRADED_WITH_COST_SAVING" if delta_actions < 0 else "DEGRADED_WITHOUT_COST_SAVING"
    return "SAME_ACCURACY_AT_LOWER_COST" if delta_actions < 0 else "SAME_ACCURACY_AT_SAME_OR_HIGHER_COST"


def evaluate_run(run_dir, stream_prefix="di7"):
    t0 = time.perf_counter()
    proc = psutil.Process()
    c0 = proc.cpu_times()

    out_dir = Path(run_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    collection = json.loads((out_dir / "collection.json").read_text(encoding="utf-8"))
    contract = manifest["contract"]
    arms = contract["arms"]
    exb_thresh = float(contract["efficiency"]["discovered_excess_brier_max"])
    eq_tol = float(contract["efficiency"]["equal_brier_tolerance"])

    # Reconstruct exact worlds from manifest (deterministic)
    worlds_map = {}
    holdout_panels = {}
    true_grids = {}
    for wmeta in manifest["worlds"]:
        w = CombinatorialWorld.generate(
            wmeta["regime"], contract["regimes"][wmeta["regime"]], wmeta["family"], wmeta["ident"]
        )
        worlds_map[w.ident] = w
        holdout_panels[w.ident] = w.holdout_panel(draws=int(contract["holdout_draws"]), prefix=stream_prefix)
        true_grids[w.ident] = w.true_prob_grid()

    per_world = {}
    all_scopes_audit = []

    for w_ident, world in worlds_map.items():
        per_world[w_ident] = {}
        panel = holdout_panels[w_ident]
        tgrid = true_grids[w_ident]
        disc_actions = world.discoverable_actions()
        true_masks = [list(world.true_minimal_mask(a)) for a in range(world.n_actions)]

        for arm in arms:
            tag = f"{w_ident}.{arm}"
            jpath = out_dir / f"{tag}.jsonl"
            rpath = out_dir / f"{tag}.resource.json"
            records = list(verified_records(jpath))
            res = json.loads(rpath.read_text(encoding="utf-8"))

            # Verify journal sha matches collection
            jsha = sha256(jpath.read_bytes()).hexdigest()
            if jsha != collection["journal_sha"][tag]:
                raise ValueError(f"journal sha mismatch for {tag}")

            seen_set = set()
            seen_active_set = set()
            cp_readouts = {}
            final_ro = None
            finish_sum = None
            online_unseen_brier = 0.0
            online_unseen_ll = 0.0
            online_unseen_n = 0
            origin_counts = Counter()

            pending_pred = None
            for rec in records:
                kind = rec["kind"]
                body = rec["payload"]
                if kind == "design_lock":
                    origin_counts[body.get("origin", "UNKNOWN")] += 1
                elif kind == "prediction_lock":
                    c_idx = int(body["realized_idx"])
                    a_idx = int(body["action"])
                    seen_set.add((c_idx, a_idx))
                    pending_pred = body
                elif kind == "probe_observation":
                    if pending_pred is not None:
                        if pending_pred.get("was_unseen"):
                            p = min(max(float(pending_pred["predicted_prob"]), EPS), 1.0 - EPS)
                            y = int(body["bit"])
                            online_unseen_brier += (y - p) ** 2
                            online_unseen_ll += -(math.log(p) if y else math.log(1.0 - p))
                            online_unseen_n += 1
                        pending_pred = None
                elif kind == "checkpoint_readout":
                    cp_key = str(body["checkpoint_actions"])
                    # Snapshot seen_set at this checkpoint
                    cp_readouts[cp_key] = (body, set(seen_set))
                elif kind == "final_readout":
                    final_ro = body
                elif kind == "finish_summary":
                    finish_sum = body

            # Score final readout
            final_scores = score_forecast_grid(
                final_ro["forecasts"], panel, seen_set, disc_actions, exb_thresh=exb_thresh
            )
            # Score equal-action-budget checkpoints
            cp_scores = {}
            for cp_key, (ro, seen_at_cp) in cp_readouts.items():
                sc = score_forecast_grid(ro["forecasts"], panel, seen_at_cp, disc_actions, exb_thresh=exb_thresh)
                cp_scores[cp_key] = {
                    "used_actions": ro["used_actions"],
                    "carried_from_stop": bool(ro.get("carried_from_stop", False)),
                    "unseen_brier": sc["unseen"]["brier"],
                    "unseen_log_loss": sc["unseen"]["log_loss"],
                    "unseen_excess_brier": sc["unseen"]["excess_brier"],
                    "all_brier": sc["all"]["brier"],
                    "all_excess_brier": sc["all"]["excess_brier"],
                    "unseen_discoverable_recall": sc["unseen_discoverable_recall"],
                }

            # Structural mask recovery on discoverable actions
            exact_mask_matches = 0
            top3_mask_matches = 0
            true_mask_weight_sum = 0.0
            for a in disc_actions:
                tm = true_masks[a]
                if final_ro["map_masks"][a] == tm:
                    exact_mask_matches += 1
                top3_a = final_ro["top3_masks"][a]
                if any(m == tm for m, _ in top3_a):
                    top3_mask_matches += 1
                for m, wt in top3_a:
                    if m == tm:
                        true_mask_weight_sum += wt
                        break
            n_disc_act = len(disc_actions)
            mask_recovery = {
                "discoverable_actions": n_disc_act,
                "exact_map_matches": exact_mask_matches,
                "exact_map_rate": (exact_mask_matches / n_disc_act) if n_disc_act > 0 else None,
                "top3_matches": top3_mask_matches,
                "top3_rate": (top3_mask_matches / n_disc_act) if n_disc_act > 0 else None,
                "mean_true_mask_weight_top3": (true_mask_weight_sum / n_disc_act) if n_disc_act > 0 else None,
            }

            # Scope oracle audit
            scopes_closed = finish_sum.get("closed_scopes", [])
            sc_verdicts = Counter()
            false_app = 0
            wrong_rej = 0
            max_fp = None
            followup_scopes = 0
            for sc in scopes_closed:
                aud = audit_scope_oracle(sc, tgrid, contract["gate"])
                sc_verdicts[aud["verdict"]] += 1
                if sc.get("parent_scope_id") is not None:
                    followup_scopes += 1
                if aud["false_approval"]:
                    false_app += 1
                if aud["wrong_rejection"]:
                    wrong_rej += 1
                if aud["verdict"] in ("APPROVE", "REVISE") and aud["fisher_p"] is not None:
                    max_fp = aud["fisher_p"] if max_fp is None else max(max_fp, aud["fisher_p"])
                all_scopes_audit.append({"world": w_ident, "arm": arm, "family": world.family, "regime": world.regime, **aud})

            total_probes = res["used_probe_actions"]
            gen_leverage = final_scores["unseen_discoverable_accurate"] / float(max(1, total_probes))

            per_world[w_ident][arm] = {
                "world": w_ident,
                "regime": world.regime,
                "family": world.family,
                "n_sensors": world.n_sensors,
                "n_cells": world.n_cells,
                "max_actions": world.max_actions,
                "budget_to_cells_ratio": total_probes / float(world.n_cells),
                "seen_unique_cells": len(seen_set),
                "unseen_unique_cells": world.n_cells - len(seen_set),
                "final_scores": final_scores,
                "checkpoint_scores": cp_scores,
                "online_pre_obs_unseen": {
                    "n": online_unseen_n,
                    "brier": (online_unseen_brier / online_unseen_n) if online_unseen_n > 0 else None,
                    "log_loss": (online_unseen_ll / online_unseen_n) if online_unseen_n > 0 else None,
                },
                "mask_recovery": mask_recovery,
                "generalization_leverage": gen_leverage,
                "access": {
                    "target_attempts": res["target_attempts"],
                    "target_hits": res["target_hits"],
                    "target_hit_rate": (res["target_hits"] / res["target_attempts"]) if res["target_attempts"] > 0 else None,
                    "mean_target_hamming": (res["target_hamming_sum"] / res["target_attempts"]) if res["target_attempts"] > 0 else None,
                },
                "inquiry_chain": {
                    "questions_asked": res["questions_asked"],
                    "followup_questions": res["followup_questions"],
                    "contradictions": res["contradictions"],
                    "scopes_closed": len(scopes_closed),
                    "followup_scopes": followup_scopes,
                    "verdict_counts": dict(sc_verdicts),
                    "false_approvals": false_app,
                    "wrong_rejections": wrong_rej,
                    "max_approved_fisher_p": max_fp,
                    "origins": dict(origin_counts),
                },
                "resources": {
                    "used_total_actions": res["used_total_actions"],
                    "unused_actions": res["unused_actions"],
                    "used_probe_actions": res["used_probe_actions"],
                    "used_setup_actions": res["used_setup_actions"],
                    "stopped_early": res["stopped_early"],
                    "stop_reason": res["stop_reason"],
                    "worker_cpu_seconds": res["worker_cpu_seconds"],
                    "worker_peak_rss_bytes": res["worker_peak_rss_bytes"],
                    "table_entries_used": res["final_storage"]["table_entries_used"],
                    "candidate_evaluations": res["final_storage"]["candidate_evaluations"],
                },
            }

    # Aggregate helpers
    def summarize_rows(rows):
        n = len(rows)
        def avg(vals):
            clean = [v for v in vals if v is not None]
            return (sum(clean) / len(clean)) if clean else None

        unseen_disc_ok = sum(r["final_scores"]["unseen_discoverable_accurate"] for r in rows)
        unseen_disc_tot = sum(r["final_scores"]["unseen_discoverable_total"] for r in rows)
        all_disc_ok = sum(r["final_scores"]["all_discoverable_accurate"] for r in rows)
        all_disc_tot = sum(r["final_scores"]["all_discoverable_total"] for r in rows)
        exact_m_ok = sum(r["mask_recovery"]["exact_map_matches"] for r in rows)
        exact_m_tot = sum(r["mask_recovery"]["discoverable_actions"] for r in rows)
        return {
            "n_worlds": n,
            "unseen_brier": avg([r["final_scores"]["unseen"]["brier"] for r in rows]),
            "unseen_log_loss": avg([r["final_scores"]["unseen"]["log_loss"] for r in rows]),
            "unseen_excess_brier": avg([r["final_scores"]["unseen"]["excess_brier"] for r in rows]),
            "all_brier": avg([r["final_scores"]["all"]["brier"] for r in rows]),
            "all_log_loss": avg([r["final_scores"]["all"]["log_loss"] for r in rows]),
            "all_excess_brier": avg([r["final_scores"]["all"]["excess_brier"] for r in rows]),
            "seen_brier": avg([r["final_scores"]["seen"]["brier"] for r in rows]),
            "online_pre_obs_unseen_brier": avg([r["online_pre_obs_unseen"]["brier"] for r in rows]),
            "unseen_discoverable_accurate": unseen_disc_ok,
            "unseen_discoverable_total": unseen_disc_tot,
            "unseen_discoverable_recall": (unseen_disc_ok / unseen_disc_tot) if unseen_disc_tot > 0 else None,
            "all_discoverable_accurate": all_disc_ok,
            "all_discoverable_total": all_disc_tot,
            "all_discoverable_recall": (all_disc_ok / all_disc_tot) if all_disc_tot > 0 else None,
            "exact_mask_matches": exact_m_ok,
            "exact_mask_total": exact_m_tot,
            "exact_mask_rate": (exact_m_ok / exact_m_tot) if exact_m_tot > 0 else None,
            "mean_generalization_leverage": avg([r["generalization_leverage"] for r in rows]),
            "mean_used_actions": sum(r["resources"]["used_total_actions"] for r in rows) / n,
            "total_used_actions": sum(r["resources"]["used_total_actions"] for r in rows),
            "total_max_actions": sum(r["max_actions"] for r in rows),
            "mean_probes": sum(r["resources"]["used_probe_actions"] for r in rows) / n,
            "stopped_early_count": sum(int(r["resources"]["stopped_early"]) for r in rows),
            "mean_target_hit_rate": avg([r["access"]["target_hit_rate"] for r in rows]),
            "mean_target_hamming": avg([r["access"]["mean_target_hamming"] for r in rows]),
            "questions_asked_total": sum(r["inquiry_chain"]["questions_asked"] for r in rows),
            "followup_questions_total": sum(r["inquiry_chain"]["followup_questions"] for r in rows),
            "contradictions_total": sum(r["inquiry_chain"]["contradictions"] for r in rows),
            "false_approvals_total": sum(r["inquiry_chain"]["false_approvals"] for r in rows),
            "wrong_rejections_total": sum(r["inquiry_chain"]["wrong_rejections"] for r in rows),
            "total_worker_cpu_seconds": sum(r["resources"]["worker_cpu_seconds"] for r in rows),
            "max_worker_rss_bytes": max(r["resources"]["worker_peak_rss_bytes"] for r in rows),
            "mean_table_entries": sum(r["resources"]["table_entries_used"] for r in rows) / n,
            "total_candidate_evaluations": sum(r["resources"]["candidate_evaluations"] for r in rows),
        }

    # Build aggregations: overall, by_regime, by_family, by_regime_family, high_dim_structured
    agg_overall = {arm: summarize_rows([per_world[w][arm] for w in worlds_map]) for arm in arms}
    agg_by_regime = {}
    for rname in contract["regimes"]:
        ws = [w for w, obj in worlds_map.items() if obj.regime == rname]
        if ws:
            agg_by_regime[rname] = {arm: summarize_rows([per_world[w][arm] for w in ws]) for arm in arms}
    agg_by_family = {}
    for fname in contract["families"]:
        ws = [w for w, obj in worlds_map.items() if obj.family == fname]
        if ws:
            agg_by_family[fname] = {arm: summarize_rows([per_world[w][arm] for w in ws]) for arm in arms}

    hd_regimes = set(contract["efficiency"]["high_dim_regimes"])
    struct_fams = set(contract["efficiency"]["structured_families"])
    hd_struct_ws = [w for w, obj in worlds_map.items() if obj.regime in hd_regimes and obj.family in struct_fams]
    agg_hd_struct = (
        {arm: summarize_rows([per_world[w][arm] for w in hd_struct_ws]) for arm in arms}
        if hd_struct_ws
        else {}
    )

    # Paired contrasts (unit of analysis = independent world)
    contrast_specs = [
        ("q_vs_a_struct", "Q-STRUCT", "A-STRUCT"),
        ("q_vs_a_fixed", "Q-FIXED", "A-FIXED"),
        ("placebo_vs_active", "Q-PLACEBO", "A-STRUCT"),
        ("q_vs_random", "Q-STRUCT", "R-STRUCT"),
        ("a_vs_random", "A-STRUCT", "R-STRUCT"),
        ("q_struct_vs_fixed", "Q-STRUCT", "Q-FIXED"),
        ("a_struct_vs_fixed", "A-STRUCT", "A-FIXED"),
    ]
    paired_contrasts = []
    for w_ident, world in worlds_map.items():
        for cname, t_arm, c_arm in contrast_specs:
            tr = per_world[w_ident][t_arm]
            cr = per_world[w_ident][c_arm]
            # Use unseen_brier when unseen cells exist, else all_brier
            tb = tr["final_scores"]["unseen"]["brier"]
            cb = cr["final_scores"]["unseen"]["brier"]
            if tb is None or cb is None:
                tb = tr["final_scores"]["all"]["brier"]
                cb = cr["final_scores"]["all"]["brier"]
            t_all_b = tr["final_scores"]["all"]["brier"]
            c_all_b = cr["final_scores"]["all"]["brier"]
            t_ll = tr["final_scores"]["unseen"]["log_loss"] if tr["final_scores"]["unseen"]["log_loss"] is not None else tr["final_scores"]["all"]["log_loss"]
            c_ll = cr["final_scores"]["unseen"]["log_loss"] if cr["final_scores"]["unseen"]["log_loss"] is not None else cr["final_scores"]["all"]["log_loss"]
            gain_unseen_b = cb - tb
            gain_all_b = c_all_b - t_all_b
            gain_ll = c_ll - t_ll
            d_act = tr["resources"]["used_total_actions"] - cr["resources"]["used_total_actions"]
            d_cpu = tr["resources"]["worker_cpu_seconds"] - cr["resources"]["worker_cpu_seconds"]
            paired_contrasts.append({
                "contrast": cname,
                "treatment": t_arm,
                "control": c_arm,
                "world": w_ident,
                "regime": world.regime,
                "family": world.family,
                "gain_unseen_brier": gain_unseen_b,
                "gain_all_brier": gain_all_b,
                "gain_unseen_log_loss": gain_ll,
                "delta_actions": d_act,
                "delta_cpu": d_cpu,
                "efficiency_class": efficiency_class(gain_unseen_b, d_act, tol=eq_tol),
            })

    # Checkpoint learning curve summary (equal actual action budget!)
    checkpoint_summary = {}
    for rname, rcfg in contract["regimes"].items():
        ws = [w for w, obj in worlds_map.items() if obj.regime == rname]
        if not ws:
            continue
        cps = [str(int(round(frac * rcfg["max_actions"]))) for frac in contract["checkpoint_fractions"]]
        checkpoint_summary[rname] = {}
        for cp in cps:
            checkpoint_summary[rname][cp] = {}
            for arm in arms:
                vals_ub = [per_world[w][arm]["checkpoint_scores"][cp]["unseen_brier"] for w in ws if per_world[w][arm]["checkpoint_scores"][cp]["unseen_brier"] is not None]
                vals_ab = [per_world[w][arm]["checkpoint_scores"][cp]["all_brier"] for w in ws]
                vals_act = [per_world[w][arm]["checkpoint_scores"][cp]["used_actions"] for w in ws]
                checkpoint_summary[rname][cp][arm] = {
                    "mean_unseen_brier": (sum(vals_ub) / len(vals_ub)) if vals_ub else None,
                    "mean_all_brier": sum(vals_ab) / len(vals_ab),
                    "mean_used_actions": sum(vals_act) / len(vals_act),
                }

    # Global error control audit
    app_rev = [s for s in all_scopes_audit if s["verdict"] in ("APPROVE", "REVISE")]
    error_control = {
        "total_scopes": len(all_scopes_audit),
        "approved_or_revised": len(app_rev),
        "max_fisher_p": max((s["fisher_p"] for s in app_rev if s["fisher_p"] is not None), default=None),
        "per_look_alpha_bound": manifest["error_per_look"],
        "false_approvals": sum(int(s["false_approval"]) for s in all_scopes_audit),
        "wrong_rejections": sum(int(s["wrong_rejection"]) for s in all_scopes_audit),
    }

    c1 = proc.cpu_times()
    eval_obj = {
        "status": "DEV_TESTED",
        "hypothesis": contract["hypothesis"],
        "world_count": len(worlds_map),
        "policy_executions": len(worlds_map) * len(arms),
        "error_control": error_control,
        "aggregate_overall": agg_overall,
        "aggregate_by_regime": agg_by_regime,
        "aggregate_by_family": agg_by_family,
        "aggregate_high_dim_structured": agg_hd_struct,
        "checkpoint_curves": checkpoint_summary,
        "paired_contrasts": paired_contrasts,
        "worlds": per_world,
        "evaluator_cpu_seconds": (c1.user - c0.user) + (c1.system - c0.system),
        "evaluator_wall_seconds": time.perf_counter() - t0,
        "evaluator_peak_rss_bytes": getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss),
    }
    write_new(out_dir / "evaluation.json", eval_obj)
    return eval_obj


if __name__ == "__main__":
    ev = evaluate_run(sys.argv[1])
    print("Evaluation complete. Status:", ev["status"], "Error control:", json.dumps(ev["error_control"]))
