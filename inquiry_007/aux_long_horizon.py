"""Separated Auxiliary Audit (Section 6): Cross-Cell Spillover Long-Horizon Residual Value.

Completely separated from main study policies. Evaluates:
1. Matched 48-slot horizon prediction: predicted 48-slot residual Brier reduction (NO empirical
   calibration rescaling, multiplier == 1.0) vs actual realized 48-slot excess-Brier reduction
   on fixed-budget traces (A-FIXED and Q-FIXED).
2. Stratified correlations by learning time point t (removing time-trend confounding).
3. Incremental explanatory power (Delta R^2 and partial correlation) over simple baselines:
   (a) remaining_actions alone, and (b) remaining_actions + total_observations.
4. Isolated state-cloned 48-slot counterfactual continuations at stopping points of Q-STRUCT and
   A-STRUCT using independent RNG streams (di7-aux-cf-setup / di7-aux-cf-outcome).
"""
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .core_worker import bits_of, pick_active_action, propose_structural_question
from .learner import FactoredActuation, StructuralSubsetLearner
from .world import CombinatorialWorld


def pearson_r(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman_rho(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return pearson_r(rx, ry)


def ols_r2(X, y):
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    n = len(y)
    if n < X.shape[1] + 2 or np.var(y) < 1e-15:
        return None, None
    Xd = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    pred = Xd @ beta
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return r2, y - pred


def excess_brier_vs_truth(learner, true_grid):
    pred = np.asarray(learner.predict_grid(), dtype=np.float64)
    truth = np.asarray(true_grid, dtype=np.float64)
    return float(np.mean((pred - truth) ** 2))


def replay_and_extract_48slot_pairs(world, arm, journal_path, contract, horizon=48):
    """Replay a fixed-budget journal step-by-step and collect matched (t, t+horizon) pairs."""
    records = list(verified_records(journal_path))
    learner = StructuralSubsetLearner(world.n_sensors, world.n_actions, contract["learner"])
    actuation = FactoredActuation(world.n_sensors)
    true_grid = world.true_prob_grid()
    stop_cfg = contract["stopping"]
    min_reach = float(stop_cfg["min_reach_mean"])
    c_slot = float(stop_cfg["marginal_slot_cost"])

    # Extract sequence of (events, realized_idx, action, bit, used_actions)
    steps = []
    cur_events = None
    cur_real = None
    cur_act = None
    cur_cost = 0
    used_act = 0
    for rec in records:
        k = rec["kind"]
        b = rec["payload"]
        if k == "design_lock":
            cur_cost = int(b["action_cost"])
        elif k == "setup_observation":
            cur_events = b["events"]
            cur_real = int(b["realized_idx"])
        elif k == "prediction_lock":
            cur_act = int(b["action"])
        elif k == "probe_observation":
            used_act += cur_cost
            steps.append((cur_events, cur_real, cur_act, int(b["bit"]), used_act))
            cur_events = None

    # Replay & record snapshots every 8 probes from probe 16 onward
    snaps = {}
    for t_idx, (events, c_real, action, bit, u_act) in enumerate(steps):
        if t_idx >= world.warmup_probes and (t_idx - world.warmup_probes) % 8 == 0:
            exb_now = excess_brier_vs_truth(learner, true_grid)
            reach, costs = actuation.reach_and_cost_vectors()
            rem_act = world.max_actions - (steps[t_idx - 1][4] if t_idx > 0 else 0)
            est = learner.cross_cell_residual_value(
                reach,
                costs,
                rem_act,
                horizon_slots=horizon,
                marginal_slot_cost=c_slot,
                min_reach=min_reach,
                calibration_multiplier=1.0,
            )
            snaps[t_idx] = {
                "t": t_idx,
                "exb": exb_now,
                "remaining_actions": rem_act,
                "total_obs": learner.total_observations,
                "pred_48": est["predicted_residual_brier"],
                "pred_within": est["within_mask_component"],
                "pred_between": est["between_mask_component"],
            }
        actuation.observe_events(events)
        learner.observe(c_real, action, bit)

    # Record final exb at len(steps)
    exb_by_t = {t: s["exb"] for t, s in snaps.items()}
    exb_by_t[len(steps)] = excess_brier_vs_truth(learner, true_grid)

    # Build matched horizon pairs (exact 48 probes ahead where available)
    pairs = []
    for t, s in sorted(snaps.items()):
        t_end = t + horizon
        if t_end in exb_by_t:
            actual_gain = s["exb"] - exb_by_t[t_end]
            pairs.append({
                "world": world.ident,
                "regime": world.regime,
                "family": world.family,
                "arm": arm,
                "t": t,
                "horizon": horizon,
                "remaining_actions": s["remaining_actions"],
                "total_obs": s["total_obs"],
                "pred_48": s["pred_48"],
                "pred_within": s["pred_within"],
                "pred_between": s["pred_between"],
                "actual_48": actual_gain,
            })
    return pairs


def counterfactual_continuation_at_stop(world, arm, journal_path, contract, horizon=48):
    """At exact stopping point of a stopped run, clone isolated state and run 48-slot
    counterfactual continuation with independent RNG streams (di7-aux-cf-setup / outcome).
    """
    records = list(verified_records(journal_path))
    learner = StructuralSubsetLearner(world.n_sensors, world.n_actions, contract["learner"])
    actuation = FactoredActuation(world.n_sensors)
    true_grid = world.true_prob_grid()
    stop_cfg = contract["stopping"]
    min_reach = float(stop_cfg["min_reach_mean"])
    c_slot = float(stop_cfg["marginal_slot_cost"])

    stopped_at_obs = None
    stop_pred_res = None
    used_act = 0
    cur_events = None
    cur_real = None
    cur_act = None
    cur_cost = 0

    for rec in records:
        k = rec["kind"]
        b = rec["payload"]
        if k == "design_lock":
            if b.get("stopped") and b.get("decision_mode") == "STOP_INQUIRY":
                stopped_at_obs = learner.total_observations
                re = b.get("residual_eval") or {}
                stop_pred_res = re.get("predicted_residual_brier")
                break
            cur_cost = int(b["action_cost"])
        elif k == "setup_observation":
            cur_events = b["events"]
            cur_real = int(b["realized_idx"])
        elif k == "prediction_lock":
            cur_act = int(b["action"])
        elif k == "probe_observation":
            actuation.observe_events(cur_events)
            learner.observe(cur_real, cur_act, int(b["bit"]))
            used_act += cur_cost

    if stopped_at_obs is None:
        return None

    # Clone isolated state at stop point
    cf_learner = learner.clone()
    cf_act = actuation.clone()
    exb_at_stop = excess_brier_vs_truth(cf_learner, true_grid)
    rem_act = world.max_actions - used_act

    # Independent RNG streams for counterfactual continuation
    rng_cf_setup = stream(world.ident, f"di7-aux-cf-setup-{arm}")
    rng_cf_probe = stream(world.ident, f"di7-aux-cf-outcome-{arm}")

    # Recompute exact 48-slot prediction at stop (multiplier=1.0)
    reach0, costs0 = cf_act.reach_and_cost_vectors()
    est0 = cf_learner.cross_cell_residual_value(
        reach0,
        costs0,
        rem_act,
        horizon_slots=horizon,
        marginal_slot_cost=c_slot,
        min_reach=min_reach,
        calibration_multiplier=1.0,
    )

    cf_probes = 0
    cf_actions = 0
    for _ in range(horizon):
        if rem_act - cf_actions < 2:
            break
        reach, costs = cf_act.reach_and_cost_vectors()
        rem_now = rem_act - cf_actions
        if arm == "Q-STRUCT":
            q = propose_structural_question(cf_learner, reach, costs, rem_now, contract["question"], min_reach)
            if q is not None:
                c_target, a_probe = q["target_idx"], q["action"]
            else:
                act = pick_active_action(cf_learner, reach, costs, rem_now, min_reach)
                if act is None:
                    break
                c_target, a_probe = act["target_idx"], act["action"]
        else:
            act = pick_active_action(cf_learner, reach, costs, rem_now, min_reach)
            if act is None:
                break
            c_target, a_probe = act["target_idx"], act["action"]
        cmd = cf_act.commands_for_context(c_target)
        step_cost = 2 + sum(cmd)
        if step_cost > rem_now:
            break
        res = world.setup(cmd, rng_cf_setup)
        cf_act.observe_events(res["events"])
        y = world.outcome(res["realized"], a_probe, rng_cf_probe)
        cf_learner.observe(res["realized_idx"], a_probe, y)
        cf_probes += 1
        cf_actions += step_cost

    exb_after_cf = excess_brier_vs_truth(cf_learner, true_grid)
    return {
        "world": world.ident,
        "regime": world.regime,
        "family": world.family,
        "arm": arm,
        "stopped_at_obs": stopped_at_obs,
        "remaining_actions_at_stop": rem_act,
        "cf_probes_run": cf_probes,
        "cf_actions_spent": cf_actions,
        "pred_residual_at_stop": est0["predicted_residual_brier"],
        "logged_pred_residual_at_stop": stop_pred_res,
        "exb_at_stop": exb_at_stop,
        "exb_after_cf": exb_after_cf,
        "actual_cf_exb_gain": exb_at_stop - exb_after_cf,
    }


def run_auxiliary_audit(run_dir):
    t0 = time.perf_counter()
    out_dir = Path(run_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    contract = manifest["contract"]
    aux_cfg = contract["auxiliary_long_horizon"]
    horizon = int(aux_cfg["horizon_slots"])
    audit_regimes = set(aux_cfg["audit_regimes"])

    worlds = [
        CombinatorialWorld.generate(
            wm["regime"], contract["regimes"][wm["regime"]], wm["family"], wm["ident"]
        )
        for wm in manifest["worlds"]
    ]

    # 1. Matched 48-slot horizon pairs on fixed-budget traces (A-FIXED & Q-FIXED)
    matched_pairs = []
    for w in worlds:
        if w.regime not in audit_regimes:
            continue
        for arm in ("A-FIXED", "Q-FIXED"):
            jp = out_dir / f"{w.ident}.{arm}.jsonl"
            if jp.exists():
                matched_pairs.extend(replay_and_extract_48slot_pairs(w, arm, jp, contract, horizon=horizon))

    # Summarize matched 48-slot predictions + incremental R^2 + time-stratified correlations
    preds = [p["pred_48"] for p in matched_pairs]
    acts = [p["actual_48"] for p in matched_pairs]
    rems = [p["remaining_actions"] for p in matched_pairs]
    obs_c = [p["total_obs"] for p in matched_pairs]

    r2_rem, _ = ols_r2(rems, acts)
    r2_rem_obs, res_y = ols_r2(np.column_stack([rems, obs_c]), acts) if matched_pairs else (None, None)
    r2_full, _ = ols_r2(np.column_stack([rems, obs_c, preds]), acts) if matched_pairs else (None, None)
    _, res_pred = ols_r2(np.column_stack([rems, obs_c]), preds) if matched_pairs else (None, None)
    partial_r = pearson_r(res_pred, res_y) if (res_pred is not None and res_y is not None) else None

    # Time-point stratified correlations
    by_t = {}
    for t_val in sorted(set(p["t"] for p in matched_pairs)):
        sub = [p for p in matched_pairs if p["t"] == t_val]
        px = [p["pred_48"] for p in sub]
        ay = [p["actual_48"] for p in sub]
        by_t[str(t_val)] = {
            "n": len(sub),
            "mean_pred": float(np.mean(px)),
            "mean_actual": float(np.mean(ay)),
            "ratio_actual_over_pred": (float(np.mean(ay)) / float(np.mean(px))) if np.mean(px) > 1e-12 else None,
            "pearson_r": pearson_r(px, ay),
            "spearman_rho": spearman_rho(px, ay),
        }

    # 2. Isolated state-cloned 48-slot counterfactuals at stopping points (all regimes, Q-STRUCT & A-STRUCT)
    cf_rows = []
    for w in worlds:
        for arm in ("Q-STRUCT", "A-STRUCT"):
            jp = out_dir / f"{w.ident}.{arm}.jsonl"
            if jp.exists():
                cf = counterfactual_continuation_at_stop(w, arm, jp, contract, horizon=horizon)
                if cf is not None:
                    cf_rows.append(cf)

    cf_summary = {}
    for arm in ("Q-STRUCT", "A-STRUCT"):
        sub = [c for c in cf_rows if c["arm"] == arm]
        if sub:
            cp = [c["pred_residual_at_stop"] for c in sub]
            ca = [c["actual_cf_exb_gain"] for c in sub]
            cf_summary[arm] = {
                "n_stopped_worlds": len(sub),
                "mean_pred_residual_at_stop": float(np.mean(cp)),
                "mean_actual_cf_exb_gain": float(np.mean(ca)),
                "max_actual_cf_exb_gain": float(np.max(ca)),
                "ratio_actual_over_pred": (float(np.mean(ca)) / float(np.mean(cp))) if np.mean(cp) > 1e-12 else None,
                "pearson_r": pearson_r(cp, ca),
                "spearman_rho": spearman_rho(cp, ca),
                "mean_cf_probes_run": float(np.mean([c["cf_probes_run"] for c in sub])),
                "count_cf_gain_above_005": sum(1 for x in ca if x > 0.005),
            }
        else:
            cf_summary[arm] = {"n_stopped_worlds": 0}

    audit = {
        "audit_name": "Auxiliary Cross-Cell Spillover Long-Horizon Residual Audit (Section 6)",
        "calibration_multiplier_used": 1.0,
        "horizon_slots": horizon,
        "matched_48slot_summary": {
            "n_pairs": len(matched_pairs),
            "mean_pred_48": float(np.mean(preds)) if preds else None,
            "mean_actual_48": float(np.mean(acts)) if acts else None,
            "ratio_actual_over_pred": (float(np.mean(acts)) / float(np.mean(preds))) if (preds and np.mean(preds) > 1e-12) else None,
            "pearson_r": pearson_r(preds, acts),
            "spearman_rho": spearman_rho(preds, acts),
            "baseline_r2_remaining_actions": r2_rem,
            "baseline_r2_rem_plus_obs": r2_rem_obs,
            "full_r2_with_cross_cell_pred": r2_full,
            "incremental_delta_r2": (r2_full - r2_rem_obs) if (r2_full is not None and r2_rem_obs is not None) else None,
            "partial_r_given_rem_and_obs": partial_r,
            "stratified_by_time_point": by_t,
        },
        "counterfactual_at_stop_summary": cf_summary,
        "counterfactual_rows": cf_rows,
        "wall_seconds": time.perf_counter() - t0,
    }
    write_new(out_dir / "aux_long_horizon_audit.json", audit)
    return audit


if __name__ == "__main__":
    aud = run_auxiliary_audit(sys.argv[1])
    print(json.dumps({k: aud[k] for k in aud if k != "counterfactual_rows"}, indent=2))
