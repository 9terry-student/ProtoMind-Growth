"""Approved post-hoc CPU diagnostic ports on frozen track_b_v101 confirmation data.

Strictly read-only on frozen baseline commit a5c971381e0a0c7b96fd01cae72beb06d9ac5efa.
No training, no new gradient, no policy tuning, and NO oracle truth supplied to any learner.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

from ..core import load_json, once_write_json, sha_file


@dataclass(frozen=True)
class DiagnosticPort:
    port_id: str
    operation: str
    hypothesis_focus: str
    title: str
    contract: str
    input_schema_desc: str
    collect_input: Callable[[Path, Path], Path]


def _load_confirmation_runs(baseline_root: Path) -> tuple[List[Dict[str, Any]], Dict[str, str]]:
    runs_dir = baseline_root / "results/v101_confirmation/runs"
    files = sorted(runs_dir.glob("s*_*.json"))
    if not files:
        raise RuntimeError(f"INTEGRITY_FAILURE:missing frozen confirmation runs in {runs_dir}")
    runs = []
    manifest = {}
    for p in files:
        manifest[p.name] = sha_file(p)
        runs.append(load_json(p))
    return runs, manifest


def collect_event_summary_input(baseline_root: Path, dest: Path) -> Path:
    runs, manifest = _load_confirmation_runs(baseline_root)
    rows = []
    for run in runs:
        ev = next(e for e in run["evaluations"] if e["at"] == 112)
        rows.append(
            {
                "seed": run["lock"]["seed"],
                "condition": run["lock"]["condition"],
                "discovery": ev["discovery"],
                "plans": [
                    {
                        "tag": p.get("tag"),
                        "eligible": bool(p.get("eligible")),
                        "success": bool(p.get("success")),
                        "error": float(p.get("error", 0.0)),
                    }
                    for p in ev.get("plans", [])
                ],
                "events": [
                    {
                        "at": e.get("at"),
                        "slot": e.get("slot"),
                        "approved": bool(e.get("approved")),
                        "has_spec": e.get("spec") is not None,
                        "hold_support": e.get("hold_support"),
                    }
                    for e in run.get("events", [])
                    if e.get("at", 9999) <= 112
                ],
            }
        )
    payload = {
        "schema": "v101_event_summary_input_v1",
        "classification": "EXPLORATORY_STORED_CONFIRMATION_DIAGNOSTIC",
        "runs": rows,
        "source_manifest": manifest,
    }
    once_write_json(dest, payload)
    return dest


EVENT_SUMMARY_CONTRACT = (
    "Write a standalone top-level Python script (no analyze_row or analyze_records functions). "
    "Import ONLY json, hashlib, sys, math, collections, decimal. sys.argv[1] is input JSON path, "
    "sys.argv[2] is expected SHA-256. Read raw bytes once, verify sha256, parse JSON, print JSON: "
    "{input_sha256:<actual>, metrics:{run_count:int, growth_runs:int, eligible:int, successes:int, "
    "gate_events:int, gate_approved:int, missing_spec:int}}. run_count counts all runs; other metrics "
    "count only condition == 'growth'. No filesystem writes, private attrs, or hardcoded numbers."
)


def collect_regime_interference_input(baseline_root: Path, dest: Path) -> Path:
    """Collect raw slot-filtered (u, y_clean_residual, phase, split) observations for evaluator post-hoc residual fit."""
    import sys

    if str(baseline_root) not in sys.path:
        sys.path.insert(0, str(baseline_root))
    from track_b_v101.worlds import BlindWorldSpec

    results_dir = baseline_root / "results/v101_confirmation"
    phases = [p for p, n in (("old", 16), ("A", 32), ("B", 32), ("C", 32), ("ABC", 16), ("old", 16)) for _ in range(n)]
    runs, manifest = _load_confirmation_runs(baseline_root)
    growth_runs = [r for r in runs if r["lock"]["condition"] == "growth"]

    records = []
    for run in growth_runs:
        seed = int(run["lock"]["seed"])
        raw_path = results_dir / f"experience_s{seed}.npz"
        manifest[raw_path.name] = sha_file(raw_path)
        spec = BlindWorldSpec(seed)

        with np.load(raw_path, allow_pickle=False) as raw:
            hist = raw["history"].copy()
            acts = raw["actions"].copy()
            outs = raw["outcomes"].copy()

        x_obs = np.concatenate((hist[:, None, :6], outs[:, :-1]), axis=1)
        prev = np.concatenate([np.full((112, 1), -1, dtype=np.int64), acts[:112, :-1]], axis=1)
        slot_grid = np.where(prev >= 0, 5 + 5 * prev + acts[:112], -1)

        ev112 = next(e for e in run["evaluations"] if e["at"] == 112)
        approved_slots = sorted(int(s) for s in ev112["discovery"].get("matched", []))

        fit_eps = [ep for ep in range(112) if (ep + 1) % 4 != 0]

        for rel_name, r in sorted(spec.relations.items()):
            s = int(r["slot"])
            k = int(r["k"])
            d_out = int(r["d"])
            s_dir = int(r["s_dir"])
            th = float(r["th"])
            c_true = float(r["c"])
            active_phase = str(r["phase"])

            # Estimate AR(1) gamma & per-action Gaussian RBF node baseline on fit episodes excluding candidate slot s
            # (matches track_b_v101.learner._build_node_bank without leaking oracle truth).
            non_cand_x = []
            non_cand_y = []
            non_cand_a = []
            for ep in fit_eps:
                m_nc = slot_grid[ep] != s
                if m_nc.any():
                    non_cand_x.append(x_obs[ep, m_nc, :6])
                    non_cand_y.append(outs[ep, m_nc, :6])
                    non_cand_a.append(acts[ep, m_nc])
            X_nc = np.concatenate(non_cand_x, axis=0)
            Y_nc = np.concatenate(non_cand_y, axis=0)
            A_nc = np.concatenate(non_cand_a, axis=0)

            # Identify driver axis with strongest residual explainability (matching learner.py:665-680)
            g_est = float(np.dot(X_nc[:, d_out], Y_nc[:, d_out]) / max(1e-8, np.dot(X_nc[:, d_out], X_nc[:, d_out])))
            g_est = float(np.clip(g_est, 0.0, 0.98))
            G_nc = Y_nc[:, d_out] - g_est * X_nc[:, d_out]

            best_drv = 0
            best_score = -1.0
            for cand_drv in range(6):
                # Quick binned correlation / local variance reduction proxy across actions
                scores = []
                for act in range(5):
                    ma = A_nc == act
                    if ma.sum() < 10:
                        continue
                    xv = X_nc[ma, cand_drv]
                    gv = G_nc[ma]
                    order = np.argsort(xv)
                    diffs = np.diff(gv[order])
                    scores.append(float(np.var(gv) - 0.5 * np.mean(diffs * diffs)))
                sc = float(np.mean(scores)) if scores else -1.0
                if sc > best_score:
                    best_score = sc
                    best_drv = cand_drv

            bank_x = {act: X_nc[A_nc == act, best_drv] for act in range(5)}
            bank_g = {act: G_nc[A_nc == act] for act in range(5)}

            pooled_u: List[float] = []
            pooled_y: List[float] = []
            pooled_active_phase: List[bool] = []
            for ep in fit_eps:
                m = slot_grid[ep] == s
                if not m.any():
                    continue
                idxs = np.where(m)[0]
                for t in idxs:
                    act_t = int(acts[ep, t])
                    xq = float(x_obs[ep, t, best_drv])
                    xr = bank_x[act_t]
                    if len(xr) > 0:
                        w = np.exp(-0.5 * ((xq - xr) / 0.05) ** 2)
                        base_t = float(np.dot(w, bank_g[act_t]) / (np.sum(w) + 1e-8))
                    else:
                        base_t = 0.0
                    y_pred = g_est * float(x_obs[ep, t, d_out]) + base_t
                    y_val = float(outs[ep, t, d_out] - y_pred)
                    u_val = float(s_dir * x_obs[ep, t, k])
                    is_ap = active_phase == "old" or phases[ep] == active_phase
                    pooled_u.append(round(u_val, 6))
                    pooled_y.append(round(y_val, 6))
                    pooled_active_phase.append(bool(is_ap))

            records.append(
                {
                    "seed": seed,
                    "relation": rel_name,
                    "phase": active_phase,
                    "slot": s,
                    "true_th": th,
                    "true_c": c_true,
                    "actually_approved_ep112": s in approved_slots,
                    "fit_points": [
                        {"u": u, "y": y, "in_active_phase": ap}
                        for u, y, ap in zip(pooled_u, pooled_y, pooled_active_phase)
                    ],
                }
            )

    payload = {
        "schema": "v101_regime_interference_input_v1",
        "classification": "POSTHOC_EVALUATOR_REGIME_DIAGNOSTIC",
        "records": records,
        "source_manifest": manifest,
    }
    once_write_json(dest, payload)
    return dest


REGIME_INTERFERENCE_CONTRACT = (
    "Write a standalone top-level Python script (no analyze_row or analyze_records). "
    "Import ONLY json, hashlib, sys, math, collections, decimal. Read raw bytes from sys.argv[1], "
    "verify sys.argv[2] SHA-256, parse JSON records (35 true relations across 5 growth seeds). "
    "For each record, evaluate best-fit 1D hinge y_hat = c * max(0, u - true_th) via closed-form OLS "
    "with c = sum(phi * y) / sum(phi^2) if sum(phi^2) > 1e-8 else 0.0, computing fractional MSE "
    "reduction red = (mse_before - mse_after) / max(1e-12, mse_before) separately over: "
    "(a) ALL pooled fit_points, and (b) ONLY fit_points with in_active_phase == True. "
    "Print JSON: {input_sha256:<actual>, metrics:{total_relations:int, actually_approved:int, "
    "pooled_fit_pass_80pct:int, active_regime_fit_pass_80pct:int, non_old_total:int, "
    "non_old_pooled_pass_80pct:int, non_old_active_regime_pass_80pct:int, "
    "mean_pooled_slope_ratio:float, mean_active_regime_slope_ratio:float, "
    "median_pooled_abs_slope_rel_err:float, median_active_regime_abs_slope_rel_err:float}}."
)


def collect_support_planning_input(baseline_root: Path, dest: Path) -> Path:
    """Collect post-hoc active-phase support counts and evaluator oracle vs learner planning errors."""
    import sys

    if str(baseline_root) not in sys.path:
        sys.path.insert(0, str(baseline_root))
    from track_b_v101.experiment import suite, terminal
    from track_b_v101.worlds import BlindWorld, BlindWorldSpec, sequences

    results_dir = baseline_root / "results/v101_confirmation"
    phases = [p for p, n in (("old", 16), ("A", 32), ("B", 32), ("C", 32), ("ABC", 16), ("old", 16)) for _ in range(n)]
    runs, manifest = _load_confirmation_runs(baseline_root)
    growth_runs = [r for r in runs if r["lock"]["condition"] == "growth"]

    relation_rows = []
    plan_rows = []
    for run in growth_runs:
        seed = int(run["lock"]["seed"])
        spec = BlindWorldSpec(seed)
        raw_path = results_dir / f"experience_s{seed}.npz"
        manifest[raw_path.name] = sha_file(raw_path)
        with np.load(raw_path, allow_pickle=False) as raw:
            hist = raw["history"].copy()
            acts = raw["actions"].copy()
            outs = raw["outcomes"].copy()
        x_obs = np.concatenate((hist[:, None, :6], outs[:, :-1]), axis=1)
        prev = np.concatenate([np.full((112, 1), -1, dtype=np.int64), acts[:112, :-1]], axis=1)
        slot_grid = np.where(prev >= 0, 5 + 5 * prev + acts[:112], -1)

        for rel_name, r in sorted(spec.relations.items()):
            s, k, s_dir, th, active_phase = int(r["slot"]), int(r["k"]), int(r["s_dir"]), float(r["th"]), str(r["phase"])
            split_stats = {}
            for split_name in ("fit", "hold"):
                eps = [
                    ep
                    for ep in range(112)
                    if (((ep + 1) % 4 == 0) == (split_name == "hold"))
                    and (active_phase == "old" or phases[ep] == active_phase)
                ]
                u_vals = []
                for ep in eps:
                    m = slot_grid[ep] == s
                    if m.any():
                        u_vals.extend((s_dir * x_obs[ep, m, k]).tolist())
                u_arr = np.asarray(u_vals, dtype=np.float64)
                act = u_arr > th + 0.05
                inact = u_arr < th - 0.03
                spread = float(np.ptp(u_arr[act])) if act.any() else 0.0
                split_stats[split_name] = {
                    "rows": int(len(u_arr)),
                    "active": int(act.sum()),
                    "inactive": int(inact.sum()),
                    "spread": round(spread, 6),
                }
            relation_rows.append(
                {
                    "seed": seed,
                    "relation": rel_name,
                    "phase": active_phase,
                    "fit_reg": split_stats["fit"],
                    "hold_reg": split_stats["hold"],
                }
            )

        ev112 = next(e for e in run["evaluations"] if e["at"] == 112)
        regenerated = {(t["tag"], t["instance"]): t for t in suite(seed)}
        for p in ev112["plans"]:
            t = regenerated[(p["tag"], p["instance"])]
            seq = sequences(t["horizon"])
            env = BlindWorld("ABC", t["reset_seed"], spec, disable=t["disabled"])
            errs = np.abs(terminal(env, t["start"], seq)[:, t["axis"]] - t["goal"])
            oracle_best = float(np.min(errs))
            plan_rows.append(
                {
                    "seed": seed,
                    "tag": p["tag"],
                    "instance": p["instance"],
                    "eligible": bool(p["eligible"]),
                    "learner_success": bool(p["success"]),
                    "learner_error": round(float(p["error"]), 6),
                    "oracle_error": round(oracle_best, 6),
                    "oracle_success": bool(oracle_best <= 0.12),
                }
            )

    payload = {
        "schema": "v101_support_planning_input_v1",
        "classification": "POSTHOC_EVALUATOR_SUPPORT_AND_PLANNING_DIAGNOSTIC",
        "relations": relation_rows,
        "plans": plan_rows,
        "source_manifest": manifest,
    }
    once_write_json(dest, payload)
    return dest


SUPPORT_PLANNING_CONTRACT = (
    "Write a standalone top-level Python script (no analyze_row or analyze_records). "
    "Import ONLY json, hashlib, sys, math, collections, decimal. Read raw bytes from sys.argv[1], "
    "verify sys.argv[2] SHA-256, parse JSON. Evaluate relation support gate "
    "(rows >= 12 on fit_reg or rows >= 8 on hold_reg, active >= 3, inactive >= 2, spread >= 0.15) "
    "and plan metrics over plans (eligible tasks, learner_success, oracle_success where oracle_error <= 0.12, "
    "mean_learner_oracle_gap = mean(learner_error - oracle_error) over eligible tasks). "
    "Print JSON: {input_sha256:<actual>, metrics:{total_relations:int, fit_reg_support_ok:int, "
    "hold_reg_support_ok:int, zero_active_fit_reg:int, non_unreachable_plans:int, eligible_plans:int, "
    "learner_eligible_successes:int, oracle_eligible_successes:int, mean_eligible_oracle_gap:float}}."
)


def collect_unlabeled_trace_input(baseline_root: Path, dest: Path) -> Path:
    """Export strictly ORACLE-FREE, LABEL-FREE trajectory tensors from frozen growth experience_s*.npz.

    NEVER includes BlindWorldSpec, phase names ('old','A','B','C','ABC'), true transition
    boundaries, true thresholds, or true slopes. Designed so an autonomous AI Executor and
    Independent Reviewer can build and verify pure observation-only regime/changepoint detectors.
    """
    results_dir = baseline_root / "results/v101_confirmation"
    runs, manifest = _load_confirmation_runs(baseline_root)
    growth_runs = sorted(
        (r for r in runs if r["lock"]["condition"] == "growth"),
        key=lambda r: int(r["lock"]["seed"]),
    )

    unlabeled_runs = []
    for idx, run in enumerate(growth_runs):
        seed = int(run["lock"]["seed"])
        raw_path = results_dir / f"experience_s{seed}.npz"
        manifest[raw_path.name] = sha_file(raw_path)
        with np.load(raw_path, allow_pickle=False) as raw:
            hist = raw["history"].copy()
            acts = raw["actions"].copy()
            outs = raw["outcomes"].copy()

        seed_digest = sha_file(raw_path)[:16]
        episodes = []
        n_ep = int(acts.shape[0])
        for ep in range(n_ep):
            episodes.append(
                {
                    "ep": ep,
                    "x0": [round(float(v), 6) for v in hist[ep, :6].tolist()],
                    "actions": [int(a) for a in acts[ep].tolist()],
                    "outcomes": [[round(float(v), 6) for v in row] for row in outs[ep].tolist()],
                }
            )
        unlabeled_runs.append(
            {
                "run_index": idx,
                "trace_id": f"growth_trace_{idx}_{seed_digest}",
                "num_episodes": n_ep,
                "steps_per_episode": int(acts.shape[1]),
                "obs_dim": 6,
                "num_actions": 5,
                "episodes": episodes,
            }
        )

    payload = {
        "schema": "v101_unlabeled_trace_input_v1",
        "classification": "ORACLE_FREE_STORED_TRAJECTORY_DIAGNOSTIC",
        "oracle_fields_present": False,
        "runs": unlabeled_runs,
        "source_manifest": manifest,
    }
    once_write_json(dest, payload)
    return dest


UNLABELED_TRACE_CONTRACT = (
    "Write a standalone top-level pure-Python script (no analyze_row or analyze_records). "
    "Import ONLY json, hashlib, sys, math, collections, decimal. Read raw bytes from sys.argv[1], "
    "verify sys.argv[2] SHA-256, parse JSON. Runs contain ONLY unlabeled trajectories "
    "(ep 0..143, x0[6], actions[16], outcomes[16][6]) with ZERO phase labels or hardcoded episode indices. "
    "Fit an observation-only, zero-oracle baseline transition/residual predictor using ONLY causal or trace data "
    "(e.g., AR/action-conditional transition model and/or sliding vs cumulative distribution shift metrics) "
    "and detect unsupervised regime changepoint episodes `predicted_changepoints_by_run` (list of 5 sorted int lists). "
    "Print JSON: {input_sha256:<actual>, metrics:{run_count:int, total_episodes:int, "
    "predicted_changepoints_by_run:list[list[int]], mean_detected_per_run:float, "
    "mean_within_episode_mse:float, peak_residual_shift_score:float}, details:{...}}."
)


def evaluate_unlabeled_changepoints_posthoc(
    predicted_by_run: List[List[int]],
    *,
    true_boundaries: tuple[int, ...] = (16, 48, 80, 112, 128),
    tolerance: int = 5,
) -> Dict[str, Any]:
    """Strictly post-hoc scorer matching unsupervised predicted changepoints to frozen v101 phase shifts."""
    tp = 0
    fp = 0
    fn = 0
    abs_errs: List[int] = []
    signed_lags: List[int] = []
    per_boundary_hits = {str(b): 0 for b in true_boundaries}
    total_runs = len(predicted_by_run)

    for preds in predicted_by_run:
        clean_preds = sorted(set(int(x) for x in preds))
        used_preds: set[int] = set()
        for b in true_boundaries:
            best_p = None
            best_dist = tolerance + 1
            for p in clean_preds:
                if p in used_preds:
                    continue
                d = abs(p - b)
                if d <= tolerance and d < best_dist:
                    best_dist = d
                    best_p = p
            if best_p is not None:
                used_preds.add(best_p)
                tp += 1
                abs_errs.append(abs(best_p - b))
                signed_lags.append(best_p - b)
                per_boundary_hits[str(b)] += 1
            else:
                fn += 1
        fp += len(clean_preds) - len(used_preds)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tolerance_episodes": tolerance,
        "true_boundaries": list(true_boundaries),
        "runs_evaluated": total_runs,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_abs_error_matched": round(sum(abs_errs) / len(abs_errs), 3) if abs_errs else None,
        "mean_signed_lag_matched": round(sum(signed_lags) / len(signed_lags), 3) if signed_lags else None,
        "per_boundary_recall": {k: round(v / max(1, total_runs), 4) for k, v in per_boundary_hits.items()},
    }


PORTS: Dict[str, DiagnosticPort] = {
    "v101_event_summary_v1": DiagnosticPort(
        port_id="v101_event_summary_v1",
        operation="stored_evidence_diagnostic",
        hypothesis_focus="H02/H07",
        title="Stored v101 Confirmation Event, Gate & Task Eligibility Summary",
        contract=EVENT_SUMMARY_CONTRACT,
        input_schema_desc="{runs:[{seed,condition,discovery,plans:[{tag,eligible,success,error}],events:[{at,slot,approved,has_spec,hold_support}]}]}",
        collect_input=collect_event_summary_input,
    ),
    "v101_regime_interference_v1": DiagnosticPort(
        port_id="v101_regime_interference_v1",
        operation="posthoc_evaluator_diagnostic",
        hypothesis_focus="H03",
        title="Regime-Mixing Dilution vs Single-Regime Residual Fit Separability",
        contract=REGIME_INTERFERENCE_CONTRACT,
        input_schema_desc="{records:[{seed,relation,phase,slot,true_th,true_c,actually_approved_ep112,fit_points:[{u,y,in_active_phase}]}]}",
        collect_input=collect_regime_interference_input,
    ),
    "v101_support_planning_v1": DiagnosticPort(
        port_id="v101_support_planning_v1",
        operation="posthoc_evaluator_diagnostic",
        hypothesis_focus="H01/H05/H06",
        title="Active-Phase Support Starvation & Evaluator Oracle vs Learner Planning Gap",
        contract=SUPPORT_PLANNING_CONTRACT,
        input_schema_desc="{relations:[{seed,relation,phase,fit_reg:{rows,active,inactive,spread},hold_reg:{rows,active,inactive,spread}}],plans:[{seed,tag,eligible,learner_success,learner_error,oracle_error,oracle_success}]}",
        collect_input=collect_support_planning_input,
    ),
    "v101_unlabeled_trace_diagnostic_v1": DiagnosticPort(
        port_id="v101_unlabeled_trace_diagnostic_v1",
        operation="stored_evidence_diagnostic",
        hypothesis_focus="H-V011-PREREQUISITE",
        title="Oracle-Free Unlabeled Trajectory Regime Changepoint & Residual Shift Diagnostic",
        contract=UNLABELED_TRACE_CONTRACT,
        input_schema_desc="{oracle_fields_present:false,runs:[{run_index,trace_id,num_episodes,steps_per_episode,obs_dim,num_actions,episodes:[{ep,x0[6],actions[16],outcomes[16][6]}]}]}",
        collect_input=collect_unlabeled_trace_input,
    ),
}


def list_diagnostic_ports() -> List[DiagnosticPort]:
    return list(PORTS.values())


def get_diagnostic_port(port_id: str) -> DiagnosticPort:
    if port_id not in PORTS:
        raise KeyError(f"Unknown diagnostic port: {port_id}")
    return PORTS[port_id]

