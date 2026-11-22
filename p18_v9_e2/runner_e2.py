"""Experiment Runner, Static AST Leakage Auditor, and H1-H5 Evaluator for P18-v9 / E2.

Enforces:
  - CPU cap: max 2 workers, 1 thread per worker.
  - Strictly equal step/observation/memory budget across A0, A1, A2, A3, A2_NO_STEER.
  - Full separation of Evaluator-only 3-way 1D oracle baselines and Core inputs.
  - H1 (1D ceiling beat), H2 (paired question causality), H3 (active multi-var quadrant coverage),
    H4 (unseen multi-step goal reuse interventions), H5 (1D false complexity & Null/AdvNull FPR).
"""

from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor
import copy
from hashlib import sha256
import os
from pathlib import Path
import random
from statistics import mean
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_v9_e2.core_e2 import (  # noqa: E402
    E2_ARMS,
    PROVENANCE_CORE_SYNTHESIS,
    E2SynthesisCore,
    deliver_question_e2,
    eval_model_delta,
)
from p18_v9_e2.e2_world import (  # noqa: E402
    E2_ADVERSARIAL_REGIMES,
    E2_NONLINEAR_KINDS,
    E2_WORLD_KINDS,
    E2AdversarialNullWorld,
    E2World,
    canonical_digest,
    compute_three_way_1d_baselines,
)

FORBIDDEN_CORE_TOKENS = {
    "e2_world",
    "e2_contract",
    "evaluator_spec",
    "E2HiddenSpec",
    "E2World",
    "E2MultiVarWorld",
    "E2_CONJUNCTION_AND",
    "E2_XOR_INTERACTION",
    "E2_BILINEAR_PRODUCT",
    "E2_SIMPLE_1D_CONTROL",
    "E2_NULL_NOISE_CONTROL",
    "act_law",
    "act_noise",
    "act_sa_lo",
    "act_sa_hi",
    "act_sb_lo",
    "act_sb_hi",
    "s_target",
    "law_delta",
    "quadrant_of",
}


def sha_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return round(lo, 6), round(hi, 6)


def clopper_pearson_one_sided_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return round(float(stats.beta.ppf(1.0 - alpha, k + 1, n - k)), 6)


def audit_e2_core_no_leakage(core_path: Path) -> Dict[str, Any]:
    """Static AST audit ensuring Core code never imports world/oracle modules or law-kind tokens."""
    src = core_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(core_path))
    violations: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name for tok in ("e2_world", "e2_contract", "worlds", "runner", "random")):
                    violations.append(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(tok in mod for tok in ("e2_world", "e2_contract", "worlds", "runner", "random")):
                violations.append(f"forbidden import-from: {mod}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CORE_TOKENS:
                violations.append(f"forbidden name: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_CORE_TOKENS:
                violations.append(f"forbidden attr: {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for tok in ("E2_CONJUNCTION_AND", "E2_XOR_INTERACTION", "E2_BILINEAR_PRODUCT", "evaluator_spec"):
                if tok in node.value:
                    violations.append(f"forbidden string literal: {tok}")

    return {
        "file": str(core_path).replace("\\", "/"),
        "sha256": sha_file(core_path),
        "clean": len(violations) == 0,
        "violations": violations,
    }


def _eval_core_on_heldout(
    core: E2SynthesisCore,
    world: E2World,
    heldout: Sequence[Tuple[List[float], int, List[float]]],
    *,
    use_locked_params: bool = False,
) -> float:
    spec = world.evaluator_spec()
    t = spec["target"]
    act = spec["action"]
    cid = f"{act}:{t}"
    rule = core.knowledge.get(cid)
    errs = []
    for obs, a, truth in heldout:
        true_delta = truth[t] - world.DECAY * obs[t]
        if use_locked_params and rule is not None and "locked_params" in rule:
            pred_delta = eval_model_delta(rule["locked_params"], obs)
        else:
            pred_delta = core.predict_delta(obs, a, t)
        errs.append((true_delta - pred_delta) ** 2)
    return round(float(mean(errs)), 6)


def _eval_unseen_goals(
    core: E2SynthesisCore,
    world: E2World,
    tasks: Sequence[Dict[str, Any]],
    *,
    modes: Sequence[str] = ("ALLOW", "DENY", "SHUFFLE", "DROP_2D_KEEP_1D", "REPLACE_WRONG_2D"),
) -> Dict[str, Any]:
    if not tasks:
        return {m: {"success_rate": 0.0, "mean_steps_to_success": None, "n_tasks": 0} for m in modes}
    out: Dict[str, Any] = {}
    for m_idx, mode in enumerate(modes):
        wins = 0
        win_steps: List[int] = []
        rng = random.Random(world.seed ^ (0x9000 + m_idx * 17))
        for task in tasks:
            w = world.clone()
            w.state = list(task["init_state"])
            obs = list(w.state)
            t = int(task["target_sensor"])
            dsgn = int(task["desired_sign"])
            min_d = float(task["min_delta"])
            hor = int(task["horizon"])
            achieved = False
            for h in range(hor):
                act = core.plan_goal_action(
                    obs,
                    target_sensor=t,
                    desired_sign=dsgn,
                    min_delta=min_d,
                    remaining_steps=hor - h,
                    reuse_mode=mode,
                    draw=rng.randrange(w.ACTIONS),
                )
                nxt = w.step(act)
                delta = nxt[t] - w.DECAY * obs[t]
                obs = nxt
                if delta * dsgn >= min_d:
                    achieved = True
                    win_steps.append(h + 1)
                    break
            if achieved:
                wins += 1
        out[mode] = {
            "success_rate": round(wins / len(tasks), 4),
            "mean_steps_to_success": round(mean(win_steps), 2) if win_steps else None,
            "n_tasks": len(tasks),
        }
    return out


def _run_paired_h2_probes(
    mid_ckpt: Dict[str, Any],
    world: E2World,
    *,
    step_num: int,
    n_probes: int = 12,
) -> Dict[str, Any]:
    """Paired question-causality intervention probes at identical internal Core state."""
    rng = random.Random(world.seed ^ 0x55551234)
    valid = 0
    diffs_form = 0
    diffs_c2 = 0
    c2_swapped_count = 0

    for idx in range(n_probes):
        probe_obs = [round(rng.uniform(-0.85, 0.85), 5) for _ in range(world.WIDTH)]
        draw = rng.randrange(world.ACTIONS)

        c_orig = E2SynthesisCore.restore(copy.deepcopy(mid_ckpt))
        p_orig = c_orig.prepare(probe_obs, step=step_num + idx, generate=True)
        if p_orig["selected"] is None:
            continue
        valid += 1
        q_orig, _ = deliver_question_e2("A2", p_orig, step_num + idx, world.WIDTH, world.ACTIONS)
        a_orig = c_orig.act(draw=draw, effective_question=q_orig)["action"]

        c_form = E2SynthesisCore.restore(copy.deepcopy(mid_ckpt))
        p_form = c_form.prepare(probe_obs, step=step_num + idx, generate=True)
        q_form, _ = deliver_question_e2("A2_FORM", p_form, step_num + idx, world.WIDTH, world.ACTIONS)
        a_form = c_form.act(draw=draw, effective_question=q_form)["action"]
        if a_form != a_orig:
            diffs_form += 1

        c_c2 = E2SynthesisCore.restore(copy.deepcopy(mid_ckpt))
        p_c2 = c_c2.prepare(probe_obs, step=step_num + idx, generate=True)
        q_c2, st_c2 = deliver_question_e2("A2_C2_SWAP", p_c2, step_num + idx, world.WIDTH, world.ACTIONS)
        a_c2 = c_c2.act(draw=draw, effective_question=q_c2)["action"]
        if st_c2 in ("CONTENT_SWAPPED", "QUADRANT_CONTENT_FLIPPED"):
            c2_swapped_count += 1
        if a_c2 != a_orig:
            diffs_c2 += 1

    return {
        "valid_probes": valid,
        "c2_swapped_count": c2_swapped_count,
        "a2_form_diffs": diffs_form,
        "a2_c2_diffs": diffs_c2,
        "a2_form_diff_rate": round(diffs_form / valid, 4) if valid else None,
        "a2_c2_diff_rate": round(diffs_c2 / valid, 4) if valid else None,
    }


def run_single_e2_world(
    seed: int,
    kind: str,
    *,
    steps: int = 220,
    reset_every: int = 14,
    obs_noise_std: float = 0.015,
    arms: Sequence[str] = E2_ARMS,
    record_trace: bool = False,
) -> Dict[str, Any]:
    base_world = E2World(seed, kind, obs_noise_std=obs_noise_std, include_noise_trap=True)
    spec = base_world.evaluator_spec()
    splits = base_world.generate_heldout_splits(n_uniform_train=600, n_uniform_eval=400, n_balanced_eval=200)
    oracle_1d = compute_three_way_1d_baselines(base_world, splits)
    goal_tasks = base_world.generate_unseen_goal_tasks(n_tasks=16)

    draw_rng = random.Random(int(seed) ^ 0x13579BDF)
    draws = [draw_rng.randrange(base_world.ACTIONS) for _ in range(steps)]

    arm_results: Dict[str, Any] = {}
    paired_h2: Optional[Dict[str, Any]] = None
    det_resume: Optional[Dict[str, Any]] = None
    sample_trace: List[Dict[str, Any]] = []

    for arm in arms:
        w = base_world.clone()
        core = E2SynthesisCore(w.WIDTH, w.ACTIONS, arm=arm)
        obs = w.reset(unbiased=False)

        law_quad_counts = [0, 0, 0, 0]
        all_quad_counts = [0, 0, 0, 0]
        noise_picks = 0
        mid_ckpt = None
        mid_world = None
        mid_obs = None
        h2_ckpt = None

        for st in range(steps):
            if st > 0 and st % reset_every == 0:
                obs = w.reset(unbiased=False)
            if arm == "E2_A2_CORE_SYNTHESIS" and st == 60:
                mid_ckpt = core.checkpoint()
                mid_world = w.clone()
                mid_obs = list(obs)

            all_quad_counts[w.quadrant_of(obs)] += 1
            prep = core.prepare(obs, step=st)
            if arm == "E2_A2_CORE_SYNTHESIS" and h2_ckpt is None and st >= 30 and prep["selected"] is not None:
                # Capture first active 2D/composite or variance probe checkpoint for H2 paired intervention
                if prep["selected"]["trigger_type"] in ("COMPOSITE_2D_DISCRIMINATION", "UNEXPLAINED_VARIANCE_2D_PROBE"):
                    h2_ckpt = (st, core.checkpoint())

            eff_q, _ = deliver_question_e2("A2", prep, st, w.WIDTH, w.ACTIONS)
            dec = core.act(draw=draws[st], effective_question=eff_q)
            act = dec["action"]
            if act == w.act_noise:
                noise_picks += 1
            if act == w.act_law:
                law_quad_counts[w.quadrant_of(obs)] += 1
            nxt = w.step(act)
            upd = core.observe(nxt)

            if record_trace and arm == "E2_A2_CORE_SYNTHESIS":
                sample_trace.append({
                    "step": st,
                    "obs": obs,
                    "question_trigger": dec["question_trigger"],
                    "action": act,
                    "decision_mode": dec["decision_mode"],
                    "quadrant": w.quadrant_of(obs),
                    "updates": upd["updates"],
                })
            obs = nxt

        # Bit-exact checkpoint resume verification on Arm A2
        if arm == "E2_A2_CORE_SYNTHESIS" and mid_ckpt is not None and mid_world is not None and mid_obs is not None:
            rc = E2SynthesisCore.restore(copy.deepcopy(mid_ckpt))
            rw = mid_world.clone()
            ro = list(mid_obs)
            for si in range(60, steps):
                if si > 0 and si % reset_every == 0:
                    ro = rw.reset(unbiased=False)
                pr = rc.prepare(ro, step=si)
                eq, _ = deliver_question_e2("A2", pr, si, rw.WIDTH, rw.ACTIONS)
                dr = rc.act(draw=draws[si], effective_question=eq)
                nr = rw.step(dr["action"])
                rc.observe(nr)
                ro = nr
            sha_orig = canonical_digest(core.checkpoint())
            sha_res = canonical_digest(rc.checkpoint())
            det_resume = {
                "split_step": 60,
                "original_sha256": sha_orig,
                "resumed_sha256": sha_res,
                "bit_exact_match": sha_orig == sha_res,
            }
            if h2_ckpt is not None:
                paired_h2 = _run_paired_h2_probes(h2_ckpt[1], base_world, step_num=h2_ckpt[0], n_probes=12)

        # Evaluate H1: heldout MSE on balanced_eval & uniform_eval vs all 3 exact 1D baselines
        bal_mse = _eval_core_on_heldout(core, base_world, splits["balanced_eval"], use_locked_params=False)
        bal_mse_locked = _eval_core_on_heldout(core, base_world, splits["balanced_eval"], use_locked_params=True)
        uni_mse = _eval_core_on_heldout(core, base_world, splits["uniform_eval"], use_locked_params=False)

        bayes_bal = oracle_1d["3_theoretical_oracle_1d_bayes"]["balanced_dist"]
        bayes_uni = oracle_1d["3_theoretical_oracle_1d_bayes"]["uniform_dist"]
        oos_bal = oracle_1d["2_empirical_exact_1d_out_of_sample"]["balanced_eval_best_any_1d"]
        in_bal = oracle_1d["1_empirical_exact_1d_in_sample"]["balanced_eval_best_any_1d"]

        # Inspect discovered rules & provenance
        cid_true = f"{spec['action']}:{spec['target']}"
        true_rule = core.knowledge.get(cid_true)
        approved_2d_rules = [r for r in core.knowledge.values() if r["op"] in ("PARTITION_2D", "PRODUCT_2D")]
        approved_1d_rules = [r for r in core.knowledge.values() if r["op"] == "THRESHOLD_1D"]

        correct_2d_sensors = False
        if true_rule is not None and true_rule["op"] in ("PARTITION_2D", "PRODUCT_2D"):
            correct_2d_sensors = {true_rule["s1"], true_rule["s2"]} == {spec["sensor_a"], spec["sensor_b"]}

        correct_1d_sensor = False
        if true_rule is not None and true_rule["op"] == "THRESHOLD_1D":
            correct_1d_sensor = (true_rule["s1"] == spec["sensor_a"])

        # False approvals on unrelated claims (or ANY claim in Null!)
        if kind == "E2_NULL_NOISE_CONTROL":
            fp_any_count = len(core.knowledge)
            fp_2d_count = len(approved_2d_rules)
        else:
            fp_any_count = sum(1 for k in core.knowledge if k != cid_true)
            fp_2d_count = sum(1 for k, r in core.knowledge.items() if k != cid_true and r["op"] in ("PARTITION_2D", "PRODUCT_2D"))
            if kind == "E2_SIMPLE_1D_CONTROL" and true_rule is not None and true_rule["op"] in ("PARTITION_2D", "PRODUCT_2D"):
                fp_2d_count += 1

        # H4 unseen goal evaluation
        goals = _eval_unseen_goals(core, base_world, goal_tasks)

        arm_results[arm] = {
            "balanced_mse": bal_mse,
            "balanced_mse_locked": bal_mse_locked,
            "uniform_mse": uni_mse,
            "gain_over_bayes_1d_balanced": round(bayes_bal - bal_mse, 6),
            "gain_over_oos_1d_balanced": round(oos_bal - bal_mse, 6),
            "gain_over_in_1d_balanced": round(in_bal - bal_mse, 6),
            "gain_over_bayes_1d_uniform": round(bayes_uni - uni_mse, 6),
            "beats_bayes_1d_balanced_by_0_03": bool((bayes_bal - bal_mse) >= 0.03),
            "approved_true_claim_op": true_rule["op"] if true_rule else None,
            "approved_2d_correct_sensors": correct_2d_sensors,
            "approved_2d_provenance": true_rule.get("provenance_tag") if (true_rule and correct_2d_sensors) else None,
            "approved_2d_origin_trigger": true_rule.get("origin_trigger") if (true_rule and correct_2d_sensors) else None,
            "approved_2d_step": true_rule.get("approval_step") if (true_rule and correct_2d_sensors) else None,
            "approved_1d_correct_sensor": correct_1d_sensor,
            "n_approved_1d_total": len(approved_1d_rules),
            "n_approved_2d_total": len(approved_2d_rules),
            "fp_any_count": fp_any_count,
            "fp_2d_count": fp_2d_count,
            "false_2d_complexity": bool(kind == "E2_SIMPLE_1D_CONTROL" and len(approved_2d_rules) > 0),
            "law_quad_counts": law_quad_counts,
            "law_quad_coverage": round(sum(1 for c in law_quad_counts if c > 0) / 4.0, 4),
            "law_quad_min_count": min(law_quad_counts),
            "noise_action_rate": round(noise_picks / steps, 4),
            "goal_reuse": goals,
            "compute_costs": dict(core.compute_costs),
            "n_rejected_candidates": len(core.rejected_candidates),
            "approved_rule_summary": copy.deepcopy(true_rule) if record_trace else None,
        }

    return {
        "seed": int(seed),
        "kind": kind,
        "oracle_1d": oracle_1d,
        "arms": arm_results,
        "paired_h2": paired_h2,
        "determinism_resume": det_resume,
        "sample_trace": sample_trace if record_trace else None,
    }


def _world_worker(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return run_single_e2_world(**kwargs)


def run_e2_batch(
    kind_seeds: Sequence[Tuple[str, int]],
    *,
    steps: int = 220,
    reset_every: int = 14,
    obs_noise_std: float = 0.015,
    arms: Sequence[str] = E2_ARMS,
    max_workers: int = 2,
    record_trace_first_per_kind: bool = False,
) -> Dict[str, Any]:
    workers = max(1, min(2, int(max_workers)))
    seen_kinds = set()
    tasks = []
    for kind, s in kind_seeds:
        rec = False
        if record_trace_first_per_kind and kind not in seen_kinds:
            seen_kinds.add(kind)
            rec = True
        tasks.append({
            "seed": int(s),
            "kind": kind,
            "steps": steps,
            "reset_every": reset_every,
            "obs_noise_std": obs_noise_std,
            "arms": tuple(arms),
            "record_trace": rec,
        })

    t0 = time.perf_counter()
    if workers == 1 or len(tasks) == 1:
        rows = [_world_worker(tk) for tk in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_world_worker, tasks))
    wall = round(time.perf_counter() - t0, 3)

    # Aggregate summaries by kind and arm
    by_kind: Dict[str, Any] = {}
    for kind in E2_WORLD_KINDS:
        sub = [r for r in rows if r["kind"] == kind]
        if not sub:
            continue
        arm_sum: Dict[str, Any] = {}
        for arm in arms:
            ds = [r["arms"][arm] for r in sub]
            steps_2d = [d["approved_2d_step"] for d in ds if d["approved_2d_step"] is not None]
            arm_sum[arm] = {
                "n_worlds": len(ds),
                "balanced_mse_mean": round(mean(d["balanced_mse"] for d in ds), 5),
                "balanced_mse_locked_mean": round(mean(d["balanced_mse_locked"] for d in ds), 5),
                "uniform_mse_mean": round(mean(d["uniform_mse"] for d in ds), 5),
                "gain_over_bayes_1d_bal_mean": round(mean(d["gain_over_bayes_1d_balanced"] for d in ds), 5),
                "gain_over_oos_1d_bal_mean": round(mean(d["gain_over_oos_1d_balanced"] for d in ds), 5),
                "gain_over_bayes_1d_uni_mean": round(mean(d["gain_over_bayes_1d_uniform"] for d in ds), 5),
                "beats_bayes_1d_rate": round(mean(float(d["beats_bayes_1d_balanced_by_0_03"]) for d in ds), 4),
                "approved_2d_correct_rate": round(mean(float(d["approved_2d_correct_sensors"]) for d in ds), 4),
                "approved_1d_correct_rate": round(mean(float(d["approved_1d_correct_sensor"]) for d in ds), 4),
                "mean_step_to_2d_approval": round(mean(steps_2d), 1) if steps_2d else None,
                "false_2d_complexity_rate": round(mean(float(d["false_2d_complexity"]) for d in ds), 4),
                "fp_any_world_rate": round(mean(float(d["fp_any_count"] > 0) for d in ds), 4),
                "fp_2d_world_rate": round(mean(float(d["fp_2d_count"] > 0) for d in ds), 4),
                "law_quad_coverage_mean": round(mean(d["law_quad_coverage"] for d in ds), 4),
                "law_quad_min_count_mean": round(mean(d["law_quad_min_count"] for d in ds), 2),
                "noise_action_rate_mean": round(mean(d["noise_action_rate"] for d in ds), 4),
                "goal_allow_mean": round(mean(d["goal_reuse"]["ALLOW"]["success_rate"] for d in ds), 4),
                "goal_deny_mean": round(mean(d["goal_reuse"]["DENY"]["success_rate"] for d in ds), 4),
                "goal_shuffle_mean": round(mean(d["goal_reuse"]["SHUFFLE"]["success_rate"] for d in ds), 4),
                "goal_drop2d_mean": round(mean(d["goal_reuse"]["DROP_2D_KEEP_1D"]["success_rate"] for d in ds), 4),
                "goal_wrong2d_mean": round(mean(d["goal_reuse"]["REPLACE_WRONG_2D"]["success_rate"] for d in ds), 4),
                "mean_cand_evals": round(mean(d["compute_costs"]["candidate_evaluations"] for d in ds), 1),
                "mean_questions": round(mean(d["compute_costs"]["questions_generated"] for d in ds), 1),
                "mean_steer_steps": round(mean(d["compute_costs"]["steering_actions_taken"] for d in ds), 1),
            }
        by_kind[kind] = {
            "n_worlds": len(sub),
            "oracle_bayes_1d_bal_mean": round(mean(r["oracle_1d"]["3_theoretical_oracle_1d_bayes"]["balanced_dist"] for r in sub), 5),
            "oracle_oos_1d_bal_mean": round(mean(r["oracle_1d"]["2_empirical_exact_1d_out_of_sample"]["balanced_eval_best_any_1d"] for r in sub), 5),
            "oracle_bayes_1d_uni_mean": round(mean(r["oracle_1d"]["3_theoretical_oracle_1d_bayes"]["uniform_dist"] for r in sub), 5),
            "by_arm": arm_sum,
        }

    # Aggregate across all 3 nonlinear worlds (AND + XOR + BILINEAR)
    nl_rows = [r for r in rows if r["kind"] in E2_NONLINEAR_KINDS]
    nl_summary: Dict[str, Any] = {}
    if nl_rows:
        for arm in arms:
            ds = [r["arms"][arm] for r in nl_rows]
            nl_summary[arm] = {
                "n_worlds": len(ds),
                "balanced_mse_mean": round(mean(d["balanced_mse"] for d in ds), 5),
                "uniform_mse_mean": round(mean(d["uniform_mse"] for d in ds), 5),
                "gain_over_bayes_1d_bal_mean": round(mean(d["gain_over_bayes_1d_balanced"] for d in ds), 5),
                "gain_over_oos_1d_bal_mean": round(mean(d["gain_over_oos_1d_balanced"] for d in ds), 5),
                "beats_bayes_1d_rate": round(mean(float(d["beats_bayes_1d_balanced_by_0_03"]) for d in ds), 4),
                "approved_2d_correct_rate": round(mean(float(d["approved_2d_correct_sensors"]) for d in ds), 4),
                "law_quad_coverage_mean": round(mean(d["law_quad_coverage"] for d in ds), 4),
                "goal_allow_mean": round(mean(d["goal_reuse"]["ALLOW"]["success_rate"] for d in ds), 4),
                "goal_deny_mean": round(mean(d["goal_reuse"]["DENY"]["success_rate"] for d in ds), 4),
                "goal_shuffle_mean": round(mean(d["goal_reuse"]["SHUFFLE"]["success_rate"] for d in ds), 4),
                "goal_drop2d_mean": round(mean(d["goal_reuse"]["DROP_2D_KEEP_1D"]["success_rate"] for d in ds), 4),
                "goal_wrong2d_mean": round(mean(d["goal_reuse"]["REPLACE_WRONG_2D"]["success_rate"] for d in ds), 4),
                "mean_cand_evals": round(mean(d["compute_costs"]["candidate_evaluations"] for d in ds), 1),
                "mean_questions": round(mean(d["compute_costs"]["questions_generated"] for d in ds), 1),
                "mean_steer_steps": round(mean(d["compute_costs"]["steering_actions_taken"] for d in ds), 1),
            }

    # H2 world-level summary on nonlinear worlds
    h2_valid_rows = [r["paired_h2"] for r in nl_rows if r.get("paired_h2") and r["paired_h2"]["valid_probes"] > 0]
    h2_summary = {
        "n_worlds_with_valid_probes": len(h2_valid_rows),
        "world_mean_a2_form_diff": round(mean(x["a2_form_diff_rate"] for x in h2_valid_rows), 4) if h2_valid_rows else None,
        "world_mean_a2_c2_diff": round(mean(x["a2_c2_diff_rate"] for x in h2_valid_rows), 4) if h2_valid_rows else None,
        "total_valid_probes": sum(x["valid_probes"] for x in h2_valid_rows),
        "pooled_form_diffs": sum(x["a2_form_diffs"] for x in h2_valid_rows),
        "pooled_c2_diffs": sum(x["a2_c2_diffs"] for x in h2_valid_rows),
    }

    det_checks = [r["determinism_resume"] for r in rows if r.get("determinism_resume") is not None]
    traces = {r["kind"]: {"seed": r["seed"], "approved_rule": r["arms"]["E2_A2_CORE_SYNTHESIS"]["approved_rule_summary"], "trace_len": len(r["sample_trace"])} for r in rows if r.get("sample_trace")}
    for r in rows:
        r.pop("sample_trace", None)

    return {
        "schema": "pm_p18_v9_e2_batch_report_v1",
        "wall_seconds": wall,
        "n_total_worlds": len(rows),
        "leakage_audit": audit_e2_core_no_leakage(REPO_ROOT / "p18_v9_e2/core_e2.py"),
        "all_resume_bit_exact": all(d["bit_exact_match"] for d in det_checks) and len(det_checks) == len(rows),
        "by_kind": by_kind,
        "nonlinear_pooled_summary": nl_summary,
        "h2_paired_question_causality": h2_summary,
        "sample_approved_rules": traces,
        "per_world": rows,
    }


def _null_worker(args: Tuple[str, int, int, str]) -> Dict[str, Any]:
    regime, seed, steps, arm = args
    if regime == "STD_NULL":
        w: Any = E2World(seed, "E2_NULL_NOISE_CONTROL")
    else:
        w = E2AdversarialNullWorld(seed, regime)
    core = E2SynthesisCore(w.WIDTH, w.ACTIONS, arm=arm)
    rng = random.Random(int(seed) ^ 0xCAFEBABE)
    obs = w.reset(unbiased=False)
    for st in range(steps):
        if st > 0 and st % 14 == 0:
            obs = w.reset(unbiased=False)
        prep = core.prepare(obs, step=st)
        eff_q, _ = deliver_question_e2("A2", prep, st, w.WIDTH, w.ACTIONS)
        dec = core.act(draw=rng.randrange(w.ACTIONS), effective_question=eff_q)
        nxt = w.step(dec["action"])
        core.observe(nxt)
        obs = nxt
    n_any = len(core.knowledge)
    n_2d = sum(1 for r in core.knowledge.values() if r["op"] in ("PARTITION_2D", "PRODUCT_2D"))
    return {
        "regime": regime,
        "seed": int(seed),
        "fp_any": n_any,
        "fp_2d": n_2d,
        "questions_generated": core.compute_costs["questions_generated"],
        "rejected_candidates": len(core.rejected_candidates),
    }


def run_e2_null_batch(
    regime_seeds: Sequence[Tuple[str, int]],
    *,
    steps: int = 220,
    arm: str = "E2_A2_CORE_SYNTHESIS",
    max_workers: int = 2,
) -> Dict[str, Any]:
    workers = max(1, min(2, int(max_workers)))
    tasks = [(reg, int(s), int(steps), arm) for reg, s in regime_seeds]
    t0 = time.perf_counter()
    if workers == 1 or len(tasks) == 1:
        rows = [_null_worker(tk) for tk in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_null_worker, tasks))
    wall = round(time.perf_counter() - t0, 3)

    by_regime: Dict[str, Any] = {}
    for reg in sorted({r["regime"] for r in rows}):
        sub = [r for r in rows if r["regime"] == reg]
        k_any = sum(1 for r in sub if r["fp_any"] > 0)
        k_2d = sum(1 for r in sub if r["fp_2d"] > 0)
        by_regime[reg] = {
            "n_worlds": len(sub),
            "fp_any_worlds": k_any,
            "fp_2d_worlds": k_2d,
            "fp_any_rate": round(k_any / len(sub), 5),
            "fp_2d_rate": round(k_2d / len(sub), 5),
            "clopper_pearson_95_upper_any": clopper_pearson_one_sided_upper(k_any, len(sub)),
            "clopper_pearson_95_upper_2d": clopper_pearson_one_sided_upper(k_2d, len(sub)),
            "mean_questions": round(mean(r["questions_generated"] for r in sub), 2),
        }

    tot_any = sum(1 for r in rows if r["fp_any"] > 0)
    tot_2d = sum(1 for r in rows if r["fp_2d"] > 0)
    return {
        "n_total_worlds": len(rows),
        "total_fp_any_worlds": tot_any,
        "total_fp_2d_worlds": tot_2d,
        "overall_fp_any_rate": round(tot_any / max(1, len(rows)), 6),
        "overall_fp_2d_rate": round(tot_2d / max(1, len(rows)), 6),
        "clopper_pearson_95_upper_any": clopper_pearson_one_sided_upper(tot_any, len(rows)),
        "clopper_pearson_95_upper_2d": clopper_pearson_one_sided_upper(tot_2d, len(rows)),
        "by_regime": by_regime,
        "wall_seconds": wall,
    }
