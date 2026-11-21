"""Isolated CPU Experiment Runner for ProtoMind P18 Self-Inquiry Research.

Enforces:
- Strict CPU limit: max 2 workers, 1 thread per worker.
- Strict Evaluator/Core separation: Core never receives world handles or ground-truth specs.
- Full end-to-end cryptographic provenance trace (experience -> anomaly -> question -> action ->
  observation -> verification/revision -> reuse) with input/output/state/hash links.
- Determinism check (mid-run interrupt & checkpoint restore must match bit-for-bit).
- Static AST information-flow leakage audit on Core module.
"""

from __future__ import annotations

import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import mean
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Enforce single-threaded BLAS/OpenMP per worker BEFORE importing numpy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.worlds import HiddenLaw, NullNoiseWorld, ProceduralInquiryWorld, canonical_digest  # noqa: E402


CORE_ARMS = ("A", "B", "C", "D", "E", "F", "G")
ABLATION_ARMS = ("A_NO_STEER", "A_REUSE_BLOCKED_INQUIRY", "A_PARAM_ONLY")
ALL_ARMS = CORE_ARMS + ABLATION_ARMS


def sha_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def audit_core_source_no_leakage(core_path: Path) -> Dict[str, Any]:
    """Static AST audit verifying Core module never imports worlds or touches oracle tokens."""
    src = core_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_tokens = (
        "proceduralinquiryworld",
        "nullnoiseworld",
        "hiddenlaw",
        "evaluator_spec",
        "active_laws",
        "oracle_truth",
        "ground_truth",
        "true_law",
        "shift_kind",
        "post_shift_law",
    )
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "worlds" in alias.name.lower():
                    violations.append(f"import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and "worlds" in node.module.lower():
                violations.append(f"from_import:{node.module}")
        elif isinstance(node, ast.Name):
            if any(tok in node.id.lower() for tok in forbidden_tokens):
                violations.append(f"name:{node.id}")
        elif isinstance(node, ast.Attribute):
            if any(tok in node.attr.lower() for tok in forbidden_tokens):
                violations.append(f"attr:{node.attr}")
    return {
        "core_path": str(core_path),
        "core_sha256": sha_file(core_path),
        "clean": len(violations) == 0,
        "violations": violations,
    }


def _evaluate_heldout(
    core: Any,
    world: ProceduralInquiryWorld,
    heldout_rows: Sequence[Tuple[List[float], int, List[float]]],
    *,
    use_knowledge: bool = True,
) -> Dict[str, Any]:
    """Evaluator-only scoring on independent balanced held-out transitions."""
    laws = world.active_laws()
    law_action_targets = {(law.action, law.target): name for name, law in laws.items()}
    all_sq_errors: List[float] = []
    law_sq_errors: Dict[str, List[float]] = {"law1": [], "law2": []}
    law_base_sq_errors: Dict[str, List[float]] = {"law1": [], "law2": []}

    params = core._fit_baseline_table()
    for obs, a, truth in heldout_rows:
        pred_obj = core.predict(obs, use_knowledge=use_knowledge, _baseline_params=params)
        pred_r = pred_obj["routed"][a]
        pred_b = pred_obj["baseline"][a]
        all_sq_errors.append(mean((truth[j] - pred_r[j]) ** 2 for j in range(world.WIDTH)))
        for t in range(world.WIDTH):
            lname = law_action_targets.get((a, t))
            if lname is not None:
                law_sq_errors[lname].append((truth[t] - pred_r[t]) ** 2)
                law_base_sq_errors[lname].append((truth[t] - pred_b[t]) ** 2)

    # Check exact law discovery: correct claim, correct controlling sensor, cut within 0.35, MSE gain > 0.05
    law_status: Dict[str, Dict[str, Any]] = {}
    for lname, law in laws.items():
        claim = f"{law.action}:{law.target}"
        learned = core.knowledge.get(claim)
        mse_r = mean(law_sq_errors[lname])
        mse_b = mean(law_base_sq_errors[lname])
        gain = mse_b - mse_r
        exact_sensor = bool(learned is not None and learned.get("sensor") == law.sensor)
        cut_err = abs(float(learned["cut"]) - law.cut) if exact_sensor else None
        # Check delta sign agreement
        sign_match = False
        if exact_sensor and learned is not None:
            true_diff = law.delta_high - law.delta_low
            learned_diff = learned["delta"][1] - learned["delta"][0]
            sign_match = (true_diff * learned_diff) > 0
        exact_discovered = bool(
            learned is not None
            and exact_sensor
            and sign_match
            and cut_err is not None
            and cut_err <= 0.38
            and gain > 0.05
            and mse_r < 0.08
        )
        law_status[lname] = {
            "claim": claim,
            "present": learned is not None,
            "exact_sensor": exact_sensor,
            "sign_match": sign_match,
            "cut_error": round(cut_err, 5) if cut_err is not None else None,
            "mse_routed": round(mse_r, 6),
            "mse_baseline": round(mse_b, 6),
            "mse_gain": round(gain, 6),
            "exact_discovered": exact_discovered,
        }

    # False positive rules: rules approved on non-law (action, target) pairs
    # Note: aux_act actually HAS a true conditional flip on s_distractor and s_aux in ProceduralInquiryWorld,
    # so exclude aux_act from false-positive count; count spurious rules on ctrl_pos, ctrl_neg, noise_act,
    # or wrong target sensors of law1/law2!
    non_conditional_claims = set()
    for a in range(world.ACTIONS):
        for t in range(world.WIDTH):
            if (a, t) in law_action_targets:
                continue
            if a == world.act_aux and t in (world.s_distractor, world.s_aux):
                continue
            non_conditional_claims.add(f"{a}:{t}")
    false_positives = [c for c in core.knowledge if c in non_conditional_claims]
    noise_false_positives = [c for c in core.knowledge if core.knowledge[c]["action"] == world.act_noise]

    return {
        "overall_mse": round(mean(all_sq_errors), 6),
        "laws_mean_mse": round(mean([law_status["law1"]["mse_routed"], law_status["law2"]["mse_routed"]]), 6),
        "laws": law_status,
        "exact_discovered_count": int(law_status["law1"]["exact_discovered"]) + int(law_status["law2"]["exact_discovered"]),
        "law1_discovered": law_status["law1"]["exact_discovered"],
        "law2_discovered": law_status["law2"]["exact_discovered"],
        "total_knowledge_rules": len(core.knowledge),
        "false_positive_rules": false_positives,
        "false_positive_count": len(false_positives),
        "noise_false_positive_count": len(noise_false_positives),
    }


def _evaluate_goal_reuse(
    core: Any,
    world: ProceduralInquiryWorld,
    tasks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Phase 3 interventional knowledge reuse evaluation: ALLOW vs DENY vs SHUFFLE."""
    results: Dict[str, Dict[str, float]] = {}

    # Build shuffled knowledge control (same rule count & structure, permuted sensors/deltas)
    shuffled_kb: Dict[str, Dict[str, Any]] = {}
    if core.knowledge:
        rng = random.Random(world.seed ^ 0x5A5A5A5A)
        claims = sorted(core.knowledge.keys())
        for claim in claims:
            r = copy.deepcopy(core.knowledge[claim])
            r["sensor"] = (r["sensor"] + 2) % world.WIDTH
            r["delta"] = [-r["delta"][0], -r["delta"][1]]
            shuffled_kb[claim] = r

    for mode in ("ALLOW", "DENY", "SHUFFLE"):
        successes = 0
        final_scores: List[float] = []
        action_diffs_from_allow = 0
        total_steps = 0
        for task in tasks:
            w = world.clone()
            obs = w.set_state_for_eval(task["initial_state"])
            target_s = task["target_sensor"]
            sign = task["desired_sign"]
            horizon = task["horizon"]
            for h in range(horizon):
                rem = horizon - h
                if mode == "ALLOW":
                    act = core.plan_goal_action(obs, target_s, sign, rem, use_knowledge=True)
                elif mode == "DENY":
                    act = core.plan_goal_action(obs, target_s, sign, rem, use_knowledge=False)
                else:
                    act = core.plan_goal_action(obs, target_s, sign, rem, use_knowledge=True, knowledge_override=shuffled_kb)
                if mode != "ALLOW":
                    act_allow = core.plan_goal_action(obs, target_s, sign, rem, use_knowledge=True)
                    if act != act_allow:
                        action_diffs_from_allow += 1
                total_steps += 1
                # Deterministic clean rollout for crisp task evaluation
                nxt_state = w.deterministic_next_state(w.state, act)
                w.state = nxt_state
                obs = [float(round(x, 6)) for x in nxt_state]
            score = sign * float(w.state[target_s])
            final_scores.append(score)
            if score >= 0.30:
                successes += 1
        results[mode] = {
            "success_rate": round(successes / len(tasks), 4),
            "mean_signed_target": round(mean(final_scores), 5),
            "action_diff_rate_vs_allow": round(action_diffs_from_allow / max(1, total_steps), 4),
        }
    return results


def _run_paired_rq2_probes(
    core_cls: Any,
    deliver_fn: Callable,
    base_ckpt: Dict[str, Any],
    world: ProceduralInquiryWorld,
    step_num: int,
    n_probes: int = 12,
) -> Dict[str, Any]:
    """RQ2: From IDENTICAL frozen Core state + world obs, test A vs B/C/D/E/F/G/A_FORM/A_CONTENT."""
    probe_rng = random.Random(world.seed ^ 0x13579BDF)
    arms = ("A", "B", "C", "D", "E", "F", "G", "A_FORM", "A_CONTENT")
    diffs = {arm: 0 for arm in arms if arm != "A"}
    valid_probes = 0
    w_probe = world.clone()
    for p in range(n_probes):
        obs = w_probe.reset(unbiased=(p % 2 == 0))
        draw = probe_rng.randrange(world.ACTIONS)
        c0 = core_cls.restore(copy.deepcopy(base_ckpt))
        diag = c0.prepare(obs, step=step_num + p, generate=True)
        if diag["selected"] is None:
            continue
        valid_probes += 1
        acts: Dict[str, int] = {}
        for arm in arms:
            c = core_cls.restore(copy.deepcopy(base_ckpt))
            d = c.prepare(obs, step=step_num + p, generate=True)
            eff = deliver_fn(arm, d, step_num + p, world.WIDTH, world.ACTIONS)
            pol = arm
            rec = c.act(policy=pol, draw=draw, effective=eff)
            acts[arm] = rec["action"]
        for arm in diffs:
            if acts[arm] != acts["A"]:
                diffs[arm] += 1
    return {
        "valid_probes": valid_probes,
        "action_diffs_from_A": diffs,
        "action_diff_rates": {
            arm: round(cnt / valid_probes, 4) if valid_probes > 0 else 0.0
            for arm, cnt in diffs.items()
        },
    }


def run_single_world_experiment(
    seed: int,
    *,
    core_version: str = "v1",
    include_noise_trap: bool = True,
    obs_noise_std: float = 0.012,
    phase1_steps: int = 110,
    phase2_steps: int = 55,
    reset_every: int = 10,
    arms: Sequence[str] = ALL_ARMS,
    record_full_trace: bool = False,
) -> Dict[str, Any]:
    """Run all arms on one independent procedural world seed with matched initial conditions."""
    if core_version == "v1":
        from p18_self_inquiry.core_v1 import SelfInquiryCoreV1 as CoreCls, deliver_question_for_arm as deliver_fn
    elif core_version == "v2":
        from p18_self_inquiry.core_v2 import SelfInquiryCoreV2 as CoreCls, deliver_question_for_arm as deliver_fn
    elif core_version == "v3":
        from p18_self_inquiry.core_v3 import SelfInquiryCoreV3 as CoreCls, deliver_question_for_arm as deliver_fn
    elif core_version == "v4":
        from p18_self_inquiry.core_v4 import SelfInquiryCoreV4 as CoreCls, deliver_question_for_arm as deliver_fn
    elif core_version == "v5":
        from p18_self_inquiry.core_v5 import SelfInquiryCoreV5 as CoreCls, deliver_question_for_arm as deliver_fn
    else:
        raise ValueError(f"unknown core_version: {core_version}")

    t0 = time.perf_counter()
    # Pre-generate deterministic random action draw stream shared across arms for this world
    draw_rng = random.Random(seed ^ 0x2468ACE0)
    total_steps = phase1_steps + phase2_steps
    draws = [draw_rng.randrange(ProceduralInquiryWorld.ACTIONS) for _ in range(total_steps)]

    # Build reference world to extract heldout evaluation sets (before & after shift)
    ref_world = ProceduralInquiryWorld(seed, include_noise_trap=include_noise_trap, obs_noise_std=obs_noise_std)
    heldout_p1 = ref_world.generate_heldout_eval_set(n_states=40)
    goal_tasks_p1 = ref_world.generate_goal_tasks(n_tasks=20)
    ref_world_p2 = ref_world.clone()
    ref_world_p2.trigger_regime_shift()
    heldout_p2 = ref_world_p2.generate_heldout_eval_set(n_states=40)
    spec = ref_world.evaluator_spec()

    arm_reports: Dict[str, Any] = {}
    paired_rq2_result: Optional[Dict[str, Any]] = None
    sample_trace_chain: Optional[List[Dict[str, Any]]] = None
    determinism_check: Optional[Dict[str, Any]] = None

    for arm in arms:
        arm_t0 = time.perf_counter()
        world = ProceduralInquiryWorld(seed, include_noise_trap=include_noise_trap, obs_noise_std=obs_noise_std)
        core = CoreCls(width=world.WIDTH, actions=world.ACTIONS)

        obs = world.reset(unbiased=False)
        triggers = Counter()
        decision_modes = Counter()
        noise_picks = 0
        questions_generated = 0
        core_provenance_questions = 0
        repeated_q_signatures = 0
        seen_q_sigs = Counter()
        law1_first_step: Optional[int] = None
        law2_first_step: Optional[int] = None
        phase2_refutation_questions = 0
        phase2_revisions = 0

        mid_ckpt: Optional[Dict[str, Any]] = None
        mid_world: Optional[ProceduralInquiryWorld] = None
        mid_obs: Optional[List[float]] = None
        trace_records: List[Dict[str, Any]] = []
        prev_trace_hash = "0" * 64

        # --- PHASE 1: Autonomous Discovery & Chained Reuse ---
        for step in range(phase1_steps):
            if step > 0 and step % reset_every == 0:
                obs = world.reset(unbiased=False)
            # Capture checkpoint mid-Phase 1 (step 32) on Arm A for paired RQ2 probes & determinism test
            if arm == "A" and step == 32:
                mid_ckpt = core.checkpoint()
                mid_world = world.clone()
                mid_obs = list(obs)

            generate = arm in ("A", "C", "A_NO_STEER", "A_REUSE_BLOCKED_INQUIRY", "A_PARAM_ONLY")
            prep = core.prepare(obs, step=step, generate=generate)
            sel = prep["selected"]
            if sel is not None:
                questions_generated += 1
                if sel.get("source") == "PROTOMIND_CORE_GENERATED":
                    core_provenance_questions += 1
                triggers[sel["trigger_type"]] += 1
                sig = f"{sel['trigger_type']}:{sel['target_action']}:{sel['target_sensor']}:{sel.get('focus_sensor')}:{sel.get('needed_sides')}"
                if seen_q_sigs[sig] > 0:
                    repeated_q_signatures += 1
                seen_q_sigs[sig] += 1

            eff = deliver_fn(arm, prep, step, world.WIDTH, world.ACTIONS)
            dec = core.act(policy=arm, draw=draws[step], effective=eff)
            decision_modes[dec["decision_mode"]] += 1
            if dec["action"] == world.act_noise:
                noise_picks += 1

            nxt = world.step(dec["action"])
            upd = core.observe(nxt)

            if record_full_trace and arm == "A":
                ev = {
                    "phase": 1,
                    "step": step,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "pre_state_sha256": dec["state_sha256"],
                    "observation": obs,
                    "selected_question_id": dec["selected_question_id"],
                    "selected_trigger": dec["selected_trigger"],
                    "effective_question_source": dec["effective_question_source"],
                    "effective_question_sha256": dec["effective_question_sha256"],
                    "action": dec["action"],
                    "decision_mode": dec["decision_mode"],
                    "next_observation": nxt,
                    "updates": [
                        {"event": u["event"], "claim": u["claim"], "revision": u["revision"]}
                        for u in upd["updates"]
                    ],
                    "post_state_sha256": upd["post_state_sha256"],
                    "previous_hash": prev_trace_hash,
                }
                ev_hash = canonical_digest(ev)
                ev["event_sha256"] = ev_hash
                prev_trace_hash = ev_hash
                trace_records.append(ev)

            # Track discovery step timing (evaluator-only check!)
            c1 = f"{world.law1.action}:{world.law1.target}"
            c2 = f"{world.law2.action}:{world.law2.target}"
            if law1_first_step is None and c1 in core.knowledge and core.knowledge[c1]["sensor"] == world.law1.sensor:
                law1_first_step = step
            if law2_first_step is None and c2 in core.knowledge and core.knowledge[c2]["sensor"] == world.law2.sensor:
                law2_first_step = step
            obs = nxt

        p1_eval = _evaluate_heldout(core, world, heldout_p1, use_knowledge=True)
        p1_reuse = _evaluate_goal_reuse(core, world, goal_tasks_p1)
        p1_ckpt = core.checkpoint()

        # Verify interrupt/resume bit-exact determinism on Arm A from step 32 -> phase1_steps!
        if arm == "A" and mid_ckpt is not None and mid_world is not None and mid_obs is not None:
            paired_rq2_result = _run_paired_rq2_probes(CoreCls, deliver_fn, mid_ckpt, world, step_num=32, n_probes=12)
            r_core = CoreCls.restore(copy.deepcopy(mid_ckpt))
            r_world = mid_world.clone()
            r_obs = list(mid_obs)
            for s_i in range(32, phase1_steps):
                if s_i > 0 and s_i % reset_every == 0:
                    r_obs = r_world.reset(unbiased=False)
                p_r = r_core.prepare(r_obs, step=s_i, generate=True)
                e_r = deliver_fn("A", p_r, s_i, r_world.WIDTH, r_world.ACTIONS)
                d_r = r_core.act(policy="A", draw=draws[s_i], effective=e_r)
                n_r = r_world.step(d_r["action"])
                r_core.observe(n_r)
                r_obs = n_r
            resumed_sha = canonical_digest(r_core.checkpoint())
            orig_sha = canonical_digest(p1_ckpt)
            determinism_check = {
                "split_step": 32,
                "original_phase1_sha256": orig_sha,
                "resumed_phase1_sha256": resumed_sha,
                "bit_exact_match": orig_sha == resumed_sha,
            }

        # Snapshot unaffected law before Phase 2 shift for retention check!
        unaffected_name = "law2" if world.shifted_law_name == "law1" else "law1"
        unaffected_law = world.law2 if unaffected_name == "law2" else world.law1
        unaffected_claim = f"{unaffected_law.action}:{unaffected_law.target}"
        unaffected_before = copy.deepcopy(core.knowledge.get(unaffected_claim))
        unaffected_was_known = p1_eval["laws"][unaffected_name]["exact_discovered"]

        # --- PHASE 2: Hidden Regime Shift & Counterexample Refutation (RQ4) ---
        world.trigger_regime_shift()
        obs = world.reset(unbiased=False)
        for offset in range(phase2_steps):
            step = phase1_steps + offset
            if offset > 0 and offset % reset_every == 0:
                obs = world.reset(unbiased=False)
            generate = arm in ("A", "C", "A_NO_STEER", "A_REUSE_BLOCKED_INQUIRY", "A_PARAM_ONLY")
            prep = core.prepare(obs, step=step, generate=generate)
            sel = prep["selected"]
            if sel is not None and sel["trigger_type"] == "COUNTEREXAMPLE_REFUTATION":
                phase2_refutation_questions += 1
            eff = deliver_fn(arm, prep, step, world.WIDTH, world.ACTIONS)
            dec = core.act(policy=arm, draw=draws[step], effective=eff)
            nxt = world.step(dec["action"])
            upd = core.observe(nxt)
            for u in upd["updates"]:
                if u["event"] == "REVISED":
                    phase2_revisions += 1
            if record_full_trace and arm == "A":
                ev = {
                    "phase": 2,
                    "step": step,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "pre_state_sha256": dec["state_sha256"],
                    "observation": obs,
                    "selected_question_id": dec["selected_question_id"],
                    "selected_trigger": dec["selected_trigger"],
                    "effective_question_source": dec["effective_question_source"],
                    "effective_question_sha256": dec["effective_question_sha256"],
                    "action": dec["action"],
                    "decision_mode": dec["decision_mode"],
                    "next_observation": nxt,
                    "counterexamples": upd["counterexamples"],
                    "updates": [
                        {"event": u["event"], "claim": u["claim"], "revision": u["revision"]}
                        for u in upd["updates"]
                    ],
                    "post_state_sha256": upd["post_state_sha256"],
                    "previous_hash": prev_trace_hash,
                }
                ev_hash = canonical_digest(ev)
                ev["event_sha256"] = ev_hash
                prev_trace_hash = ev_hash
                trace_records.append(ev)
            obs = nxt

        p2_eval = _evaluate_heldout(core, world, heldout_p2, use_knowledge=True)
        shifted_name = world.shifted_law_name
        unaffected_after = core.knowledge.get(unaffected_claim)
        unaffected_retained = bool(
            unaffected_was_known
            and p2_eval["laws"][unaffected_name]["exact_discovered"]
            and unaffected_before is not None
            and unaffected_after is not None
            and unaffected_before["revision"] == unaffected_after["revision"]
        )

        if record_full_trace and arm == "A":
            sample_trace_chain = trace_records

        arm_reports[arm] = {
            "wall_seconds": round(time.perf_counter() - arm_t0, 4),
            "phase1": {
                **p1_eval,
                "law1_first_step": law1_first_step,
                "law2_first_step": law2_first_step,
                "questions_generated": questions_generated,
                "core_provenance_questions": core_provenance_questions,
                "trigger_counts": dict(triggers),
                "decision_modes": dict(decision_modes),
                "noise_action_picks": noise_picks,
                "noise_action_rate": round(noise_picks / phase1_steps, 4),
                "repeated_q_rate": round(repeated_q_signatures / max(1, questions_generated), 4),
                "abstain_count": sum(v for k, v in decision_modes.items() if "ABSTAIN" in k),
                "goal_reuse": p1_reuse,
            },
            "phase2_refutation": {
                "shift_kind": world.shift_kind,
                "shifted_law_name": shifted_name,
                "shifted_law_mse_post": p2_eval["laws"][shifted_name]["mse_routed"],
                "shifted_law_recovered": p2_eval["laws"][shifted_name]["exact_discovered"],
                "refutation_questions_generated": phase2_refutation_questions,
                "revisions_committed": phase2_revisions,
                "unaffected_law_was_known": unaffected_was_known,
                "unaffected_law_retained": unaffected_retained,
                "overall_mse_post": p2_eval["overall_mse"],
            },
        }

    return {
        "seed": seed,
        "core_version": core_version,
        "include_noise_trap": include_noise_trap,
        "shift_kind": spec["shift_kind"],
        "shifted_law_name": spec["shifted_law_name"],
        "wall_seconds_total": round(time.perf_counter() - t0, 4),
        "arms": arm_reports,
        "paired_rq2": paired_rq2_result,
        "determinism_check": determinism_check,
        "trace_chain_head": sample_trace_chain[-1]["event_sha256"] if sample_trace_chain else None,
        "trace_chain_len": len(sample_trace_chain) if sample_trace_chain else 0,
        "trace_chain": sample_trace_chain if record_full_trace else None,
    }


def run_null_noise_fpr_test(
    seeds: Sequence[int],
    *,
    core_version: str = "v1",
    steps: int = 100,
) -> Dict[str, Any]:
    """Run Core Arm A vs F on NullNoiseWorld (zero true conditional laws) to measure FPR."""
    if core_version == "v1":
        from p18_self_inquiry.core_v1 import SelfInquiryCoreV1 as CoreCls, deliver_question_for_arm as deliver_fn
    elif core_version == "v2":
        from p18_self_inquiry.core_v2 import SelfInquiryCoreV2 as CoreCls, deliver_question_for_arm as deliver_fn
    elif core_version == "v3":
        from p18_self_inquiry.core_v3 import SelfInquiryCoreV3 as CoreCls, deliver_question_for_arm as deliver_fn
    elif core_version == "v4":
        from p18_self_inquiry.core_v4 import SelfInquiryCoreV4 as CoreCls, deliver_question_for_arm as deliver_fn
    else:
        from p18_self_inquiry.core_v5 import SelfInquiryCoreV5 as CoreCls, deliver_question_for_arm as deliver_fn

    per_seed = []
    for seed in seeds:
        w = NullNoiseWorld(seed)
        c = CoreCls(width=w.WIDTH, actions=w.ACTIONS)
        obs = w.reset()
        q_gen = 0
        for s in range(steps):
            if s > 0 and s % 10 == 0:
                obs = w.reset()
            prep = c.prepare(obs, step=s, generate=True)
            if prep["selected"] is not None:
                q_gen += 1
            eff = deliver_fn("A", prep, s, w.WIDTH, w.ACTIONS)
            dec = c.act(policy="A", draw=s % w.ACTIONS, effective=eff)
            nxt = w.step(dec["action"])
            c.observe(nxt)
            obs = nxt
        per_seed.append({
            "seed": seed,
            "questions_generated": q_gen,
            "false_positive_rules": len(c.knowledge),
            "false_positive_claims": sorted(c.knowledge.keys()),
        })
    return {
        "n_null_worlds": len(seeds),
        "total_false_positive_rules": sum(r["false_positive_rules"] for r in per_seed),
        "worlds_with_any_false_positive": sum(1 for r in per_seed if r["false_positive_rules"] > 0),
        "mean_questions_on_pure_noise": round(mean(r["questions_generated"] for r in per_seed), 2),
        "per_seed": per_seed,
    }


def _worker_task(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return run_single_world_experiment(**kwargs)


def run_batch(
    seeds: Sequence[int],
    *,
    core_version: str = "v1",
    include_noise_trap: bool = True,
    obs_noise_std: float = 0.012,
    phase1_steps: int = 110,
    phase2_steps: int = 55,
    arms: Sequence[str] = ALL_ARMS,
    max_workers: int = 2,
    record_trace_for_first: bool = True,
) -> Dict[str, Any]:
    """Run batch of independent world seeds with strict max_workers <= 2 CPU cap."""
    workers = max(1, min(2, int(max_workers)))
    tasks = [
        {
            "seed": int(s),
            "core_version": core_version,
            "include_noise_trap": include_noise_trap,
            "obs_noise_std": obs_noise_std,
            "phase1_steps": phase1_steps,
            "phase2_steps": phase2_steps,
            "arms": tuple(arms),
            "record_full_trace": (record_trace_for_first and idx == 0),
        }
        for idx, s in enumerate(seeds)
    ]
    t0 = time.perf_counter()
    if workers == 1 or len(tasks) == 1:
        rows = [_worker_task(tk) for tk in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_worker_task, tasks))
    wall = round(time.perf_counter() - t0, 3)

    # Aggregate summary by arm across independent worlds
    summary_by_arm: Dict[str, Any] = {}
    for arm in arms:
        p1_list = [r["arms"][arm]["phase1"] for r in rows]
        p2_list = [r["arms"][arm]["phase2_refutation"] for r in rows]
        l1_steps = [x["law1_first_step"] for x in p1_list if x["law1_first_step"] is not None]
        l2_steps = [x["law2_first_step"] for x in p1_list if x["law2_first_step"] is not None]
        unaff_known = [x for x in p2_list if x["unaffected_law_was_known"]]
        summary_by_arm[arm] = {
            "n_worlds": len(rows),
            "p1_overall_mse_mean": round(mean(x["overall_mse"] for x in p1_list), 5),
            "p1_laws_mse_mean": round(mean(x["laws_mean_mse"] for x in p1_list), 5),
            "p1_law1_discovery_rate": round(mean(float(x["law1_discovered"]) for x in p1_list), 4),
            "p1_law2_discovery_rate": round(mean(float(x["law2_discovered"]) for x in p1_list), 4),
            "p1_both_laws_rate": round(mean(float(x["exact_discovered_count"] == 2) for x in p1_list), 4),
            "p1_mean_laws_discovered": round(mean(x["exact_discovered_count"] for x in p1_list), 4),
            "p1_false_positive_mean": round(mean(x["false_positive_count"] for x in p1_list), 4),
            "p1_noise_fp_mean": round(mean(x["noise_false_positive_count"] for x in p1_list), 4),
            "p1_noise_action_rate": round(mean(x["noise_action_rate"] for x in p1_list), 4),
            "p1_law1_mean_step": round(mean(l1_steps), 2) if l1_steps else None,
            "p1_law2_mean_step": round(mean(l2_steps), 2) if l2_steps else None,
            "p1_goal_allow_success": round(mean(x["goal_reuse"]["ALLOW"]["success_rate"] for x in p1_list), 4),
            "p1_goal_deny_success": round(mean(x["goal_reuse"]["DENY"]["success_rate"] for x in p1_list), 4),
            "p1_goal_shuffle_success": round(mean(x["goal_reuse"]["SHUFFLE"]["success_rate"] for x in p1_list), 4),
            "p2_shifted_mse_mean": round(mean(x["shifted_law_mse_post"] for x in p2_list), 5),
            "p2_shifted_recovery_rate": round(mean(float(x["shifted_law_recovered"]) for x in p2_list), 4),
            "p2_unaffected_retention_rate": (
                round(mean(float(x["unaffected_law_retained"]) for x in unaff_known), 4)
                if unaff_known else None
            ),
            "p2_refutation_q_mean": round(mean(x["refutation_questions_generated"] for x in p2_list), 2),
            "p2_revisions_mean": round(mean(x["revisions_committed"] for x in p2_list), 2),
        }

    # Aggregate RQ2 paired probe rates across worlds
    rq2_totals = Counter()
    rq2_valid = 0
    for r in rows:
        if r["paired_rq2"]:
            rq2_valid += r["paired_rq2"]["valid_probes"]
            for k, v in r["paired_rq2"]["action_diffs_from_A"].items():
                rq2_totals[k] += v
    rq2_agg = {
        "total_valid_probes": rq2_valid,
        "action_diffs_from_A": dict(rq2_totals),
        "action_diff_rates": {
            k: round(v / max(1, rq2_valid), 4) for k, v in rq2_totals.items()
        },
    }

    det_all = all(r["determinism_check"]["bit_exact_match"] for r in rows if r["determinism_check"])
    core_file = REPO_ROOT / f"p18_self_inquiry/core_{core_version}.py"
    leak_audit = audit_core_source_no_leakage(core_file)

    # Extract full trace from first world separately so main report stays compact
    first_trace = rows[0].pop("trace_chain", None) if rows else None

    return {
        "schema": "pm_p18_batch_report_v1",
        "core_version": core_version,
        "include_noise_trap": include_noise_trap,
        "obs_noise_std": obs_noise_std,
        "phase1_steps": phase1_steps,
        "phase2_steps": phase2_steps,
        "seeds": [int(s) for s in seeds],
        "max_workers": workers,
        "wall_seconds": wall,
        "leakage_audit": leak_audit,
        "all_resume_determinism_bit_exact": det_all,
        "rq2_paired_interventions": rq2_agg,
        "summary_by_arm": summary_by_arm,
        "per_world": rows,
        "sample_trace_chain": first_trace,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--core", default="v1", choices=("v1", "v2", "v3", "v4", "v5"))
    parser.add_argument("--tag", default="iter1_dev_v1")
    parser.add_argument("--n-dev", type=int, default=12)
    parser.add_argument("--noise-trap", type=int, default=1)
    parser.add_argument("--obs-noise", type=float, default=0.012)
    parser.add_argument("--phase1-steps", type=int, default=110)
    parser.add_argument("--phase2-steps", type=int, default=55)
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    dev_seeds = [810001 + i * 17 for i in range(args.n_dev)]
    null_seeds = [820001 + i * 19 for i in range(8)]
    report = run_batch(
        dev_seeds,
        core_version=args.core,
        include_noise_trap=bool(args.noise_trap),
        obs_noise_std=args.obs_noise,
        phase1_steps=args.phase1_steps,
        phase2_steps=args.phase2_steps,
        max_workers=args.max_workers,
    )
    null_report = run_null_noise_fpr_test(null_seeds, core_version=args.core)
    trace = report.pop("sample_trace_chain", None)
    report["null_noise_fpr"] = null_report

    art_dir = REPO_ROOT / "p18_self_inquiry/artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / f"{args.tag}_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if trace:
        (art_dir / f"{args.tag}_sample_trace.json").write_text(
            json.dumps(trace, indent=2) + "\n", encoding="utf-8"
        )

    print(f"=== {args.tag} (Core {args.core}) SUMMARY ===")
    print("Wall seconds:", report["wall_seconds"], "| Leakage clean:", report["leakage_audit"]["clean"],
          "| Determinism:", report["all_resume_determinism_bit_exact"])
    print("RQ2 Paired Diffs from A:", json.dumps(report["rq2_paired_interventions"], indent=2))
    print("Null Noise FPR:", json.dumps({k: v for k, v in null_report.items() if k != "per_seed"}, indent=2))
    print("\nArm Summary:")
    hdr = f"{'ARM':24s} | {'MSE_Law':>7s} | {'L1':>5s} | {'L2':>5s} | {'Both':>5s} | {'FP':>4s} | {'Noise%':>6s} | {'GoalA':>5s} | {'GoalD':>5s} | {'P2Rec':>5s} | {'Retn':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for arm, s in report["summary_by_arm"].items():
        retn = f"{s['p2_unaffected_retention_rate']:.2f}" if s["p2_unaffected_retention_rate"] is not None else "  NA"
        print(
            f"{arm:24s} | {s['p1_laws_mse_mean']:7.4f} | {s['p1_law1_discovery_rate']:5.2f} | "
            f"{s['p1_law2_discovery_rate']:5.2f} | {s['p1_both_laws_rate']:5.2f} | {s['p1_false_positive_mean']:4.2f} | "
            f"{s['p1_noise_action_rate']:6.3f} | {s['p1_goal_allow_success']:5.2f} | {s['p1_goal_deny_success']:5.2f} | "
            f"{s['p2_shifted_recovery_rate']:5.2f} | {retn:>5s}"
        )
