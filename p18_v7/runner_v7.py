"""Isolated CPU Experiment Runner for P18-v7 (Gate 0 + H1–H4 full suite).

Key upgrades over v6 runner:
  - Tracks Safe Discovery Yield (valid laws discovered with 0 false positives) explicitly.
  - Evaluates fair, non-starving question-free baselines H_STRONG and I_STRONG.
  - Includes all 5-stage H4 natural-reuse ablations (BLOCK_ALL, BLOCK_QGEN, BLOCK_STEER, REPLACE_WRONG).
  - Aggregates H3 paired probes STRICTLY at the independent-world level (world mean diff rate,
    never treating repeated probes inside one world as independent samples!).
  - Supports both Standard NullNoiseWorld batch and 6-Regime AdversarialNullWorld robustness batch.
  - Enforces max 2 workers, 1 thread per worker, static AST no-leakage audit, and bit-exact resume.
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

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.worlds import NullNoiseWorld, ProceduralInquiryWorld, canonical_digest  # noqa: E402
from p18_v7.adversarial_nulls import ADVERSARIAL_REGIMES, AdversarialNullWorld  # noqa: E402

V7_CORE_ARMS = ("A", "B", "C1", "C2", "D", "E", "F", "G", "H_STRONG", "I_STRONG")
V7_ABLATION_ARMS = (
    "A_NO_STEER",
    "A_REUSE_BLOCK_ALL",
    "A_REUSE_BLOCK_QGEN",
    "A_REUSE_BLOCK_STEER",
    "A_REUSE_REPLACE_WRONG",
    "A_PARAM_ONLY",
)
V7_ALL_ARMS = V7_CORE_ARMS + V7_ABLATION_ARMS


def sha_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def audit_v7_core_no_leakage(core_path: Path) -> Dict[str, Any]:
    src = core_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = (
        "proceduralinquiryworld",
        "nullnoiseworld",
        "adversarialnullworld",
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
            for a in node.names:
                if "worlds" in a.name.lower() or "adversarial" in a.name.lower():
                    violations.append(f"import:{a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and ("worlds" in node.module.lower() or "adversarial" in node.module.lower()):
                violations.append(f"from_import:{node.module}")
        elif isinstance(node, ast.Name):
            if any(tok in node.id.lower() for tok in forbidden):
                violations.append(f"name:{node.id}")
        elif isinstance(node, ast.Attribute):
            if any(tok in node.attr.lower() for tok in forbidden):
                violations.append(f"attr:{node.attr}")
    return {
        "core_path": str(core_path),
        "core_sha256": sha_file(core_path),
        "clean": len(violations) == 0,
        "violations": violations,
    }


def _load_core_v7(core_version: str):
    if core_version == "v7_1":
        from p18_v7.core_v7_1 import SelfInquiryCoreV7 as CoreCls, deliver_question_v7 as deliver_fn
        return CoreCls, deliver_fn, REPO_ROOT / "p18_v7/core_v7_1.py"
    if core_version == "v7_2":
        from p18_v7.core_v7_2 import SelfInquiryCoreV7 as CoreCls, deliver_question_v7 as deliver_fn
        return CoreCls, deliver_fn, REPO_ROOT / "p18_v7/core_v7_2.py"
    raise ValueError(f"unknown core_version: {core_version}")


def _evaluate_heldout(
    core: Any,
    world: ProceduralInquiryWorld,
    heldout_rows: Sequence[Tuple[List[float], int, List[float]]],
) -> Dict[str, Any]:
    laws = world.active_laws()
    law_action_targets = {(law.action, law.target): name for name, law in laws.items()}
    all_sq_errors: List[float] = []
    law_sq_errors: Dict[str, List[float]] = {"law1": [], "law2": []}
    law_base_sq_errors: Dict[str, List[float]] = {"law1": [], "law2": []}

    params = core._fit_baseline_table()
    for obs, a, truth in heldout_rows:
        pred_obj = core.predict(obs, use_knowledge=True, _baseline_params=params)
        pred_r = pred_obj["routed"][a]
        pred_b = pred_obj["baseline"][a]
        all_sq_errors.append(mean((truth[j] - pred_r[j]) ** 2 for j in range(world.WIDTH)))
        for t in range(world.WIDTH):
            lname = law_action_targets.get((a, t))
            if lname is not None:
                law_sq_errors[lname].append((truth[t] - pred_r[t]) ** 2)
                law_base_sq_errors[lname].append((truth[t] - pred_b[t]) ** 2)

    law_status: Dict[str, Dict[str, Any]] = {}
    for lname, law in laws.items():
        claim = f"{law.action}:{law.target}"
        learned = core.knowledge.get(claim)
        active = learned is not None and learned.get("status", "ACTIVE") != "RETRACTED"
        mse_r = mean(law_sq_errors[lname])
        mse_b = mean(law_base_sq_errors[lname])
        gain = mse_b - mse_r
        exact_sensor = bool(active and learned.get("sensor") == law.sensor)
        cut_err = abs(float(learned["cut"]) - law.cut) if exact_sensor else None
        sign_match = False
        if exact_sensor and learned is not None:
            sign_match = ((law.delta_high - law.delta_low) * (learned["delta"][1] - learned["delta"][0])) > 0
        exact_discovered = bool(
            active
            and exact_sensor
            and sign_match
            and cut_err is not None
            and cut_err <= 0.38
            and gain > 0.05
            and mse_r < 0.08
        )
        law_status[lname] = {
            "claim": claim,
            "present_active": active,
            "exact_sensor": exact_sensor,
            "sign_match": sign_match,
            "cut_error": round(cut_err, 5) if cut_err is not None else None,
            "mse_routed": round(mse_r, 6),
            "mse_baseline": round(mse_b, 6),
            "mse_gain": round(gain, 6),
            "exact_discovered": exact_discovered,
        }

    non_conditional_claims = set()
    for a in range(world.ACTIONS):
        for t in range(world.WIDTH):
            if (a, t) in law_action_targets:
                continue
            if a == world.act_aux and t in (world.s_distractor, world.s_aux):
                continue
            non_conditional_claims.add(f"{a}:{t}")
    active_claims = [c for c, r in core.knowledge.items() if r.get("status", "ACTIVE") != "RETRACTED"]
    false_positives = [c for c in active_claims if c in non_conditional_claims]
    disc_cnt = int(law_status["law1"]["exact_discovered"]) + int(law_status["law2"]["exact_discovered"])
    fp_cnt = len(false_positives)
    return {
        "overall_mse": round(mean(all_sq_errors), 6),
        "laws_mean_mse": round(mean([law_status["law1"]["mse_routed"], law_status["law2"]["mse_routed"]]), 6),
        "law1_mse": law_status["law1"]["mse_routed"],
        "law2_mse": law_status["law2"]["mse_routed"],
        "laws": law_status,
        "exact_discovered_count": disc_cnt,
        "law1_discovered": law_status["law1"]["exact_discovered"],
        "law2_discovered": law_status["law2"]["exact_discovered"],
        "safe_yield_ge1": bool(disc_cnt >= 1 and fp_cnt == 0),
        "safe_yield_both": bool(disc_cnt == 2 and fp_cnt == 0),
        "active_knowledge_rules": len(active_claims),
        "false_positive_rules": false_positives,
        "false_positive_count": fp_cnt,
    }


def _evaluate_goal_reuse(core: Any, world: ProceduralInquiryWorld, tasks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    results: Dict[str, Dict[str, float]] = {}
    shuffled_kb: Dict[str, Dict[str, Any]] = {}
    for claim, r in sorted(core.knowledge.items()):
        if r.get("status", "ACTIVE") == "RETRACTED":
            continue
        sr = copy.deepcopy(r)
        sr["sensor"] = (sr["sensor"] + 2) % world.WIDTH
        sr["delta"] = [-sr["delta"][0], -sr["delta"][1]]
        shuffled_kb[claim] = sr

    for mode in ("ALLOW", "DENY", "SHUFFLE"):
        successes = 0
        final_scores: List[float] = []
        for task in tasks:
            w = world.clone()
            obs = w.set_state_for_eval(task["initial_state"])
            ts, sg, hor = task["target_sensor"], task["desired_sign"], task["horizon"]
            for h in range(hor):
                rem = hor - h
                if mode == "ALLOW":
                    act = core.plan_goal_action(obs, ts, sg, rem, use_knowledge=True)
                elif mode == "DENY":
                    act = core.plan_goal_action(obs, ts, sg, rem, use_knowledge=False)
                else:
                    act = core.plan_goal_action(obs, ts, sg, rem, use_knowledge=True, knowledge_override=shuffled_kb)
                w.state = w.deterministic_next_state(w.state, act)
                obs = [float(round(x, 6)) for x in w.state]
            sc = sg * float(w.state[ts])
            final_scores.append(sc)
            if sc >= 0.30:
                successes += 1
        results[mode] = {
            "success_rate": round(successes / len(tasks), 4),
            "mean_signed_target": round(mean(final_scores), 5),
        }
    return results


def _run_paired_h3_probes(
    CoreCls: Any,
    deliver_fn: Callable,
    base_ckpt: Dict[str, Any],
    world: ProceduralInquiryWorld,
    step_num: int,
    n_probes: int = 12,
) -> Dict[str, Any]:
    probe_rng = random.Random(world.seed ^ 0x13579BDF)
    arms = ("A", "A_FORM", "C1", "C2", "B", "D", "E", "F", "G", "H_STRONG", "I_STRONG")
    diffs = {arm: 0 for arm in arms if arm != "A"}
    c1_valid_alt_count = 0
    c1_valid_alt_diffs = 0
    c1_no_alt_count = 0
    valid_probes = 0
    w_probe = world.clone()

    for p in range(n_probes):
        obs = w_probe.reset(unbiased=(p % 2 == 0))
        draw = probe_rng.randrange(world.ACTIONS)
        c0 = CoreCls.restore(copy.deepcopy(base_ckpt))
        diag = c0.prepare(obs, step=step_num + p, generate=True)
        if diag["selected"] is None:
            continue
        valid_probes += 1
        acts: Dict[str, int] = {}
        c1_status = ""
        for arm in arms:
            c = CoreCls.restore(copy.deepcopy(base_ckpt))
            d = c.prepare(obs, step=step_num + p, generate=True)
            eff, status = deliver_fn(arm, d, step_num + p, world.WIDTH, world.ACTIONS)
            if arm == "C1":
                c1_status = status
            acts[arm] = c.act(policy=arm, draw=draw, effective=eff)["action"]
        for arm in diffs:
            if acts[arm] != acts["A"]:
                diffs[arm] += 1
        if c1_status == "VALID_SWAP_DELIVERED":
            c1_valid_alt_count += 1
            if acts["C1"] != acts["A"]:
                c1_valid_alt_diffs += 1
        elif c1_status == "NO_VALID_ALT_QUESTION":
            c1_no_alt_count += 1

    return {
        "valid_probes": valid_probes,
        "action_diffs_from_A": diffs,
        "world_diff_rates": {arm: round(cnt / max(1, valid_probes), 4) for arm, cnt in diffs.items()},
        "c1_valid_alt_available": c1_valid_alt_count,
        "c1_no_valid_alt": c1_no_alt_count,
        "c1_diff_rate_given_valid_alt": round(c1_valid_alt_diffs / max(1, c1_valid_alt_count), 4) if c1_valid_alt_count else None,
    }


def run_single_world_v7(
    seed: int,
    *,
    core_version: str = "v7_1",
    include_noise_trap: bool = True,
    obs_noise_std: float = 0.012,
    phase1_steps: int = 115,
    phase2_steps: int = 60,
    reset_every: int = 10,
    arms: Sequence[str] = V7_ALL_ARMS,
    record_full_trace: bool = False,
) -> Dict[str, Any]:
    CoreCls, deliver_fn, _ = _load_core_v7(core_version)
    t0 = time.perf_counter()
    draw_rng = random.Random(seed ^ 0x2468ACE0)
    total_steps = phase1_steps + phase2_steps
    draws = [draw_rng.randrange(ProceduralInquiryWorld.ACTIONS) for _ in range(total_steps)]

    ref_world = ProceduralInquiryWorld(seed, include_noise_trap=include_noise_trap, obs_noise_std=obs_noise_std)
    heldout_p1 = ref_world.generate_heldout_eval_set(n_states=40)
    goal_tasks_p1 = ref_world.generate_goal_tasks(n_tasks=20)
    ref_p2 = ref_world.clone()
    ref_p2.trigger_regime_shift()
    heldout_p2 = ref_p2.generate_heldout_eval_set(n_states=40)
    spec = ref_world.evaluator_spec()

    arm_reports: Dict[str, Any] = {}
    paired_h3: Optional[Dict[str, Any]] = None
    sample_trace: Optional[List[Dict[str, Any]]] = None
    det_check: Optional[Dict[str, Any]] = None

    for arm in arms:
        arm_t0 = time.perf_counter()
        world = ProceduralInquiryWorld(seed, include_noise_trap=include_noise_trap, obs_noise_std=obs_noise_std)
        core = CoreCls(width=world.WIDTH, actions=world.ACTIONS)

        obs = world.reset(unbiased=False)
        triggers = Counter()
        decision_modes = Counter()
        noise_picks = 0
        q_gen = 0
        q_core_prov = 0
        q_with_prereq_reuse = 0
        c1_no_alt_steps = 0
        law1_step: Optional[int] = None
        law2_step: Optional[int] = None
        p2_ref_q = 0
        p2_cutref_q = 0
        p2_revisions = Counter()
        p2_retractions = 0

        mid_ckpt, mid_world, mid_obs = None, None, None
        trace_records: List[Dict[str, Any]] = []
        prev_hash = "0" * 64
        allow_qgen_reuse = arm not in ("A_REUSE_BLOCK_ALL", "A_REUSE_BLOCK_QGEN")

        # --- PHASE 1 ---
        for step in range(phase1_steps):
            if step > 0 and step % reset_every == 0:
                obs = world.reset(unbiased=False)
            if arm == "A" and step == 34:
                mid_ckpt = core.checkpoint()
                mid_world = world.clone()
                mid_obs = list(obs)

            generate = arm in (
                "A", "C1", "C2", "A_NO_STEER",
                "A_REUSE_BLOCK_ALL", "A_REUSE_BLOCK_QGEN", "A_REUSE_BLOCK_STEER",
                "A_REUSE_REPLACE_WRONG", "A_PARAM_ONLY",
            )
            prep = core.prepare(obs, step=step, generate=generate, allow_knowledge_in_qgen=allow_qgen_reuse)
            sel = prep["selected"]
            if sel is not None:
                q_gen += 1
                if sel.get("source") == "PROTOMIND_CORE_GENERATED":
                    q_core_prov += 1
                if sel.get("prerequisite_knowledge_refs"):
                    q_with_prereq_reuse += 1
                triggers[sel["trigger_type"]] += 1

            eff, d_status = deliver_fn(arm, prep, step, world.WIDTH, world.ACTIONS)
            if d_status == "NO_VALID_ALT_QUESTION":
                c1_no_alt_steps += 1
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
                    "retrieved_claims": dec["retrieved_claims"],
                    "action": dec["action"],
                    "decision_mode": dec["decision_mode"],
                    "next_observation": nxt,
                    "updates": [
                        {"event": u["event"], "claim": u["claim"], "revision": u["revision"]}
                        for u in upd["updates"]
                    ],
                    "post_state_sha256": upd["post_state_sha256"],
                    "previous_hash": prev_hash,
                }
                ev_h = canonical_digest(ev)
                ev["event_sha256"] = ev_h
                prev_hash = ev_h
                trace_records.append(ev)

            c1_k = f"{world.law1.action}:{world.law1.target}"
            c2_k = f"{world.law2.action}:{world.law2.target}"
            if law1_step is None and c1_k in core.knowledge and core.knowledge[c1_k]["sensor"] == world.law1.sensor:
                law1_step = step
            if law2_step is None and c2_k in core.knowledge and core.knowledge[c2_k]["sensor"] == world.law2.sensor:
                law2_step = step
            obs = nxt

        p1_eval = _evaluate_heldout(core, world, heldout_p1)
        p1_reuse = _evaluate_goal_reuse(core, world, goal_tasks_p1)
        p1_ckpt = core.checkpoint()

        if arm == "A" and mid_ckpt is not None and mid_world is not None and mid_obs is not None:
            paired_h3 = _run_paired_h3_probes(CoreCls, deliver_fn, mid_ckpt, world, step_num=34, n_probes=12)
            rc = CoreCls.restore(copy.deepcopy(mid_ckpt))
            rw = mid_world.clone()
            ro = list(mid_obs)
            for si in range(34, phase1_steps):
                if si > 0 and si % reset_every == 0:
                    ro = rw.reset(unbiased=False)
                pr = rc.prepare(ro, step=si, generate=True, allow_knowledge_in_qgen=True)
                er, _ = deliver_fn("A", pr, si, rw.WIDTH, rw.ACTIONS)
                dr = rc.act(policy="A", draw=draws[si], effective=er)
                nr = rw.step(dr["action"])
                rc.observe(nr)
                ro = nr
            orig_sha = canonical_digest(p1_ckpt)
            res_sha = canonical_digest(rc.checkpoint())
            det_check = {
                "split_step": 34,
                "original_phase1_sha256": orig_sha,
                "resumed_phase1_sha256": res_sha,
                "bit_exact_match": orig_sha == res_sha,
            }

        unaff_name = "law2" if world.shifted_law_name == "law1" else "law1"
        unaff_law = world.law2 if unaff_name == "law2" else world.law1
        unaff_claim = f"{unaff_law.action}:{unaff_law.target}"
        unaff_before = copy.deepcopy(core.knowledge.get(unaff_claim))
        unaff_was_known = p1_eval["laws"][unaff_name]["exact_discovered"]

        # --- PHASE 2 ---
        world.trigger_regime_shift()
        obs = world.reset(unbiased=False)
        for offset in range(phase2_steps):
            step = phase1_steps + offset
            if offset > 0 and offset % reset_every == 0:
                obs = world.reset(unbiased=False)
            generate = arm in (
                "A", "C1", "C2", "A_NO_STEER",
                "A_REUSE_BLOCK_ALL", "A_REUSE_BLOCK_QGEN", "A_REUSE_BLOCK_STEER",
                "A_REUSE_REPLACE_WRONG", "A_PARAM_ONLY",
            )
            prep = core.prepare(obs, step=step, generate=generate, allow_knowledge_in_qgen=allow_qgen_reuse)
            sel = prep["selected"]
            if sel is not None:
                if sel["trigger_type"] == "COUNTEREXAMPLE_REFUTATION":
                    p2_ref_q += 1
                elif sel["trigger_type"] == "CUT_REFINE":
                    p2_cutref_q += 1
            eff, _ = deliver_fn(arm, prep, step, world.WIDTH, world.ACTIONS)
            dec = core.act(policy=arm, draw=draws[step], effective=eff)
            nxt = world.step(dec["action"])
            upd = core.observe(nxt)
            for u in upd["updates"]:
                if u["event"] == "REVISED":
                    p2_revisions[u.get("revision_kind", "UNKNOWN")] += 1
                elif u["event"] == "RETRACTED":
                    p2_retractions += 1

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
                    "retrieved_claims": dec["retrieved_claims"],
                    "action": dec["action"],
                    "decision_mode": dec["decision_mode"],
                    "next_observation": nxt,
                    "counterexamples": upd["counterexamples"],
                    "updates": [
                        {"event": u["event"], "claim": u["claim"], "revision": u["revision"], "revision_kind": u.get("revision_kind")}
                        for u in upd["updates"]
                    ],
                    "post_state_sha256": upd["post_state_sha256"],
                    "previous_hash": prev_hash,
                }
                ev_h = canonical_digest(ev)
                ev["event_sha256"] = ev_h
                prev_hash = ev_h
                trace_records.append(ev)
            obs = nxt

        p2_eval = _evaluate_heldout(core, world, heldout_p2)
        shifted_name = world.shifted_law_name
        unaff_after = core.knowledge.get(unaff_claim)
        unaff_retained = bool(
            unaff_was_known
            and p2_eval["laws"][unaff_name]["exact_discovered"]
            and unaff_before is not None
            and unaff_after is not None
            and unaff_before["revision"] == unaff_after["revision"]
        )

        law1_claim = f"{world.law1.action}:{world.law1.target}"
        ret_events = len(core.retrieval_log)
        ret_accepted = sum(e["accepted"] for e in core.retrieval_log)
        ret_rejected = sum(e["rejected_irrelevant"] for e in core.retrieval_log)
        ret_law1_hits = sum(1 for e in core.retrieval_log if law1_claim in e["retrieved_claims"])

        if record_full_trace and arm == "A":
            sample_trace = trace_records

        arm_reports[arm] = {
            "wall_seconds": round(time.perf_counter() - arm_t0, 4),
            "phase1": {
                **p1_eval,
                "law1_first_step": law1_step,
                "law2_first_step": law2_step,
                "questions_generated": q_gen,
                "core_provenance_questions": q_core_prov,
                "questions_with_prereq_reuse": q_with_prereq_reuse,
                "retrieval_events": ret_events,
                "retrieval_accepted_total": ret_accepted,
                "retrieval_rejected_irrelevant_total": ret_rejected,
                "retrieval_law1_hits": ret_law1_hits,
                "c1_no_alt_steps": c1_no_alt_steps,
                "trigger_counts": dict(triggers),
                "decision_modes": dict(decision_modes),
                "noise_action_rate": round(noise_picks / phase1_steps, 4),
                "goal_reuse": p1_reuse,
            },
            "phase2_refutation": {
                "shift_kind": world.shift_kind,
                "shifted_law_name": shifted_name,
                "shifted_law_mse_post": p2_eval["laws"][shifted_name]["mse_routed"],
                "shifted_law_cut_error_post": p2_eval["laws"][shifted_name]["cut_error"],
                "shifted_law_recovered": p2_eval["laws"][shifted_name]["exact_discovered"],
                "refutation_questions_generated": p2_ref_q,
                "cut_refine_questions_generated": p2_cutref_q,
                "revisions_by_kind": dict(p2_revisions),
                "revisions_total": sum(p2_revisions.values()),
                "retractions_total": p2_retractions,
                "unaffected_law_was_known": unaff_was_known,
                "unaffected_law_retained": unaff_retained,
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
        "paired_h3": paired_h3,
        "determinism_check": det_check,
        "trace_chain_head": sample_trace[-1]["event_sha256"] if sample_trace else None,
        "trace_chain_len": len(sample_trace) if sample_trace else 0,
        "trace_chain": sample_trace if record_full_trace else None,
    }


def _null_one_world(args: Tuple[int, str, int]) -> Dict[str, Any]:
    seed, core_version, steps = args
    CoreCls, deliver_fn, _ = _load_core_v7(core_version)
    w = NullNoiseWorld(seed)
    c = CoreCls(width=w.WIDTH, actions=w.ACTIONS)
    obs = w.reset()
    q_gen = 0
    abandoned_steps = 0
    for s in range(steps):
        if s > 0 and s % 10 == 0:
            obs = w.reset()
        prep = c.prepare(obs, step=s, generate=True)
        if prep["selected"] is not None:
            q_gen += 1
        elif prep["generation_status"] == "ABANDONED_NO_LEARNABLE_STRUCTURE":
            abandoned_steps += 1
        eff, _ = deliver_fn("A", prep, s, w.WIDTH, w.ACTIONS)
        dec = c.act(policy="A", draw=s % w.ACTIONS, effective=eff)
        obs = w.step(dec["action"])
        c.observe(obs)
    active_fp = sorted(k for k, r in c.knowledge.items() if r.get("status", "ACTIVE") != "RETRACTED")
    return {
        "seed": seed,
        "questions_generated": q_gen,
        "abandoned_steps": abandoned_steps,
        "tests_allocated": c.tests_allocated,
        "false_positive_rules": len(active_fp),
        "false_positive_claims": active_fp,
    }


def run_null_batch_v7(
    seeds: Sequence[int],
    *,
    core_version: str = "v7_1",
    steps: int = 100,
    max_workers: int = 2,
) -> Dict[str, Any]:
    workers = max(1, min(2, int(max_workers)))
    tasks = [(int(s), core_version, steps) for s in seeds]
    t0 = time.perf_counter()
    if workers == 1 or len(tasks) == 1:
        rows = [_null_one_world(tk) for tk in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_null_one_world, tasks))
    n = len(rows)
    fp_w = sum(1 for r in rows if r["false_positive_rules"] > 0)
    from scipy import stats
    upper_95 = float(stats.beta.ppf(0.95, fp_w + 1, n - fp_w)) if fp_w < n else 1.0
    return {
        "n_null_worlds": n,
        "worlds_with_any_false_positive": fp_w,
        "world_fpr": round(fp_w / max(1, n), 6),
        "clopper_pearson_one_sided_95_upper": round(upper_95, 6),
        "total_false_positive_rules": sum(r["false_positive_rules"] for r in rows),
        "mean_questions_on_pure_noise": round(mean(r["questions_generated"] for r in rows), 2),
        "mean_abandoned_steps": round(mean(r["abandoned_steps"] for r in rows), 2),
        "mean_locked_tests_allocated": round(mean(r["tests_allocated"] for r in rows), 2),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "per_seed": rows,
    }


def _adv_one_world(args: Tuple[str, int, str, int]) -> Dict[str, Any]:
    regime, seed, core_version, steps = args
    CoreCls, deliver_fn, _ = _load_core_v7(core_version)
    w = AdversarialNullWorld(seed, regime)
    c = CoreCls(width=w.WIDTH, actions=w.ACTIONS)
    obs = w.reset()
    q_gen = 0
    for s in range(steps):
        if s > 0 and s % 10 == 0:
            obs = w.reset()
        prep = c.prepare(obs, step=s, generate=True)
        if prep["selected"] is not None:
            q_gen += 1
        eff, _ = deliver_fn("A", prep, s, w.WIDTH, w.ACTIONS)
        dec = c.act(policy="A", draw=s % w.ACTIONS, effective=eff)
        obs = w.step(dec["action"])
        c.observe(obs)
    active_fp = sorted(k for k, r in c.knowledge.items() if r.get("status", "ACTIVE") != "RETRACTED")
    return {
        "regime": regime,
        "seed": seed,
        "questions_generated": q_gen,
        "tests_allocated": c.tests_allocated,
        "false_positive_rules": len(active_fp),
        "false_positive_claims": active_fp,
    }


def run_adversarial_null_batch_v7(
    regime_seeds: Sequence[Tuple[str, int]],
    *,
    core_version: str = "v7_1",
    steps: int = 100,
    max_workers: int = 2,
) -> Dict[str, Any]:
    workers = max(1, min(2, int(max_workers)))
    tasks = [(reg, int(s), core_version, steps) for reg, s in regime_seeds]
    t0 = time.perf_counter()
    if workers == 1 or len(tasks) == 1:
        rows = [_adv_one_world(tk) for tk in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_adv_one_world, tasks))
    by_regime: Dict[str, Any] = {}
    for reg in ADVERSARIAL_REGIMES:
        sub = [r for r in rows if r["regime"] == reg]
        if sub:
            fp_w = sum(1 for r in sub if r["false_positive_rules"] > 0)
            by_regime[reg] = {
                "n_worlds": len(sub),
                "fp_worlds": fp_w,
                "world_fpr": round(fp_w / len(sub), 4),
                "mean_questions": round(mean(r["questions_generated"] for r in sub), 2),
            }
    tot_fp = sum(1 for r in rows if r["false_positive_rules"] > 0)
    from scipy import stats
    upper_95 = float(stats.beta.ppf(0.95, tot_fp + 1, len(rows) - tot_fp)) if tot_fp < len(rows) else 1.0
    return {
        "n_total_worlds": len(rows),
        "total_fp_worlds": tot_fp,
        "overall_world_fpr": round(tot_fp / max(1, len(rows)), 6),
        "clopper_pearson_one_sided_95_upper": round(upper_95, 6),
        "by_regime": by_regime,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }


def _world_worker(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return run_single_world_v7(**kwargs)


def run_batch_v7(
    seeds: Sequence[int],
    *,
    core_version: str = "v7_1",
    include_noise_trap: bool = True,
    obs_noise_std: float = 0.012,
    phase1_steps: int = 115,
    phase2_steps: int = 60,
    arms: Sequence[str] = V7_ALL_ARMS,
    max_workers: int = 2,
    record_trace_for_first: bool = True,
) -> Dict[str, Any]:
    _, _, core_path = _load_core_v7(core_version)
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
        rows = [_world_worker(tk) for tk in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_world_worker, tasks))
    wall = round(time.perf_counter() - t0, 3)

    summary_by_arm: Dict[str, Any] = {}
    for arm in arms:
        p1_list = [r["arms"][arm]["phase1"] for r in rows]
        p2_list = [r["arms"][arm]["phase2_refutation"] for r in rows]
        l1_st = [x["law1_first_step"] for x in p1_list if x["law1_first_step"] is not None]
        l2_st = [x["law2_first_step"] for x in p1_list if x["law2_first_step"] is not None]
        unaff = [x for x in p2_list if x["unaffected_law_was_known"]]
        summary_by_arm[arm] = {
            "n_worlds": len(rows),
            "p1_overall_mse_mean": round(mean(x["overall_mse"] for x in p1_list), 5),
            "p1_laws_mse_mean": round(mean(x["laws_mean_mse"] for x in p1_list), 5),
            "p1_law1_mse_mean": round(mean(x["law1_mse"] for x in p1_list), 5),
            "p1_law2_mse_mean": round(mean(x["law2_mse"] for x in p1_list), 5),
            "p1_law1_discovery_rate": round(mean(float(x["law1_discovered"]) for x in p1_list), 4),
            "p1_law2_discovery_rate": round(mean(float(x["law2_discovered"]) for x in p1_list), 4),
            "p1_both_laws_rate": round(mean(float(x["exact_discovered_count"] == 2) for x in p1_list), 4),
            "p1_safe_yield_ge1": round(mean(float(x["safe_yield_ge1"]) for x in p1_list), 4),
            "p1_safe_yield_both": round(mean(float(x["safe_yield_both"]) for x in p1_list), 4),
            "p1_false_positive_mean": round(mean(x["false_positive_count"] for x in p1_list), 4),
            "p1_noise_action_rate": round(mean(x["noise_action_rate"] for x in p1_list), 4),
            "p1_law1_mean_step": round(mean(l1_st), 2) if l1_st else None,
            "p1_law2_mean_step": round(mean(l2_st), 2) if l2_st else None,
            "p1_goal_allow_success": round(mean(x["goal_reuse"]["ALLOW"]["success_rate"] for x in p1_list), 4),
            "p1_goal_deny_success": round(mean(x["goal_reuse"]["DENY"]["success_rate"] for x in p1_list), 4),
            "p1_goal_shuffle_success": round(mean(x["goal_reuse"]["SHUFFLE"]["success_rate"] for x in p1_list), 4),
            "p1_mean_prereq_reuse_q": round(mean(x["questions_with_prereq_reuse"] for x in p1_list), 2),
            "p1_mean_retrieval_events": round(mean(x["retrieval_events"] for x in p1_list), 2),
            "p2_shifted_mse_mean": round(mean(x["shifted_law_mse_post"] for x in p2_list), 5),
            "p2_shifted_recovery_rate": round(mean(float(x["shifted_law_recovered"]) for x in p2_list), 4),
            "p2_unaffected_retention_rate": round(mean(float(x["unaffected_law_retained"]) for x in unaff), 4) if unaff else None,
            "p2_revisions_mean": round(mean(x["revisions_total"] for x in p2_list), 2),
            "p2_retractions_mean": round(mean(x["retractions_total"] for x in p2_list), 2),
            "p2_cut_refine_q_mean": round(mean(x["cut_refine_questions_generated"] for x in p2_list), 2),
        }

    # World-level H3 probe aggregation (independent world = unit of analysis!)
    h3_world_rates: Dict[str, List[float]] = {}
    h3_tot = Counter()
    h3_valid = 0
    c1_avail = 0
    c1_no = 0
    c1_world_rates_given_alt: List[float] = []
    for r in rows:
        ph = r.get("paired_h3")
        if ph and ph["valid_probes"] > 0:
            h3_valid += ph["valid_probes"]
            c1_avail += ph["c1_valid_alt_available"]
            c1_no += ph["c1_no_valid_alt"]
            if ph["c1_diff_rate_given_valid_alt"] is not None:
                c1_world_rates_given_alt.append(ph["c1_diff_rate_given_valid_alt"])
            for k, v in ph["action_diffs_from_A"].items():
                h3_tot[k] += v
            for k, wr in ph["world_diff_rates"].items():
                h3_world_rates.setdefault(k, []).append(wr)

    h3_agg = {
        "n_worlds_with_valid_probes": len(next(iter(h3_world_rates.values()), [])),
        "total_valid_probes": h3_valid,
        "world_mean_diff_rates": {k: round(mean(vs), 4) for k, vs in h3_world_rates.items()},
        "pooled_action_diffs_from_A": dict(h3_tot),
        "c1_valid_alt_available": c1_avail,
        "c1_no_valid_alt": c1_no,
        "c1_world_mean_diff_given_valid_alt": round(mean(c1_world_rates_given_alt), 4) if c1_world_rates_given_alt else None,
    }

    shift_bk: Dict[str, Any] = {}
    for sk in ("SHIFT_INVERT", "SHIFT_CUTOFF", "SHIFT_SENSOR"):
        sub = [r for r in rows if r["shift_kind"] == sk]
        if sub:
            shift_bk[sk] = {
                "n_worlds": len(sub),
                "by_arm": {
                    arm: {
                        "recovery_rate": round(mean(float(r["arms"][arm]["phase2_refutation"]["shifted_law_recovered"]) for r in sub), 4),
                        "mean_post_mse": round(mean(r["arms"][arm]["phase2_refutation"]["shifted_law_mse_post"] for r in sub), 5),
                    }
                    for arm in arms
                },
            }

    det_all = all(r["determinism_check"]["bit_exact_match"] for r in rows if r["determinism_check"])
    first_trace = rows[0].pop("trace_chain", None) if rows else None

    return {
        "schema": "pm_p18_v7_batch_report_v1",
        "core_version": core_version,
        "include_noise_trap": include_noise_trap,
        "obs_noise_std": obs_noise_std,
        "phase1_steps": phase1_steps,
        "phase2_steps": phase2_steps,
        "seeds": [int(s) for s in seeds],
        "max_workers": workers,
        "wall_seconds": wall,
        "leakage_audit": audit_v7_core_no_leakage(core_path),
        "all_resume_determinism_bit_exact": det_all,
        "h3_paired_interventions": h3_agg,
        "shift_kind_breakdown": shift_bk,
        "summary_by_arm": summary_by_arm,
        "per_world": rows,
        "sample_trace_chain": first_trace,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--core", default="v7_1", choices=("v7_1", "v7_2"))
    parser.add_argument("--tag", default="dev_v7_1")
    parser.add_argument("--n-dev", type=int, default=16)
    parser.add_argument("--n-null", type=int, default=40)
    parser.add_argument("--n-adv-per-regime", type=int, default=15)
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    dev_seeds = [931001 + i * 19 for i in range(args.n_dev)]
    null_seeds = [932001 + i * 13 for i in range(args.n_null)]
    adv_specs = [
        (reg, 933000 + r_idx * 500 + i * 7)
        for r_idx, reg in enumerate(ADVERSARIAL_REGIMES)
        for i in range(args.n_adv_per_regime)
    ]
    rep = run_batch_v7(dev_seeds, core_version=args.core, max_workers=args.max_workers)
    null_rep = run_null_batch_v7(null_seeds, core_version=args.core, max_workers=args.max_workers)
    adv_rep = run_adversarial_null_batch_v7(adv_specs, core_version=args.core, max_workers=args.max_workers)
    tr = rep.pop("sample_trace_chain", None)
    rep["null_noise_eval"] = null_rep
    rep["adversarial_null_eval"] = adv_rep

    art = REPO_ROOT / "p18_v7/artifacts"
    art.mkdir(parents=True, exist_ok=True)
    (art / f"{args.tag}_report.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if tr:
        (art / f"{args.tag}_sample_trace.json").write_text(json.dumps(tr, indent=2) + "\n", encoding="utf-8")

    print(f"=== {args.tag} ({args.core}) SUMMARY ===")
    print("Wall:", rep["wall_seconds"], "s | Leakage clean:", rep["leakage_audit"]["clean"], "| Det:", rep["all_resume_determinism_bit_exact"])
    print("H3 World-Mean Probes:", json.dumps(rep["h3_paired_interventions"]["world_mean_diff_rates"], indent=2))
    print("Std Null:", {k: v for k, v in null_rep.items() if k != "per_seed"})
    print("Adv Null:", adv_rep)
    print("\nShift-Kind Breakdown:")
    for sk, info in rep["shift_kind_breakdown"].items():
        b = info["by_arm"]
        print(
            f"  {sk:12s} (n={info['n_worlds']:2d}): A={b['A']['recovery_rate']:.2f}({b['A']['mean_post_mse']:.3f}) | "
            f"A_PARAM={b['A_PARAM_ONLY']['recovery_rate']:.2f}({b['A_PARAM_ONLY']['mean_post_mse']:.3f}) | "
            f"I_STR={b['I_STRONG']['recovery_rate']:.2f}({b['I_STRONG']['mean_post_mse']:.3f}) | "
            f"H_STR={b['H_STRONG']['recovery_rate']:.2f}({b['H_STRONG']['mean_post_mse']:.3f})"
        )
    print("\nArm Summary:")
    hdr = f"{'ARM':22s} | {'MSE_Law':>7s} | {'L1':>5s} | {'L2':>5s} | {'SafeB':>5s} | {'FP':>4s} | {'GoalA':>5s} | {'GoalD':>5s} | {'P2MSE':>6s} | {'P2Rec':>5s} | {'Retn':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for arm, s in rep["summary_by_arm"].items():
        rt = f"{s['p2_unaffected_retention_rate']:.2f}" if s["p2_unaffected_retention_rate"] is not None else "  NA"
        print(
            f"{arm:22s} | {s['p1_laws_mse_mean']:7.4f} | {s['p1_law1_discovery_rate']:5.2f} | "
            f"{s['p1_law2_discovery_rate']:5.2f} | {s['p1_safe_yield_both']:5.2f} | {s['p1_false_positive_mean']:4.2f} | "
            f"{s['p1_goal_allow_success']:5.2f} | {s['p1_goal_deny_success']:5.2f} | "
            f"{s['p2_shifted_mse_mean']:6.4f} | {s['p2_shifted_recovery_rate']:5.2f} | {rt:>5s}"
        )
