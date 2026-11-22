"""Isolated CPU Experiment Runner for P18-v8 (Functional Knowledge Preservation + Full v7 Regression Suite).

Tracks all 4 separated unaffected-law preservation metrics:
  - functional_retention_rate    (PRIMARY: post-P2 exact_discovered == True)
  - semantic_retention_rate      (same sensor, same sign, |cut_err| <= 0.25)
  - strict_v7_retention_rate     (CONTINUITY: functional_retained AND revision unchanged)
  - unnecessary_revision_rate    (revision incremented on unaffected law)
  - functional_damage_rate       (valid unaffected law lost functional accuracy or wrongly retracted)
Plus exact Clopper-Pearson 95% CIs on retention rates, post-Phase-2 goal performance, revision
latency, Safe Discovery Yield, H3 world-level probes, H4 5-stage natural reuse, Std Null & Adv Null.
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

from scipy import stats  # noqa: E402

from p18_self_inquiry.worlds import NullNoiseWorld, ProceduralInquiryWorld, canonical_digest  # noqa: E402
from p18_v7.adversarial_nulls import ADVERSARIAL_REGIMES, AdversarialNullWorld  # noqa: E402
from p18_v7.runner_v7 import V7_ALL_ARMS, _evaluate_goal_reuse, _evaluate_heldout, _run_paired_h3_probes  # noqa: E402

V8_ALL_ARMS = V7_ALL_ARMS


def sha_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def clopper_pearson_ci(k: int, n: int, *, alpha: float = 0.05) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return round(lo, 4), round(hi, 4)


def audit_v8_core_no_leakage(core_path: Path) -> Dict[str, Any]:
    src = core_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = (
        "proceduralinquiryworld",
        "nullnoiseworld",
        "adversarialnullworld",
        "e2multivarworld",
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
                if "worlds" in a.name.lower() or "adversarial" in a.name.lower() or "e2_contract" in a.name.lower():
                    violations.append(f"import:{a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and ("worlds" in node.module.lower() or "adversarial" in node.module.lower() or "e2_contract" in node.module.lower()):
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


def _load_core_v8(core_version: str):
    if core_version == "v8_1":
        from p18_v8.core_v8_1 import SelfInquiryCoreV8 as CoreCls, deliver_question_v8 as deliver_fn
        return CoreCls, deliver_fn, REPO_ROOT / "p18_v8/core_v8_1.py"
    if core_version == "v8_2":
        from p18_v8.core_v8_2 import SelfInquiryCoreV8 as CoreCls, deliver_question_v8 as deliver_fn
        return CoreCls, deliver_fn, REPO_ROOT / "p18_v8/core_v8_2.py"
    raise ValueError(f"unknown core_version: {core_version}")


def run_single_world_v8(
    seed: int,
    *,
    core_version: str = "v8_1",
    include_noise_trap: bool = True,
    obs_noise_std: float = 0.012,
    phase1_steps: int = 115,
    phase2_steps: int = 60,
    reset_every: int = 10,
    arms: Sequence[str] = V8_ALL_ARMS,
    record_full_trace: bool = False,
) -> Dict[str, Any]:
    CoreCls, deliver_fn, _ = _load_core_v8(core_version)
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
    goal_tasks_p2 = ref_p2.generate_goal_tasks(n_tasks=20)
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
        p2_first_sh_rev_offset: Optional[int] = None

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
                    "phase": 1, "step": step,
                    "pre_state_sha256": dec["state_sha256"],
                    "observation": obs,
                    "selected_question_id": dec["selected_question_id"],
                    "selected_trigger": dec["selected_trigger"],
                    "effective_question_source": dec["effective_question_source"],
                    "action": dec["action"], "decision_mode": dec["decision_mode"],
                    "next_observation": nxt,
                    "updates": [{"event": u["event"], "claim": u["claim"], "revision": u["revision"]} for u in upd["updates"]],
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

        shifted_name = world.shifted_law_name
        sh_law = world.law1 if shifted_name == "law1" else world.law2
        sh_claim = f"{sh_law.action}:{sh_law.target}"
        calibs_p1 = core.local_calibrations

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
                    if u["claim"] == sh_claim and p2_first_sh_rev_offset is None:
                        p2_first_sh_rev_offset = offset
                elif u["event"] == "RETRACTED":
                    p2_retractions += 1

            if record_full_trace and arm == "A":
                ev = {
                    "phase": 2, "step": step,
                    "pre_state_sha256": dec["state_sha256"],
                    "observation": obs,
                    "selected_question_id": dec["selected_question_id"],
                    "selected_trigger": dec["selected_trigger"],
                    "action": dec["action"], "decision_mode": dec["decision_mode"],
                    "next_observation": nxt,
                    "counterexamples": upd["counterexamples"],
                    "updates": [{"event": u["event"], "claim": u["claim"], "revision": u["revision"], "revision_kind": u.get("revision_kind")} for u in upd["updates"]],
                    "post_state_sha256": upd["post_state_sha256"],
                    "previous_hash": prev_hash,
                }
                ev_h = canonical_digest(ev)
                ev["event_sha256"] = ev_h
                prev_hash = ev_h
                trace_records.append(ev)
            obs = nxt

        p2_eval = _evaluate_heldout(core, world, heldout_p2)
        p2_goal = _evaluate_goal_reuse(core, ref_p2, goal_tasks_p2)["ALLOW"]["success_rate"]
        unaff_after = core.knowledge.get(unaff_claim)

        # Separated 4-way knowledge preservation metrics (§B)
        unaff_func_ret = bool(unaff_was_known and p2_eval["laws"][unaff_name]["exact_discovered"])
        unaff_sem_ret = bool(
            unaff_was_known
            and unaff_after is not None
            and unaff_after.get("status", "ACTIVE") != "RETRACTED"
            and unaff_after["sensor"] == unaff_law.sensor
            and ((unaff_law.delta_high - unaff_law.delta_low) * (unaff_after["delta"][1] - unaff_after["delta"][0])) > 0
            and abs(unaff_after["cut"] - unaff_law.cut) <= 0.25
        )
        unaff_rev_changed = bool(
            unaff_was_known
            and unaff_before is not None
            and (unaff_after is None or unaff_before["revision"] != unaff_after["revision"])
        )
        unaff_strict_ret = bool(unaff_func_ret and not unaff_rev_changed)
        unaff_func_dmg = bool(unaff_was_known and not unaff_func_ret)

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
                "local_calibrations_p1": calibs_p1,
            },
            "phase2_refutation": {
                "shift_kind": world.shift_kind,
                "shifted_law_name": shifted_name,
                "shifted_law_mse_post": p2_eval["laws"][shifted_name]["mse_routed"],
                "shifted_law_cut_error_post": p2_eval["laws"][shifted_name]["cut_error"],
                "shifted_law_recovered": p2_eval["laws"][shifted_name]["exact_discovered"],
                "shifted_law_revision_latency": p2_first_sh_rev_offset,
                "post_p2_goal_allow_success": p2_goal,
                "refutation_questions_generated": p2_ref_q,
                "cut_refine_questions_generated": p2_cutref_q,
                "revisions_by_kind": dict(p2_revisions),
                "revisions_total": sum(p2_revisions.values()),
                "retractions_total": p2_retractions,
                "local_calibrations_p2": core.local_calibrations - calibs_p1,
                "p2_paired_vetoes": core.p2_paired_vetoes,
                "unaffected_law_was_known": unaff_was_known,
                "unaffected_functional_retained": unaff_func_ret,
                "unaffected_semantic_retained": unaff_sem_ret,
                "unaffected_law_retained": unaff_strict_ret,
                "unaffected_unnecessary_revision": unaff_rev_changed,
                "unaffected_functional_damage": unaff_func_dmg,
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
    CoreCls, deliver_fn, _ = _load_core_v8(core_version)
    w = NullNoiseWorld(seed)
    c = CoreCls(width=w.WIDTH, actions=w.ACTIONS)
    obs = w.reset()
    q_gen, abandoned = 0, 0
    for s in range(steps):
        if s > 0 and s % 10 == 0:
            obs = w.reset()
        prep = c.prepare(obs, step=s, generate=True)
        if prep["selected"] is not None:
            q_gen += 1
        elif prep["generation_status"] == "ABANDONED_NO_LEARNABLE_STRUCTURE":
            abandoned += 1
        eff, _ = deliver_fn("A", prep, s, w.WIDTH, w.ACTIONS)
        dec = c.act(policy="A", draw=s % w.ACTIONS, effective=eff)
        obs = w.step(dec["action"])
        c.observe(obs)
    active_fp = sorted(k for k, r in c.knowledge.items() if r.get("status", "ACTIVE") != "RETRACTED")
    return {
        "seed": seed, "questions_generated": q_gen, "abandoned_steps": abandoned,
        "tests_allocated": c.tests_allocated, "false_positive_rules": len(active_fp), "false_positive_claims": active_fp,
    }


def run_null_batch_v8(seeds: Sequence[int], *, core_version: str = "v8_1", steps: int = 100, max_workers: int = 2) -> Dict[str, Any]:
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
    CoreCls, deliver_fn, _ = _load_core_v8(core_version)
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
        "regime": regime, "seed": seed, "questions_generated": q_gen,
        "tests_allocated": c.tests_allocated, "false_positive_rules": len(active_fp), "false_positive_claims": active_fp,
    }


def run_adversarial_null_batch_v8(
    regime_seeds: Sequence[Tuple[str, int]], *, core_version: str = "v8_1", steps: int = 100, max_workers: int = 2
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
                "n_worlds": len(sub), "fp_worlds": fp_w,
                "world_fpr": round(fp_w / len(sub), 4),
                "mean_questions": round(mean(r["questions_generated"] for r in sub), 2),
            }
    tot_fp = sum(1 for r in rows if r["false_positive_rules"] > 0)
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
    return run_single_world_v8(**kwargs)


def run_batch_v8(
    seeds: Sequence[int],
    *,
    core_version: str = "v8_1",
    include_noise_trap: bool = True,
    obs_noise_std: float = 0.012,
    phase1_steps: int = 115,
    phase2_steps: int = 60,
    arms: Sequence[str] = V8_ALL_ARMS,
    max_workers: int = 2,
    record_trace_for_first: bool = True,
) -> Dict[str, Any]:
    _, _, core_path = _load_core_v8(core_version)
    workers = max(1, min(2, int(max_workers)))
    tasks = [
        {
            "seed": int(s), "core_version": core_version,
            "include_noise_trap": include_noise_trap, "obs_noise_std": obs_noise_std,
            "phase1_steps": phase1_steps, "phase2_steps": phase2_steps,
            "arms": tuple(arms), "record_full_trace": (record_trace_for_first and idx == 0),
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
        n_unaff = len(unaff)
        k_func = sum(1 for x in unaff if x["unaffected_functional_retained"])
        k_sem = sum(1 for x in unaff if x["unaffected_semantic_retained"])
        k_strict = sum(1 for x in unaff if x["unaffected_law_retained"])
        k_unnec = sum(1 for x in unaff if x["unaffected_unnecessary_revision"])
        k_dmg = sum(1 for x in unaff if x["unaffected_functional_damage"])
        lats = [x["shifted_law_revision_latency"] for x in p2_list if x["shifted_law_revision_latency"] is not None]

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
            "p2_mean_revision_latency": round(mean(lats), 2) if lats else None,
            "p2_post_goal_allow_success": round(mean(x["post_p2_goal_allow_success"] for x in p2_list), 4),
            "p2_n_unaff_known": n_unaff,
            "p2_functional_retention_rate": round(k_func / n_unaff, 4) if n_unaff else None,
            "p2_functional_retention_ci95": list(clopper_pearson_ci(k_func, n_unaff)) if n_unaff else None,
            "p2_semantic_retention_rate": round(k_sem / n_unaff, 4) if n_unaff else None,
            "p2_unaffected_retention_rate": round(k_strict / n_unaff, 4) if n_unaff else None,
            "p2_strict_retention_ci95": list(clopper_pearson_ci(k_strict, n_unaff)) if n_unaff else None,
            "p2_unnecessary_revision_rate": round(k_unnec / n_unaff, 4) if n_unaff else None,
            "p2_functional_damage_rate": round(k_dmg / n_unaff, 4) if n_unaff else None,
            "p2_revisions_mean": round(mean(x["revisions_total"] for x in p2_list), 2),
            "p2_retractions_mean": round(mean(x["retractions_total"] for x in p2_list), 2),
            "p2_local_calibs_mean": round(mean(x["local_calibrations_p2"] for x in p2_list), 2),
            "p2_paired_vetoes_mean": round(mean(x["p2_paired_vetoes"] for x in p2_list), 2),
        }

    # World-level H3 probe aggregation
    h3_world_rates: Dict[str, List[float]] = {}
    h3_tot = Counter()
    h3_valid, c1_avail, c1_no = 0, 0, 0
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
        "schema": "pm_p18_v8_batch_report_v1",
        "core_version": core_version,
        "include_noise_trap": include_noise_trap,
        "obs_noise_std": obs_noise_std,
        "phase1_steps": phase1_steps,
        "phase2_steps": phase2_steps,
        "seeds": [int(s) for s in seeds],
        "max_workers": workers,
        "wall_seconds": wall,
        "leakage_audit": audit_v8_core_no_leakage(core_path),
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
    parser.add_argument("--core", default="v8_1", choices=("v8_1", "v8_2"))
    parser.add_argument("--tag", default="dev_v8_1")
    parser.add_argument("--n-dev", type=int, default=20)
    parser.add_argument("--n-null", type=int, default=40)
    parser.add_argument("--n-adv-per-regime", type=int, default=15)
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    dev_seeds = [955001 + i * 19 for i in range(args.n_dev)]
    null_seeds = [956001 + i * 13 for i in range(args.n_null)]
    adv_specs = [
        (reg, 957000 + r_idx * 500 + i * 7)
        for r_idx, reg in enumerate(ADVERSARIAL_REGIMES)
        for i in range(args.n_adv_per_regime)
    ]
    rep = run_batch_v8(dev_seeds, core_version=args.core, max_workers=args.max_workers)
    null_rep = run_null_batch_v8(null_seeds, core_version=args.core, max_workers=args.max_workers)
    adv_rep = run_adversarial_null_batch_v8(adv_specs, core_version=args.core, max_workers=args.max_workers)
    tr = rep.pop("sample_trace_chain", None)
    rep["null_noise_eval"] = null_rep
    rep["adversarial_null_eval"] = adv_rep

    art = REPO_ROOT / "p18_v8/artifacts"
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
            f"I_STR={b['I_STRONG']['recovery_rate']:.2f}({b['I_STRONG']['mean_post_mse']:.3f})"
        )
    print("\nArm Summary:")
    hdr = f"{'ARM':22s} | {'MSE_Law':>7s} | {'L1':>5s} | {'L2':>5s} | {'SafeB':>5s} | {'FP':>4s} | {'GoalA':>5s} | {'P2Rec':>5s} | {'FuncR':>5s} | {'StrcR':>5s} | {'UnncR':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for arm, s in rep["summary_by_arm"].items():
        fr = f"{s['p2_functional_retention_rate']:.3f}" if s["p2_functional_retention_rate"] is not None else "   NA"
        sr = f"{s['p2_unaffected_retention_rate']:.3f}" if s["p2_unaffected_retention_rate"] is not None else "   NA"
        ur = f"{s['p2_unnecessary_revision_rate']:.3f}" if s["p2_unnecessary_revision_rate"] is not None else "   NA"
        print(
            f"{arm:22s} | {s['p1_laws_mse_mean']:7.4f} | {s['p1_law1_discovery_rate']:5.2f} | "
            f"{s['p1_law2_discovery_rate']:5.2f} | {s['p1_safe_yield_both']:5.2f} | {s['p1_false_positive_mean']:4.2f} | "
            f"{s['p1_goal_allow_success']:5.2f} | {s['p2_shifted_recovery_rate']:5.2f} | {fr:>5s} | {sr:>5s} | {ur:>5s}"
        )
