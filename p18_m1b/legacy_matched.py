"""Paired legacy-world experiment with actual, budgeted repeated-start intervention."""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import psutil

from p18_m01_safety.core_m01 import SafeUnifiedInquiryCore
from p18_m0_unified.runner_m0 import _rule_matches_spec
from p18_m0_unified.worlds_m0 import MixedRelationalWorld

from .core import UnifiedCausalConceptCore
from .intervention import BLOCKS, STEPS_PER_BLOCK
from .legacy import loop
from .legacy_sequence import SequenceQualifiedLegacyCore
from .pilot import tick


OBSERVATIONS = (320, 220)
QUALIFICATION_BUDGET = 448


def spend_match_budget(model, world, seed, offset):
    raw = []
    rng = np.random.default_rng(seed)
    cases = copy.deepcopy(world)
    reserve = QUALIFICATION_BUDGET
    while reserve >= BLOCKS * (STEPS_PER_BLOCK + 2) and model.request_experiment(reserve):
        for _ in range(BLOCKS):
            start = cases.reset(unbiased=True)
            case_state = cases.clone()
            case_state.rng = random.Random(int(rng.integers(2**31)))
            paths = model.start_block(start)
            for _ in range(paths):
                branch = case_state.clone()
                obs = start
                for _ in model.trial["remaining_paths"][0][1]:
                    decision, nxt = tick(model, branch, obs, offset, rng)
                    raw.append([obs, decision, nxt])
                    obs = nxt
                    offset += 1
                    reserve -= 1
    if reserve:
        raw.extend(loop(model, world, [int(v) for v in rng.integers(world.ACTIONS, size=reserve)], offset=offset))
    assert len(raw) == QUALIFICATION_BUDGET
    return raw


def assess_online(model, world, tasks, seed, offset, *, frozen):
    rng = np.random.default_rng(seed)
    out = []
    for law, items in tasks.items():
        for task in items:
            w = world.clone()
            w.rng = random.Random(int(rng.integers(2**31)))
            obs = list(task["init_state"])
            w.state = obs.copy()
            t = task["target_sensor"]
            minimum = task["min_delta"]
            goal = (t, task["desired_sign"], minimum)
            trace, ok = [], False
            for index in range(task["horizon"]):
                if frozen:
                    action = model.plan_goal_action(obs, *goal, horizon=task["horizon"] - index)
                    decision = {"action": action, "decision_mode": "M01_EXISTING_PLANNER"}
                    nxt = w.step(action)
                else:
                    model.goal_horizon_remaining = task["horizon"] - index
                    decision, nxt = tick(model, w, obs, offset, rng, goal)
                offset += 1
                if nxt is None:
                    trace.append({"obs": obs, "decision": decision})
                    break
                signed = goal[1] * (nxt[t] - world.decay_alpha * obs[t])
                trace.append({"obs": obs, "decision": decision, "nxt": nxt, "signed_innovation": signed})
                if signed >= minimum:
                    ok = True
                    break
                obs = nxt
            out.append({"law": law, "goal": task, "success": ok,
                        "executions": sum(x["decision"]["action"] is not None for x in trace), "trace": trace})
    return out


def diagnose(model, world, heldout):
    spec = world.evaluator_spec()
    outcomes = {}
    steering = model.learned_steering_map()
    for label in ("A", "B"):
        truth = spec[f"law{label}_p2"]
        action, target = truth["action"], truth["target"]
        key = f"{action}:{target}"
        model_record = model.records.get(key)
        raw_model = None if model_record is None else model_record["model"]
        values = [[model.predict_next_state(x, a)[target], nxt[target]] for x, a, nxt in heldout[label]]
        mse = float(np.mean([(p - y) ** 2 for p, y in values]))
        direction_candidates = [] if model_record is None else [
            j for j in model.raw_inputs(model_record) if len(steering.get(j, {})) == 2]
        quals = [] if model_record is None else copy.deepcopy(model_record["qualification_history"])
        outcomes[label] = {"claim": key, "prediction_mse": mse, "fit_matches_evaluator": _rule_matches_spec(raw_model, truth, mse),
                           "heldout_prediction_actual": values, "candidate_generated": model_record is not None,
                           "bidirectional_inputs": direction_candidates, "steering_map": steering,
                           "matched_experiment_reached": bool(quals), "qualification_attempts": quals,
                           "approved": bool(quals and quals[-1]["qualified"]),
                           "scope_cells": len(quals[-1]["support"]) if quals and quals[-1]["qualified"] else 0}
    return outcomes


def run(seed, regime, *, verified_steering=False):
    args = {"decay_alpha": 0.72, "obs_noise_std": 0.025, "init_bias_mode": "BIASED_HIGH"} if regime == "STRESS" else {}
    kind = "SHIFT_AND_TO_XOR" if regime in ("SHIFT_AND_TO_XOR", "STRESS") else "NO_SHIFT"
    base = MixedRelationalWorld(seed, kind, **args)
    eval_world = base.clone()
    eval_world.trigger_phase2()
    held = {label: eval_world.generate_law_heldout(label, n_states=100) for label in ("A", "B")}
    tasks = eval_world.generate_post_shift_goals(n_per_law=8)
    rng = random.Random(seed + 173)
    draws = [rng.randrange(base.ACTIONS) for _ in range(sum(OBSERVATIONS) + QUALIFICATION_BUDGET)]
    result = {}
    for freeze in (False, True):
        cpu = time.process_time()
        world = base.clone()
        model_type = SequenceQualifiedLegacyCore if verified_steering else UnifiedCausalConceptCore
        model = (SafeUnifiedInquiryCore(base.WIDTH, base.ACTIONS) if freeze else
                 model_type(base.WIDTH, base.ACTIONS, seed=seed, episodic=False, legacy_matched=True))
        train_1 = loop(model, world, draws[:320])
        world.trigger_phase2()
        train_2 = loop(model, world, draws[320:540], offset=320)
        extra = (loop(model, world, draws[540:], offset=540) if freeze else
                 spend_match_budget(model, world, seed + 101, 540))
        diagnostics = {} if freeze else diagnose(model, eval_world, held)
        goals = assess_online(model, eval_world, tasks, seed + 9, sum(OBSERVATIONS) + QUALIFICATION_BUDGET, frozen=freeze)
        result["M01_FROZEN" if freeze else "M1B_MATCHED_LEGACY"] = {
            "training": [train_1, train_2], "extra_budget": extra, "diagnostics": diagnostics, "goals": goals,
            "memory": model.memory, "graph": {} if freeze else model.records,
            "trial_log": [] if freeze else model.trial_log, "cpu_seconds": time.process_time() - cpu,
            "working_set_peak": getattr(psutil.Process().memory_info(), "peak_wset", None),
            "cost": {"observation_actions": len(train_1) + len(train_2) + (len(extra) if freeze else
                                          sum(r[1]["decision_mode"] != "INTERVENTION" for r in extra)),
                     "intervention_actions": 0 if freeze else model.counts["INTERVENTION"],
                     "executed_goal_actions": sum(g["executions"] for g in goals)}}
    return {"seed": seed, "regime": regime, "comparator_budget": sum(OBSERVATIONS) + QUALIFICATION_BUDGET,
            "verified_steering_enabled": verified_steering, "arms": result}
