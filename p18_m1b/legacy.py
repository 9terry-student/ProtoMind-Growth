"""Read-only historical worlds, fresh developmental seeds and scoped goal accounting."""
from __future__ import annotations

import copy
import random

import numpy as np

from p18_m0_unified.runner_m0 import _rule_matches_spec
from p18_m0_unified.worlds_m0 import MixedRelationalWorld
from p18_m01_safety.core_m01 import SafeUnifiedInquiryCore
from p18_m01_safety.hard_negatives_m01 import HardNegativeWorldM01, make_positive_control_world
from p18_v9_e2.e2_world import E2AdversarialNullWorld

from .core import UnifiedCausalConceptCore


def loop(model, world, draws, offset=0):
    raw = []
    for i, draw in enumerate(draws):
        if i % 14 == 0:
            obs = world.reset(unbiased=False)
        question = model.prepare(obs, step=offset + i)
        decision = model.act(draw=draw, effective_question=question["selected"])
        after = world.step(decision["action"])
        update = model.observe(after)
        raw.append([obs, decision, after, update["updates"]])
        obs = after
    return raw


def goal_panel(model, world, tasks):
    rows = []
    for law, items in tasks.items():
        for g in items:
            obs = list(g["init_state"])
            target, sign, minimum = g["target_sensor"], g["desired_sign"], g["min_delta"]
            trace = []
            win = abstain = False
            for j in range(g["horizon"]):
                result = model.plan_goal_action(obs, target, sign, minimum, horizon=g["horizon"] - j)
                if isinstance(result, dict):
                    if result["action"] is None:
                        abstain = True
                        break
                    result = result["action"]
                nxt = world.deterministic_next_state(obs, result)
                signed = sign * (nxt[target] - world.decay_alpha * obs[target])
                trace.append([obs, result, nxt, signed])
                if signed >= minimum:
                    win = True
                    break
                obs = nxt
            rows.append({"law": law, "goal": g, "success": win, "abstained": abstain, "steps": trace})
    return rows


def legacy_world(seed, setting):
    mixed = setting in ("NO_SHIFT", "SHIFT_AND_TO_XOR", "GEN_DYNAMICS_SHIFT")
    if mixed:
        decay, noise, bias = (0.72, 0.025, "BIASED_HIGH") if setting == "GEN_DYNAMICS_SHIFT" else (0.85, 0.015, "BIASED_LOW")
        kind = "SHIFT_AND_TO_XOR" if setting == "GEN_DYNAMICS_SHIFT" else setting
        base = MixedRelationalWorld(seed, kind, decay_alpha=decay, obs_noise_std=noise, init_bias_mode=bias)
        worlds = [base.clone(), base.clone()]
        worlds[1].trigger_phase2()
        held = [{v: w.generate_law_heldout(v, n_states=100) for v in ("A", "B")} for w in worlds]
        tasks = worlds[1].generate_post_shift_goals(n_per_law=8)
        spec = base.evaluator_spec()
    elif setting == "ADV_SELECTION_BIAS":
        base = E2AdversarialNullWorld(seed, setting)
    elif setting == "POS_XOR":
        base = make_positive_control_world(seed, setting)
    else:
        base = HardNegativeWorldM01(seed, setting)
    rng = random.Random(seed ^ 0x1940)
    draws = [rng.randrange(base.ACTIONS) for _ in range(540 if mixed else 220)]
    arms = {}
    for name, core in (
        ("M01_FROZEN", SafeUnifiedInquiryCore(base.WIDTH, base.ACTIONS)),
        ("M1B_FULL", UnifiedCausalConceptCore(base.WIDTH, base.ACTIONS, seed=seed, episodic=False))
    ):
        world = copy.deepcopy(base)
        result = {}
        if mixed:
            states = []
            first_phases = [draws[:320], draws[320:]]
            for phase, split in enumerate(first_phases):
                if phase:
                    world.trigger_phase2()
                trace = loop(core, world, split, offset=320 if phase else 0)
                laws = {}
                for v in ("A", "B"):
                    truth = spec[f"law{v}_p{phase + 1}"]
                    target = truth["target"]
                    key = f"{truth['action']}:{target}"
                    raw = core.memory.get(key, {})
                    model = raw.get("live_model") if raw.get("status") != "RETRACTED" else None
                    predictions = [[core.predict_next_state(x, a)[target], nxt[target]] for x, a, nxt in held[phase][v]]
                    error = float(np.mean([(x - y)**2 for x, y in predictions]))
                    laws[v] = {"found": _rule_matches_spec(model, truth, error), "mse": error,
                               "revision": raw.get("revision_id", 0), "predictions": predictions}
                states.append({"laws": laws, "trace": trace})
            first, second = (s["laws"] for s in states)
            goals = goal_panel(core, worlds[1], tasks)
            first_both = all(first[v]["found"] for v in ("A", "B"))
            false_rev = setting == "NO_SHIFT" and any(0 < first[v]["revision"] < second[v]["revision"] for v in ("A", "B"))
            recovery = second["B"]["found"]
            independent = second["A"]["found"]
            score = float(np.mean([g["success"] for g in goals]))
            result.update(phases=states, p1_1d=first["A"]["found"], p1_2d=first["B"]["found"], both=first_both,
                          recovery=recovery, unaffected=independent, false_revision=false_rev, goals=goals,
                          goal_success=score, goal_abstention=float(np.mean([g["abstained"] for g in goals])),
                          joint=first_both and recovery and independent and not false_rev and score >= 0.75)
        else:
            trace = loop(core, world, draws)
            active = [r for r in core.memory.values() if r["status"] == "APPROVED"
                      and r["live_model"]["op"] in ("PARTITION_2D", "PRODUCT_2D")]
            result.update(trace=trace, active_2d=len(active), predictive_only=len(core.predictive_only_records))
            if setting == "POS_XOR":
                truth = base.evaluator_spec()
                t = truth["target"]
                heldout = base.generate_heldout_splits(n_uniform_train=40, n_uniform_eval=80, n_balanced_eval=160)["balanced_eval"]
                predictions = [[core.predict_next_state(x, a)[t], nxt[t]] for x, a, nxt in heldout]
                mse = float(np.mean([(p - y) ** 2 for p, y in predictions]))
                result.update(xor_found=any(r["action"] == truth["action"] and r["target"] == t
                                            and {r["live_model"]["s1"], r["live_model"]["s2"]}
                                            == {truth["sensor_a"], truth["sensor_b"]} for r in active)
                              and mse < 0.085, heldout=predictions, mse=mse)
        result["memory"] = copy.deepcopy(core.memory)
        result["candidate_evaluations"] = core.compute_costs["candidate_evaluations"]
        if name == "M1B_FULL":
            result["records"] = copy.deepcopy(core.records)
            result["events"] = copy.deepcopy(core.events)
        arms[name] = result
    return {"seed": seed, "setting": setting, "arms": arms}
