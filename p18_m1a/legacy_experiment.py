"""Paired development regression. Legacy planning is a sandbox diagnostic."""
from __future__ import annotations

import copy

import numpy as np

from p18_m01_safety.core_m01 import SafeUnifiedInquiryCore
from p18_m01_safety.hard_negatives_m01 import HardNegativeWorldM01, make_positive_control_world
from p18_m0_unified.runner_m0 import _rule_matches_spec
from p18_m0_unified.worlds_m0 import MixedRelationalWorld
from p18_v9_e2.e2_world import E2AdversarialNullWorld

from .causal import QualifiedInquiryCore
from .causal_experiment import observation_loop


SETTINGS = {
    "REFERENCE": (0.85, 0.015, "BIASED_LOW"),
    "DECAY_ONLY": (0.72, 0.015, "BIASED_LOW"),
    "NOISE_ONLY": (0.85, 0.025, "BIASED_LOW"),
    "INITIAL_BIAS_ONLY": (0.85, 0.015, "BIASED_HIGH"),
    "GEN_DYNAMICS_SHIFT": (0.72, 0.025, "BIASED_HIGH"),
}


def heldout(core, rows, target):
    observations = np.asarray([row[2][target] for row in rows])
    predicted = np.asarray([core.predict_next_state(row[0], row[1])[target] for row in rows])
    return {"mse": float(np.mean((observations - predicted) ** 2)),
            "actual": observations.tolist(), "predicted": predicted.tolist()}


def ordinary(seed, setting):
    if setting == "ADV_SELECTION_BIAS":
        world = E2AdversarialNullWorld(seed, setting)
    elif setting == "HN5_CONFOUNDED_PRED_VS_CAUSAL":
        world = HardNegativeWorldM01(seed, setting)
    else:
        world = make_positive_control_world(seed, setting)
    arms = {}
    for core_type in (SafeUnifiedInquiryCore, QualifiedInquiryCore):
        w = copy.deepcopy(world)
        core = core_type(w.WIDTH, w.ACTIONS)
        raw = observation_loop(core, w, seed ^ 0xBEEFCAFE, steps=220, reset_every=14)
        active = [r for r in core.memory.values()
                  if r["status"] == "APPROVED" and r["live_model"]["op"] in ("PARTITION_2D", "PRODUCT_2D")]
        result = {"raw": raw, "memory": core.memory, "predictive_records": core.predictive_only_records,
                  "active_2d": len(active), "causal_labels_2d": sum(r.get("epistemic_class") == "CAUSAL_VERIFIED"
                                                                  for r in active),
                  "candidate_evaluations": core.compute_costs["candidate_evaluations"]}
        if setting == "POS_XOR":
            spec = world.evaluator_spec()
            p = world.generate_heldout_splits(n_uniform_train=40, n_uniform_eval=80, n_balanced_eval=160)
            result["heldout"] = heldout(core, p["balanced_eval"], spec["target"])
            result["found_xor"] = any(r["action"] == spec["action"] and r["target"] == spec["target"]
                                      and {r["live_model"]["s1"], r["live_model"]["s2"]}
                                      == {spec["sensor_a"], spec["sensor_b"]} for r in active
                                      ) and result["heldout"]["mse"] < 0.085
        arms[core_type.__name__] = result
    return {"seed": seed, "scenario": setting, "arms": arms}


def collect_plans(model, world, goals):
    rows = []
    for law, tasks in goals.items():
        for g in tasks:
            obs = list(g["init_state"])
            target, sign, delta = g["target_sensor"], g["desired_sign"], g["min_delta"]
            trace = []
            success = False
            for step in range(g["horizon"]):
                action = SafeUnifiedInquiryCore.plan_goal_action(model, obs, target, sign, delta,
                                                                 horizon=g["horizon"] - step)
                nxt = world.deterministic_next_state(obs, action)
                trace.append([obs, action, nxt])
                if sign * (nxt[target] - world.decay_alpha * obs[target]) >= delta:
                    success = True
                    break
                obs = nxt
            rows.append({"law": law, "goal": g, "steps": trace, "success": success})
    return rows


def mixed(seed, setting, shift_kind):
    alpha, noise, bias = SETTINGS[setting]
    reference = MixedRelationalWorld(seed, shift_kind, decay_alpha=alpha, obs_noise_std=noise, init_bias_mode=bias)
    spec = reference.evaluator_spec()
    started = copy.deepcopy(reference)
    shifted = copy.deepcopy(reference)
    shifted.trigger_phase2()
    samples = [{law: w.generate_law_heldout(law, n_states=140) for law in ("A", "B")}
               for w in (started, shifted)]
    goals = shifted.generate_post_shift_goals(n_per_law=8)
    arms = {}
    for core_type in (SafeUnifiedInquiryCore, QualifiedInquiryCore):
        world = copy.deepcopy(reference)
        core = core_type(6, 6)
        phases = []
        for phase, length in enumerate((320, 220), 1):
            if phase == 2:
                world.trigger_phase2()
            raw = observation_loop(core, world, seed ^ (phase * 0x13579BDF), steps=length,
                                   reset_every=14, offset=(320 if phase == 2 else 0))
            laws = {}
            for law in ("A", "B"):
                truth = spec[f"law{law}_p{phase}"]
                claim = f"{truth['action']}:{truth['target']}"
                record = core.memory.get(claim, {})
                model = record.get("live_model") if record.get("status") != "RETRACTED" else None
                scored = heldout(core, samples[phase - 1][law], truth["target"])
                scored.update(found=_rule_matches_spec(model, truth, scored["mse"]),
                              revision=record.get("revision_id", 0), status=record.get("status"), model=model,
                              claim=claim)
                laws[law] = scored
            phases.append({"laws": laws, "raw": raw})
        first, second = [p["laws"] for p in phases]
        affected = spec["shifted_law"]
        detected = [e for _, _, _, events in phases[1]["raw"] for e in events
                    if e.get("claim") == second.get(affected, second["B"])["claim"]
                    and any(word in e["event"] for word in ("COUNTER", "CONTEST", "HOLD", "REVIS", "RETRACT"))]
        planning_rows = collect_plans(core, shifted, goals)
        plan_score = float(np.mean([r["success"] for r in planning_rows]))
        false_revision = shift_kind == "NO_SHIFT" and any(
            0 < first[k]["revision"] < second[k]["revision"] for k in ("A", "B"))
        both = all(first[k]["found"] for k in ("A", "B"))
        recovered = second.get(affected, second["B"])["found"]
        structural = recovered and affected in ("A", "B") and (
            second[affected]["revision"] > first[affected]["revision"])
        arms[core_type.__name__] = {
            "phases": phases, "p1_law_a": first["A"]["found"], "p1_law_b": first["B"]["found"],
            "p1_both": both, "shift_detected": bool(detected), "shift_event_path": detected,
            "recovered": recovered, "structural_recovery": structural,
            "retained_unaffected": all(second[k]["found"] for k in ("A", "B") if k != affected),
            "false_revision": false_revision, "shadow_goal_success": plan_score, "planning": planning_rows,
            "joint": both and all(second[k]["found"] for k in ("A", "B")) and not false_revision
                     and plan_score >= 0.75,
            "qualified_goal_policy": "UNAVAILABLE_WITHOUT_MATCHED_INTERVENTIONS"
                                     if core_type == QualifiedInquiryCore else "FROZEN_EXISTING_POLICY",
            "candidate_evaluations": core.compute_costs["candidate_evaluations"],
        }
    return {"seed": seed, "scenario": setting, "shift_kind": shift_kind, "evaluator_truth": spec, "arms": arms}
