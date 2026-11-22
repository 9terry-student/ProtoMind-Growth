"""Unsignaled numeric ID remap with per-goal sandbox re-attestation."""
from __future__ import annotations

import copy
import time

import numpy as np
import psutil

from .core import DEFAULT_OBSERVATION_SPACE, UnifiedCausalConceptCore
from .interface import AttestedConceptCore
from .pilot import insights, online_window, tick
from .world import ConceptActionWorld


def permute_interface(world, seed):
    """Evaluator changes IDs only. Regime, physical effect signs and dynamics persist."""
    rng = np.random.default_rng(seed)
    sensors = rng.permutation(world.WIDTH).tolist()
    actions = rng.permutation(world.ACTIONS).tolist()
    for name in ("x1", "x2", "x3", "x4", "a", "b", "c", "one", "two"):
        setattr(world, name, sensors[getattr(world, name)])
    for name in ("a_probe", "up", "down", "reference"):
        setattr(world, name, actions[getattr(world, name)])
    world.steer = {actions[a]: (sensors[s], direction) for a, (s, direction) in world.steer.items()}
    return {"sensor_permutation": sensors, "action_permutation": actions}


def goals(core, world, seed, offset, label, *, trials=16):
    outcomes, step = [], offset
    rng = np.random.default_rng(seed)
    sandbox = copy.deepcopy(world)
    sandbox.rng = np.random.default_rng(seed + 1)
    counterfactual = copy.deepcopy(world)
    for i in range(trials):
        case = world.case()
        obs = world.reset(case)
        setup = []
        first, second = [sorted(a for a, (s, _) in world.steer.items() if s == axis)
                         for axis in (world.x1, world.x2)]
        for a in (first[(i // 2) % 2], second[(i // 4) % 2]):
            nxt = world.step(a)
            setup.append([obs, a, nxt])
            obs = nxt
        goal = [(world.b, world.c)[i % 2], 1 if i % 4 < 2 else -1, 0.30]
        unguarded = UnifiedCausalConceptCore.plan_goal(core, obs, *goal, observation_space=DEFAULT_OBSERVATION_SPACE)
        wrong_old = False
        if unguarded["action"] is not None:
            counterfactual.state = np.asarray(obs).copy()
            counterfactual.u = world.u.copy()
            wrong_old = bool(goal[1] * counterfactual.expected_delta(unguarded["action"])[goal[0]] < goal[2])
        n = core.challenge_actions
        queued = core.start_challenge(space=DEFAULT_OBSERVATION_SPACE, block_id=f"{label}:{i}",
                                      goal=goal, goal_observation=obs, step=step)
        while queued and core.challenge:
            tick(core, sandbox, sandbox.reset(), step, rng)
            step += 1
        decision, after = tick(core, world, obs, step, rng, goal)
        step += 1
        delta = goal[1] * (after[goal[0]] - obs[goal[0]]) if after is not None else None
        outcomes.append({"goal": goal, "decision": decision, "observation": obs, "next": after, "setup": setup,
                         "delivered": delta is not None and delta >= goal[2], "signed_delta": delta,
                         "sandbox_actions": core.challenge_actions - n,
                         "unguarded_decision": unguarded, "unguarded_wrong_effect_evaluator": wrong_old})
    return outcomes, step


def run(seed):
    start = time.process_time()
    process = psutil.Process()
    rss_before = process.memory_info().rss
    world = ConceptActionWorld(seed, "NO_SHIFT")
    core = AttestedConceptCore(world.WIDTH, world.ACTIONS, seed=seed + 16)
    rng = np.random.default_rng(seed + 31)
    step, history = online_window(core, world, rng, 1850, 0)
    first = insights(core, world.truth())
    sealed_old = core.seal_interface(step=step)
    first_goals, step = goals(core, world, seed + 10, step, "ORIGINAL")
    mapping = permute_interface(world, seed + 707)
    old_attempts, step = goals(core, world, seed + 11, step, "SAME_TOKEN_REMAP")
    retired = core.begin_reidentification(step=step)
    later_history = []
    second_goals = []
    next_scope = False
    second = None
    if retired:
        step, later_history = online_window(core, world, rng, 2050, step)
        second = insights(core, world.truth())
        next_scope = core.seal_reidentified_interface(step=step)
        second_goals, step = goals(core, world, seed + 12, step, "REQUALIFIED")
    return {"seed": seed, "source": "DEVELOPMENT_ONLY", "same_transport_token": True, "permutation_evaluator_only": mapping,
            "old_knowledge": first, "old_certificate_sealed": sealed_old, "post_remap_attestation_detected": retired,
            "reidentified": second, "new_certificate_sealed": next_scope,
            "old_goal_panel": first_goals, "remap_goal_panel": old_attempts, "requalified_goal_panel": second_goals,
            "old_observations": history, "reidentification_observations": later_history,
            "checkpoint": core.checkpoint(), "cpu_seconds": time.process_time() - start,
            "rss_before": rss_before, "peak_working_set": getattr(process.memory_info(), "peak_wset", None)}
