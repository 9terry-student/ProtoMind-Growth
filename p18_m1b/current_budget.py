"""Charge the guarded arm's fresh challenge against the same total action cap."""
from __future__ import annotations

import copy
import time

import numpy as np
import psutil

from p18_m01_safety.core_m01 import SafeUnifiedInquiryCore
from p18_m1a.concepts import ConceptInquiryCore

from .core import DEFAULT_OBSERVATION_SPACE, UnifiedCausalConceptCore
from .depth_runs import BASELINES, ONLINE_VARIANTS, assess, make_panel, online_planner, run_baseline
from .interface import AttestedConceptCore
from .pilot import online_window, tick
from .world import ConceptActionWorld


GOALS = 16
TRAIN = 1850
ATTESTATION_RESERVE = 16 * GOALS
TOTAL_CAP = TRAIN + ATTESTATION_RESERVE + 3 * GOALS


def run(seed, regime):
    arms = {}
    process = psutil.Process()
    for mode in ONLINE_VARIANTS + BASELINES:
        world = ConceptActionWorld(seed, regime)
        rng = np.random.default_rng(seed + 31)
        arena, tasks = make_panel(seed, regime, 0)
        tasks = tasks[:GOALS]
        cpu, wall, rss = time.process_time(), time.perf_counter(), process.memory_info().rss
        core = None
        diagnostics = {}
        if mode == "M1B_FULL":
            core = AttestedConceptCore(world.WIDTH, world.ACTIONS, seed=seed + 16)
            step, raw = online_window(core, world, rng, TRAIN, 0)
            sealed = core.seal_interface(step=step)
            sandbox = copy.deepcopy(arena)
            sandbox.rng = np.random.default_rng(seed + 14)

            def planner(obs, goal, i):
                nonlocal step
                requested = core.start_challenge(space=DEFAULT_OBSERVATION_SPACE, block_id=i,
                                                 goal=goal, goal_observation=obs, step=step)
                while requested and core.challenge:
                    tick(core, sandbox, sandbox.reset(), step, rng)
                    step += 1
                decision = online_planner(core, step, rng)(obs, goal, 0)
                step += 1
                return decision

            diagnostics["sealed"] = sealed
        elif mode in ONLINE_VARIANTS:
            core = UnifiedCausalConceptCore(world.WIDTH, world.ACTIONS, seed=seed + 16,
                                          reuse=mode != "NO_CONCEPT_REUSE",
                                          qualification_required=mode != "NO_CAUSAL_QUALIFICATION")
            step, raw = online_window(core, world, rng, TRAIN + ATTESTATION_RESERVE, 0)
            planner = online_planner(core, step, rng)
        else:
            states = {"M01_FROZEN": SafeUnifiedInquiryCore(world.WIDTH, world.ACTIONS),
                      "M1A_BATCH": ConceptInquiryCore(world.WIDTH, world.ACTIONS)}
            raw, planner, diagnostics = run_baseline(mode, world, rng, states, seed, 0, 0, TRAIN + ATTESTATION_RESERVE)
        evaluated = assess(arena, tasks, planner, process_step=core.observe if core is not None else None)
        cost = {"training_observations": len(raw) if core is None else core.counts["DISCOVERY"],
                "intervention_actions": 0 if core is None else core.counts["INTERVENTION"],
                "attestation_actions": getattr(core, "challenge_actions", 0),
                "executed_goals": evaluated["executions"], "setup": evaluated["setup_actions"]}
        cost["total_spent"] = sum(cost.values())
        assert cost["total_spent"] <= TOTAL_CAP
        if core is not None:
            diagnostics.update(candidate_evaluations=core.evaluations, records=core.records, events=core.events,
                               qualification_trials=core.trial_log, interface_events=getattr(core, "interface_events", []))
        arms[mode] = {"outcomes": evaluated, "raw": raw, "cost": cost, "model_details": diagnostics,
                      "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.perf_counter() - wall,
                      "rss_start": rss, "rss_end": process.memory_info().rss,
                      "cumulative_peak": getattr(process.memory_info(), "peak_wset", None),
                      "scoped_executions": sum(g["decision"]["decision_mode"] == "QUALIFIED_GOAL"
                                               for g in evaluated["trials"])}
    return {"seed": seed, "regime": regime, "one_world_sample": True, "common_total_action_cap": TOTAL_CAP, "arms": arms}
