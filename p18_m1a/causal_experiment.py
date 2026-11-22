"""Development comparison of frozen observational gates and action experiments."""
from __future__ import annotations

import itertools
import random
import time

import numpy as np

from p18_m01_safety.core_m01 import SafeUnifiedInquiryCore
from p18_m0_unified.core_unified import eval_model_delta

from .causal import QualifiedInquiryCore
from .worlds import SteerableCausalWorld


def observation_loop(core, world, seed, *, steps=330, reset_every=1, offset=0):
    rng = random.Random(seed)
    raw = []
    obs = world.reset()
    for i in range(steps):
        if i and i % reset_every == 0:
            obs = world.reset()
        query = core.prepare(obs, step=offset + i)
        decision = core.act(draw=rng.randrange(world.ACTIONS), effective_question=query["selected"])
        nxt = world.step(decision["action"])
        update = core.observe(nxt)
        raw.append([obs, decision, nxt, update["updates"]])
        obs = nxt
    return raw


def execute_plan(world, plan, seed):
    rng = random.Random(seed)
    blocks = []
    for _ in range(24):
        case = world.case()
        arms = list(itertools.product(range(4), range(2)))
        rng.shuffle(arms)
        block = {}
        for quadrant, order in arms:
            obs = world.reset(case)
            trial = {"start": obs, "steps": []}
            steer = plan["arms"][str(quadrant)]
            for action in steer[::1 if order == 0 else -1] + [plan["action"]]:
                nxt = world.step(action)
                trial["steps"].append({"action": action, "pre": obs, "post": nxt})
                obs = nxt
            block[f"{quadrant}:{order}"] = trial
        blocks.append(block)
    return blocks


def run_world(seed, regime):
    clocks = []
    observations = {}
    for core_type in (SafeUnifiedInquiryCore, QualifiedInquiryCore):
        start = time.process_time()
        core = core_type(6, 6)
        world = SteerableCausalWorld(seed, regime)
        raw = observation_loop(core, world, seed)
        clocks.append(time.process_time() - start)
        observations[core_type.__name__] = {"raw": raw, "steerable": core.direct_controllable_sensors(),
                                             "memory": core.memory, "predictive": core.predictive_only_records,
                                             "compute": core.compute_costs}
    assert [row[:3] for row in observations["SafeUnifiedInquiryCore"]["raw"]] == [row[:3] for row in raw]

    candidates = {claim: rec["candidate"] for claim, rec in core.predictive_only_records.items()
                  if rec.get("op") in ("PARTITION_2D", "PRODUCT_2D")}
    candidates.update({claim: rec["live_model"] for claim, rec in core.memory.items()
                       if rec["status"] == "APPROVED" and rec["live_model"]["op"] in ("PARTITION_2D", "PRODUCT_2D")})
    results = {}
    for claim, model in candidates.items():
        action, target = map(int, claim.split(":"))
        _, y, alpha = core._claim_xy(action, target)
        model = dict(model, decay_alpha=model.get("decay_alpha", alpha))
        hold = SteerableCausalWorld(seed, regime)
        hold.rng = np.random.default_rng(seed + 1_000_000)
        calibration = SteerableCausalWorld(seed, regime)
        calibration.rng = np.random.default_rng(seed + 4_000_000)
        calibration_errors = []
        for _ in range(64):
            before = calibration.reset()
            nxt = calibration.step(action)
            actual = nxt[target] - model["decay_alpha"] * before[target]
            calibration_errors.append([(actual - eval_model_delta(model, before)) ** 2,
                                       (actual - float(np.mean(y))) ** 2])
        model_error, constant_error = np.mean(calibration_errors, axis=0)
        plan = core.design(claim, model)
        data = {"calibration_errors": calibration_errors, "plan": plan,
                "status": "PREDICTIVE_ONLY" if model_error < 0.55 * constant_error else "UNCERTAIN_ABSTAIN"}
        if plan is not None and data["status"] == "PREDICTIVE_ONLY":
            data["status"] = "INTERVENTION_ELIGIBLE"
            trial_world = SteerableCausalWorld(seed, regime)
            trial_world.rng = np.random.default_rng(seed + 2_000_000)
            data["blocks"] = execute_plan(trial_world, plan, seed + 3_000_000)
            data["qualification"] = core.qualify(plan, data["blocks"], path_observations=3)
        scores = []
        for _ in range(128):
            before = hold.reset()
            nxt = hold.step(action)
            actual = nxt[target] - model["decay_alpha"] * before[target]
            scores.append([before, nxt, actual, eval_model_delta(model, before), float(np.mean(y))])
        mse_model = float(np.mean([(s[2] - s[3]) ** 2 for s in scores]))
        mse_constant = float(np.mean([(s[2] - s[4]) ** 2 for s in scores]))
        data.update(observational_mse=mse_model, constant_mse=mse_constant, heldout=scores)
        results[claim] = data
    key = f"{world.read}:{world.target}"
    frozen = observations["SafeUnifiedInquiryCore"]["memory"].get(key, {})
    return {"seed": seed, "regime": regime, "evaluator_truth": {"claim": key,
            "pair": [world.x1, world.x2], "direct_sensor_interaction": world.oracle_sensor_interaction()},
            "frozen_verified": frozen.get("epistemic_class") == "CAUSAL_VERIFIED",
            "observations": observations, "candidates": results, "observational_cpu_seconds": clocks}
