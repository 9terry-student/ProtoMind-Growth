"""Paired, budget-accounted development comparisons across the three world types."""
from __future__ import annotations

import copy
import itertools
import json
import time
import warnings

import numpy as np
import psutil

from p18_m0_unified.core_unified import digest
from p18_m01_safety.core_m01 import SafeUnifiedInquiryCore
from p18_m1a.baselines import fit_flat
from p18_m1a.concepts import ConceptInquiryCore

from .core import DEFAULT_OBSERVATION_SPACE, UnifiedCausalConceptCore
from .pilot import insights, online_window, tick
from .world import ConceptActionWorld


ONLINE_VARIANTS = ("M1B_FULL", "NO_CONCEPT_REUSE", "NO_CAUSAL_QUALIFICATION")
BASELINES = ("M01_FROZEN", "M1A_BATCH", "FLAT_STRONG", "CAPACITY_MATCHED")
LEARNING_BUDGET = (1850, 2250)
N_GOALS = 48


def make_panel(seed, regime, phase, *, transfer=False, relayout=False, noise=0.018):
    world = ConceptActionWorld(seed + 700_000, regime, layout_seed=seed + (100_000 if relayout else 0))
    if phase:
        world.shift()
    world.noise = noise
    panel = []
    for trial in range(N_GOALS):
        initial_seed = seed + 1_000_000 + phase * 1000 + trial
        case = world.case(shifted_distribution=transfer)
        perturbation = list(world.steer)
        # All arms see the same public goal state after two costed setup actions.
        pair = [perturbation[trial % 4], perturbation[(trial // 4) % 4]]
        desired = 1 if (trial // 2) % 2 == 0 else -1
        target = (world.b, world.c)[trial % 2]
        panel.append({"case": case.tolist(), "noise_seed": initial_seed, "setup": pair,
                      "goal": [target, desired, 0.30]})
    return world, panel


def assess(world, panel, planner, *, process_step=None):
    raw = []
    for i, task in enumerate(panel):
        world.rng = np.random.default_rng(task["noise_seed"])
        obs = world.reset(task["case"])
        setup = []
        for act in task["setup"]:
            nxt = world.step(act)
            setup.append([obs, act, nxt])
            obs = nxt
        target, sign, minimum = task["goal"]
        decision = planner(obs, task["goal"], i)
        action = decision["action"]
        const = None if action is None else float(sign * world.expected_delta(action)[target])
        nxt = None if action is None else world.step(action)
        delta = None if nxt is None else float(sign * (nxt[target] - obs[target]))
        if nxt is not None and process_step is not None:
            process_step(nxt)
        raw.append({"goal": task["goal"], "setup": setup, "pre": obs, "decision": decision, "post": nxt,
                    "signed_delta": delta, "true_signed_effect": const,
                    "success": delta is not None and delta >= minimum,
                    "wrong_effect": const is not None and const < minimum,
                    "failure_cost": float(minimum if delta is None else max(0.0, minimum - delta))})
    wins = sum(r["success"] for r in raw)
    executions = sum(r["decision"]["action"] is not None for r in raw)
    return {"trials": raw, "success": wins / len(raw), "conditional_success": wins / executions if executions else None,
            "abstention": 1 - executions / len(raw), "wrong_effect_per_goal": sum(r["wrong_effect"] for r in raw) / len(raw),
            "wrong_effect_per_execution": sum(r["wrong_effect"] for r in raw) / executions if executions else None,
            "executions": executions, "setup_actions": len(raw) * 2, "actions_until_success": 1 if wins else None,
            "average_failure_cost": float(np.mean([r["failure_cost"] for r in raw]))}


def online_planner(core, step, rng, *, observation_space=DEFAULT_OBSERVATION_SPACE):
    def plan(obs, goal, i):
        q = core.prepare(obs, step=step + i, goal=goal, observation_space=observation_space)
        return core.act(draw=int(rng.integers(2**31)), effective_question=q["selected"])
    return plan


def forecast_planner(forecast, actions):
    def plan(obs, goal, i):
        target, sign, _ = goal
        forecasts = [float(sign * forecast(obs, a, target)) for a in range(actions)]
        return {"action": int(np.argmax(forecasts)), "decision_mode": "PREDICTIVE_COMPARATOR",
                "forecasts": forecasts}
    return plan


def ablations(core, seed, regime, phase):
    source = [key for key, node in core.records.items() if node["reified"] and node["status"] == "LIVE"]
    w, panel = make_panel(seed, regime, phase)
    original_states = []
    for task in panel:
        w.rng = np.random.default_rng(task["noise_seed"])
        obs = w.reset(task["case"])
        for action in task["setup"]:
            obs = w.step(action)
        original_states.append(obs)
    rng = np.random.default_rng(seed + 234)
    order = rng.permutation(len(panel))
    tests = ["INTACT", "MASK", "SHUFFLE"]
    if any(core.snapshots.get(k) for k in source):
        tests.append("STALE")
    out = {}
    for ablation in tests:
        def diagnostic(obs, goal, i):
            substitutions = {}
            for key in source:
                if ablation == "MASK":
                    substitutions[key] = 0.0
                elif ablation == "SHUFFLE":
                    substitutions[key] = core.predict_record(core.records[key], original_states[order[i]])
                elif ablation == "STALE" and core.snapshots.get(key):
                    from p18_m0_unified.core_unified import eval_model_delta
                    substitutions[key] = eval_model_delta(core.snapshots[key][-1]["model"], obs)
            return core.plan_goal(obs, *goal, observation_space=DEFAULT_OBSERVATION_SPACE,
                                  diagnostic={"replacements": substitutions})
        out[ablation] = assess(w, panel, diagnostic)
    return out


def train_frozen(core, world, rng, budget, step):
    raw = []
    for i in range(budget):
        obs = world.reset()
        query = core.prepare(obs, step=step + i)
        decision = core.act(draw=int(rng.integers(2**31)), effective_question=query["selected"])
        nxt = world.step(decision["action"])
        core.observe(nxt)
        raw.append([obs, decision["action"], nxt])
    return raw


def collect_balanced(world, budget, seed):
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < budget:
        for action in rng.permutation(world.ACTIONS):
            obs = world.reset()
            rows.append([obs, int(action), world.step(int(action))])
            if len(rows) >= budget:
                break
    return rows


def separated(rows):
    train, validation, seen = [], [], {}
    for row in rows:
        a = row[1]
        seen[a] = seen.get(a, 0) + 1
        (validation if seen[a] % 3 == 0 else train).append(row)
    return train, validation


def run_baseline(arm, world, rng, train_state, seed, phase, step, budget):
    if arm == "M01_FROZEN":
        model = train_state[arm]
        experience = train_frozen(model, world, rng, budget, step)
        planner = lambda obs, g, i: {"action": model.plan_goal_action(obs, *g, horizon=1,
                                                                     record_reuse_step=step + i),
                                     "decision_mode": "M01_EXISTING_PLANNER"}
        evidence = {"memory": copy.deepcopy(model.memory), "candidate_evaluations": model.compute_costs["candidate_evaluations"]}
    else:
        experience = collect_balanced(world, budget, seed + phase)
        train, val = separated(experience)
        if arm == "M1A_BATCH":
            model = train_state[arm]
            if phase:
                model.monitor(val, "SECOND_BATCH")
            raw = model.raw_relations(train, val)
            model.promote_concepts(raw, f"BATCH_{phase}")
            model.discover_upper(train, val, raw, f"BATCH_{phase}", mode="M1_FULL", seed=seed)
            def forecast(obs, a, t):
                node = model.live_relation(a, t)
                return 0.0 if node is None else model.forecast_node(node, np.asarray([obs]), record="BATCH_GOAL")[0]
            evidence = {"records": copy.deepcopy(model.nodes), "events": copy.deepcopy(model.events),
                        "candidate_evaluations": model.evaluations}
        else:
            models, model_info = {}, {}
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Orthogonal matching pursuit ended prematurely.*",
                                        category=RuntimeWarning)
                for a, t in itertools.product(range(world.ACTIONS), range(world.WIDTH)):
                    models[a, t], model_info[f"{a}:{t}"] = fit_flat(train, val, a, t,
                                                                      strong=arm == "FLAT_STRONG", seed=seed)
            def forecast(obs, a, t):
                return models[a, t](np.asarray([obs]))[0]
            evidence = {"models": model_info, "fit_calls": sum(v["fits"] for v in model_info.values())}
        planner = forecast_planner(forecast, world.ACTIONS)
    return experience, planner, evidence


def learning_curve(core, raw, world, seed, phase):
    """Both flat models see exactly the online run's observational rows."""
    observations = [[obs, d["action"], nxt] for _, obs, d, nxt in raw if d["decision_mode"] == "DISCOVERY"]
    w, panel = make_panel(seed, world.regime, phase)
    milestones = []
    for limit in (144, 288, 480, 720, len(observations)):
        if limit > len(observations) or any(x["observational_rows"] == limit for x in milestones):
            continue
        train, val = separated(observations[:limit])
        if min(sum(a == act for _, a, _ in val) for act in range(world.ACTIONS)) < 4:
            continue
        result = {"observational_rows": limit}
        for mode in ("FLAT_STRONG", "CAPACITY_MATCHED"):
            start = time.process_time()
            losses, fits = [], 0
            for action, target in itertools.product((world.up, world.down), (world.b, world.c)):
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Orthogonal matching pursuit ended prematurely.*",
                                            category=RuntimeWarning)
                    pred, info = fit_flat(train, val, action, target, strong=mode == "FLAT_STRONG", seed=seed)
                fits += info["fits"]
                for test in panel:
                    w.rng = np.random.default_rng(test["noise_seed"])
                    obs = w.reset(test["case"])
                    for a in test["setup"]:
                        obs = w.step(a)
                    actual = w.step(action)[target] - obs[target]
                    losses.append(float((pred(np.asarray([obs]))[0] - actual) ** 2))
            result[mode] = {"heldout_mse": float(np.mean(losses)), "cpu_seconds": time.process_time() - start,
                            "fit_calls": fits}
        milestones.append(result)
    prefix = {str(step): i + 1 for i, step in enumerate([r[0] for r in raw if r[2]["decision_mode"] == "DISCOVERY"])}
    true_upper = set(world.truth()["upper"])
    events = [{"claim": event["claim"], "step": event["step"],
               "observational_rows_at_event": prefix.get(str(event["step"])), "event": event["event"]}
              for event in core.events if event["claim"] in true_upper and str(event["step"]) in prefix
              and event["event"] in ("PREDICTIVE_APPROVAL", "PREDICTIVE_REVISION")]
    return {"flat_curve": milestones, "online_upper_events": events}


def run_world(seed, regime, *, budgets=LEARNING_BUDGET, arms=ONLINE_VARIANTS + BASELINES):
    cases = {}
    process = psutil.Process()
    for arm in arms:
        world = ConceptActionWorld(seed, regime)
        rng = np.random.default_rng(seed + 31)
        online = arm in ONLINE_VARIANTS
        core = UnifiedCausalConceptCore(world.WIDTH, world.ACTIONS, seed=seed + 16,
                                      reuse=arm != "NO_CONCEPT_REUSE",
                                      qualification_required=arm != "NO_CAUSAL_QUALIFICATION") if online else None
        train_state = {}
        if arm == "M01_FROZEN":
            train_state[arm] = SafeUnifiedInquiryCore(world.WIDTH, world.ACTIONS)
        if arm == "M1A_BATCH":
            train_state[arm] = ConceptInquiryCore(world.WIDTH, world.ACTIONS)
        offset = 0
        phases = []
        for phase, budget in enumerate(budgets):
            if phase:
                world.shift()
            cpu_start, wall_start = time.process_time(), time.perf_counter()
            rss_start = process.memory_info().rss
            if online:
                previous = core.counts.copy()
                _, raw = online_window(core, world, rng, budget, offset)
                planner = online_planner(core, offset + budget, rng)
                evidence = insights(core, world.truth())
                evidence["candidate_evaluations"] = core.evaluations
                training_cost = {k: v - previous[k] for k, v in core.counts.items()}
            else:
                raw, planner, evidence = run_baseline(arm, world, rng, train_state, seed, phase, offset, budget)
                training_cost = {"DISCOVERY": len(raw), "INTERVENTION": 0}
            w, panel = make_panel(seed, regime, phase)
            goal_results = assess(w, panel, planner, process_step=core.observe if online else None)
            cpu = time.process_time() - cpu_start
            frame = {"experience": raw, "knowledge": evidence, "goal_results": goal_results,
                     "action_cost": {**training_cost, "GOAL": goal_results["executions"],
                                     "ENVIRONMENT_GOAL_SETUP": goal_results["setup_actions"]},
                     "cost": {"cpu_seconds": cpu, "wall_seconds": time.perf_counter() - wall_start,
                              "rss_start": rss_start, "rss_end": process.memory_info().rss,
                              "process_peak_working_set": getattr(process.memory_info(), "peak_wset", None)}}
            if online:
                checkpoint = core.checkpoint()
                state = json.loads(json.dumps(checkpoint, allow_nan=False))
                frame["checkpoint_equal"] = digest(UnifiedCausalConceptCore.restore(state).checkpoint()) == digest(state)
                frame["checkpoint_bytes"] = len(json.dumps(state, separators=(",", ":")).encode())
                pp = checkpoint["m1b"]["state"]
                frame.update(records=pp["records"], snapshots=pp["snapshots"], events=pp["events"], trials=pp["trial_log"])
                if arm == "M1B_FULL":
                    frame["ablations"] = ablations(core, seed, regime, phase)
                    frame["experience_curve"] = learning_curve(core, raw, world, seed, phase)
                    if phase == 0:
                        for name, settings, observation_space in (
                            ("DISTRIBUTION_NOISE", {"transfer": True, "noise": 0.055}, DEFAULT_OBSERVATION_SPACE),
                            ("UNMAPPED_LAYOUT", {"relayout": True}, None),
                            ("CHANGED_PUBLIC_LAYOUT", {"relayout": True}, "new-numeric-session"),
                            ("UNANNOUNCED_REMAP", {"relayout": True}, DEFAULT_OBSERVATION_SPACE),
                        ):
                            w, panel = make_panel(seed, regime, phase, **settings)
                            frame[name] = assess(w, panel, lambda obs, g, _: core.plan_goal(
                                obs, *g, observation_space=observation_space))
            phases.append(frame)
            offset += budget + N_GOALS
        cases[arm] = phases
    return {"seed": seed, "regime": regime, "evaluator_truth": ConceptActionWorld(seed, regime).truth(), "arms": cases}
