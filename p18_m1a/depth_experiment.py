"""Development trials for depth two, model ablation, transfer and revision."""
from __future__ import annotations

import copy
import itertools
import json
import time

import numpy as np
import psutil

from p18_m01_safety.core_m01 import SafeUnifiedInquiryCore
from p18_m0_unified.core_unified import digest

from .baselines import fit_flat
from .concepts import ConceptInquiryCore, LIVE, matrices, mse, predict
from .worlds import HierarchicalRelationalWorld


MODES = ("M1_FULL", "NO_REIFICATION", "NO_CONCEPT_REUSE", "SHUFFLED_CONCEPT",
         "STALE_CONCEPT", "FLAT_STRONG", "CAPACITY_MATCHED")


def collect(world, collector, size, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(size * world.ACTIONS):
        obs = world.reset()
        action = collector.experiment_action(rng)
        rows.append([obs, action, world.step(action)])
    return rows


def test_panel(world, seed):
    cases, rows = [], []
    for i, signs in enumerate(list(itertools.product((-1, 1), repeat=3)) * 12):
        state = world.case(signs)
        noise_seed = seed + 17 * i
        cases.append((state.tolist(), noise_seed))
        for action in range(world.ACTIONS):
            obs, after = execute(world, state, noise_seed, action)
            rows.append([obs, action, after])
    return cases, rows


def execute(world, state, noise_seed, action):
    previous_rng = world.rng
    world.rng = np.random.default_rng(noise_seed)
    before, after = world.reset(state), world.step(action)
    world.rng = previous_rng
    return before, after


def assess(world, cases, panel, forecasters):
    actions = range(world.ACTIONS)
    claims = [(world.a_probe, world.a_output), (world.b_probe, world.b_output),
              (world.quiet, world.b_output), (world.unrelated_probe, world.unrelated)]
    heldout = {}
    for action, target in claims:
        actual_x, actual_y = matrices(panel, action, target)
        prediction = forecasters[(action, target)](actual_x, "HELDOUT")
        heldout[f"{action}:{target}"] = {"actual": actual_y.tolist(), "prediction": prediction.tolist(),
                                       "mse": mse(prediction, actual_y)}
    goals = []
    test_x = np.asarray([state for state, _ in cases])
    forecasts = {a: forecasters[(a, world.b_output)](test_x, "PLAN") for a in actions}
    for i, (state, noise_seed) in enumerate(cases):
        sign = -1 if i % 3 == 0 else 1
        scores = [float(sign * forecasts[a][i]) for a in actions]
        chosen = ConceptInquiryCore.select_goal_action(scores)
        before, after = execute(world, state, noise_seed, chosen)
        achieved = sign * (after[world.b_output] - before[world.b_output])
        goals.append({"goal_sign": sign, "chosen": chosen, "scores": scores, "realized": achieved,
                      "success": bool(achieved >= 0.30), "post": after})
    return {"heldout": heldout, "law_a_mse": heldout[f"{world.a_probe}:{world.a_output}"]["mse"],
            "law_b_mse": heldout[f"{world.b_probe}:{world.b_output}"]["mse"],
            "other_mse": heldout[f"{world.unrelated_probe}:{world.unrelated}"]["mse"],
            "goal_success": float(np.mean([g["success"] for g in goals])), "goals": goals}


def compare(world, seed, context, train, validation, panel, cases, graphs, *, monitor=None):
    process = psutil.Process()
    result = {}
    for mode in MODES:
        rss_start, start, wall = process.memory_info().rss, time.process_time(), time.perf_counter()
        info, forecasters = {}, {}
        if mode in ("FLAT_STRONG", "CAPACITY_MATCHED"):
            for a, t in itertools.product(range(world.ACTIONS), range(world.WIDTH)):
                f, model = fit_flat(train, validation, a, t, strong=mode == "FLAT_STRONG", seed=seed % (2**32))
                forecasters[(a, t)] = lambda x, _record, pred=f: pred(x)
                info[f"{a}:{t}"] = model
            result[mode] = assess(world, cases, panel, forecasters)
            result[mode].update(model_info=info, flat_fits=sum(m["fits"] for m in info.values()))
        else:
            core = graphs[mode]
            candidate_before = core.evaluations
            if monitor is not None:
                core.monitor(monitor, context)
                held = copy.deepcopy(core.nodes)
            else:
                held = None
            raw = core.raw_relations(train, validation)
            if mode != "NO_REIFICATION":
                core.promote_concepts(raw, context)
            found = core.discover_upper(train, validation, raw, context, mode=mode, seed=seed)
            for (a, t), entry in found.items():
                node = core.live_relation(a, t)
                if node is not None:
                    forecasters[(a, t)] = lambda x, path, node=node: core.forecast_node(node, x, record=path)
                elif mode in ("M1_FULL", "NO_REIFICATION", "NO_CONCEPT_REUSE"):
                    mean = float(matrices(train, a, t)[1].mean())
                    forecasters[(a, t)] = lambda x, _path, mean=mean: np.full(len(x), mean)
                else:
                    def diagnostic(x, path, a=a, t=t, entry=entry):
                        aug, _ = core.features(x, a, t, mode, np.random.default_rng(seed + 41 + a * 7 + t))
                        return predict(entry["model"], aug)
                    if entry["evidence"]["mse"] < min(0.04, 0.55 * entry["evidence"]["constant_mse"]):
                        forecasters[(a, t)] = diagnostic
                    else:
                        mean = float(matrices(train, a, t)[1].mean())
                        forecasters[(a, t)] = lambda x, _path, mean=mean: np.full(len(x), mean)
                info[f"{a}:{t}"] = entry
            result[mode] = assess(world, cases, panel, forecasters)
            evaluated = result[mode]
            b = found[(world.b_probe, world.b_output)]
            a_key = f"concept:{world.a_probe}:{world.a_output}"
            b_key = f"relation:{world.b_probe}:{world.b_output}"
            a_node = core.nodes.get(a_key)
            b_node = core.live_relation(world.b_probe, world.b_output)
            model = raw[(world.a_probe, world.a_output)]["model"]
            evaluated.update(
                law_a_found=(set([model.get("s1"), model.get("s2")]) == {world.x1, world.x2}
                             and raw[(world.a_probe, world.a_output)]["evidence"]["mse"] < 0.04),
                concept_promoted=(a_node is not None and a_node["status"] == LIVE),
                law_b_found=b["evidence"]["mse"] < min(0.04, 0.55 * b["evidence"]["constant_mse"])
                            and evaluated["law_b_mse"] < 0.04,
                law_b_uses_concept=b["uses_concept"], concept_graph=copy.deepcopy(core.nodes),
                held_graph=held, events=copy.deepcopy(core.events), model_info=info,
                candidate_evaluations=core.evaluations - candidate_before,
                checkpoint_bytes=len(json.dumps(core.checkpoint(), separators=(",", ":")).encode()),
                restore_equal=digest(ConceptInquiryCore.restore(json.loads(json.dumps(core.checkpoint()))).checkpoint())
                              == digest(core.checkpoint()))
            if mode == "M1_FULL" and b_node and b_node["depends_on"]:
                masked = dict(forecasters)
                for a in range(world.ACTIONS):
                    dependent = core.live_relation(a, world.b_output)
                    if dependent is not None and dependent["depends_on"]:
                        masked[(a, world.b_output)] = lambda x, path, node=dependent: core.forecast_node(
                            node, x, override=lambda values: np.full(len(values), values.mean()))
                evaluated["mask_at_inference"] = assess(world, cases, panel, masked)
            if context == "AFTER_SHIFT" and mode == "M1_FULL" and a_key in core.snapshots:
                restored = ConceptInquiryCore.restore(core.checkpoint())
                evaluated["stale_rollback_refused"] = not restored.rollback(a_key, validation, context)
                evaluated["previous_b_held"] = held.get(b_key, {}).get("status") == "HOLD"
                stale = {key: versions[0]["model"] for key, versions in core.snapshots.items()
                         if versions and versions[0]["kind"] == "CONCEPT"}
                swapped = dict(forecasters)
                for a in range(world.ACTIONS):
                    node = core.live_relation(a, world.b_output)
                    if node and node["depends_on"]:
                        swapped[(a, world.b_output)] = lambda x, path, node=node: core.forecast_node(
                            node, x, substitute=stale)
                evaluated["stale_at_inference"] = assess(world, cases, panel, swapped)
        memory = process.memory_info()
        result[mode].update(cpu_seconds=time.process_time() - start, wall_seconds=time.perf_counter() - wall,
                            rss_before=rss_start, rss_after=memory.rss,
                            process_peak_working_set=getattr(memory, "peak_wset", None))
    return result


def run_depth(seed, include_frozen=True, evaluate_transfer=True):
    collector = ConceptInquiryCore(7, 4)
    graphs = {mode: ConceptInquiryCore(7, 4) for mode in MODES[:5]}
    world = HierarchicalRelationalWorld(seed)
    frozen = SafeUnifiedInquiryCore(7, 4)
    original_frozen = None
    n_frozen = 0
    initial_graphs = None
    out = {}
    contexts = ["COLD_START", "AFTER_SHIFT"]
    if evaluate_transfer:
        contexts.append("INDEPENDENT_ENVIRONMENT")
    for offset, context in enumerate(contexts):
        monitor = None
        if context == "AFTER_SHIFT":
            world.phase = 2
            monitor = collect(world, collector, 24, seed + 9)
        elif context == "INDEPENDENT_ENVIRONMENT":
            world = HierarchicalRelationalWorld(seed + 100_000, layout_seed=seed, transfer=True)
            world.b_scale *= -0.72
            graphs = {m: ConceptInquiryCore.restore(c) for m, c in initial_graphs.items()}
            frozen = SafeUnifiedInquiryCore.restore(original_frozen)
            n_frozen = sum(frozen.action_counts)
            monitor = collect(world, collector, 24, seed + 19)
        split_seed = seed + 10 * offset
        train = collect(world, collector, 64 if context != "INDEPENDENT_ENVIRONMENT" else 36, split_seed + 1)
        validation = collect(world, collector, 40, split_seed + 2)
        cases, panel = test_panel(world, split_seed + 3)
        arm_results = compare(world, seed, context, train, validation, panel, cases, graphs, monitor=monitor)
        if include_frozen:
            # Replay the common numerical experience as assigned probes for the frozen comparator.
            for obs, action, nxt in (monitor or []) + train + validation:
                frozen.prepare(obs, step=n_frozen)
                frozen._last_action = action
                frozen.observe(nxt)
                n_frozen += 1
            def frozen_forecast(a, target):
                return lambda x, _path: np.asarray([frozen.predict_next_state(v, a)[target] - v[target] for v in x])
            frozen_models = {(a, t): frozen_forecast(a, t) for a, t in
                             itertools.product(range(world.ACTIONS), range(world.WIDTH))}
            arm_results["FROZEN_M01"] = assess(world, cases, panel, frozen_models)
            arm_results["FROZEN_M01"]["memory"] = copy.deepcopy(frozen.memory)
        out[context] = {"training": train, "validation": validation, "test_panel": panel, "test_cases": cases,
                        "monitor": monitor, "arms": arm_results,
                        "m1_checkpoint": graphs["M1_FULL"].checkpoint(),
                        "action_budget": {"training": len(train), "validation": len(validation),
                                          "monitor": 0 if monitor is None else len(monitor),
                                          "test_panel": len(panel), "test_execution": len(cases)}}
        if offset == 0:
            initial_graphs = {m: c.checkpoint() for m, c in graphs.items()}
            original_frozen = frozen.checkpoint()
    return {"seed": seed, "results": out, "checkpoints": {m: c.checkpoint() for m, c in graphs.items()}}
