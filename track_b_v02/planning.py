"""Optional three-action numeric goal trial with cloned evaluation starts."""
from itertools import product

import numpy as np

from track_b_origin.environment import ACTIONS, World
from track_b_origin.representation import advance, initial

MODES = ("random", "noncell", "cells", "ablation", "single_step", "capacity")


def distance(obs, goal):
    return np.linalg.norm(obs[..., [0, 2]]-goal, axis=-1)


def action_plan(history, model, bank, cells, goal, horizon, budget):
    plans = np.array(list(product(range(ACTIONS), repeat=horizon)))
    rollout = np.repeat(history[None], len(plans), axis=0)
    routes = []
    for step in range(horizon):
        actions = plans[:, step]
        pred = model.predict(rollout, actions)[0]
        pred, selected, _, _ = bank.route(rollout, actions, pred, cells=cells)
        routes.append(selected)
        if step == 0:
            first = pred
        rollout = advance(rollout, actions, pred)
    chosen = int(np.argmin(distance(pred, goal)))
    budget["simulated_rows"] += len(plans)*horizon
    budget["selected_path_cell_uses"] += sum(int(ids[chosen] >= 0) for ids in routes)
    return int(plans[chosen, 0]), first[chosen]


def planning(config, agent, capacity):
    rng = np.random.default_rng(config.environment_seed+140_000)
    report = []
    live = list(agent.bank.live.values())
    # Choose the most supported fitting cell using its recorded training evidence only.
    ablate = max(live, key=lambda c: len(c.evidence), default=None)
    for variant in (0, 2):
        world = World(config.kind, config.environment_seed+130_000+variant, variant)
        for episode in range(8):
            history = initial(world.reset())
            goal = np.array([rng.choice([-.7, .7]), rng.uniform(-.65, .65)])
            random_actions = rng.integers(ACTIONS, size=3)
            for mode in MODES:
                env = world.clone()
                h = history
                model = capacity if mode == "capacity" else agent.model
                cells = live if mode in ("cells", "single_step", "ablation") else []
                if mode == "ablation":
                    cells = [c for c in cells if c is not ablate]
                result = dict(variant=variant, episode=episode, mode=mode, goal=goal, steps=[],
                              simulated_rows=0, selected_path_cell_uses=0,
                              removed_id=ablate.identity if mode == "ablation" and ablate else None)
                for t in range(3):
                    if mode == "random":
                        action, predicted = int(random_actions[t]), None
                    else:
                        horizon = 1 if mode == "single_step" else 3-t
                        action, predicted = action_plan(h, model, agent.bank, cells, goal, horizon, result)
                    observed = env.step(action)
                    result["steps"].append(dict(action=action, prediction=predicted, observed=observed,
                                                prediction_mse=float(((predicted-observed)**2).mean())
                                                if predicted is not None else None))
                    h = advance(h, action, observed)
                    if distance(observed, goal) <= .30:
                        break
                result["distance"] = float(distance(observed, goal))
                result["success"] = result["distance"] <= .30
                report.append(result)
    return report
