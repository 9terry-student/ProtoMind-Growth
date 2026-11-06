"""Read-only functional probe and action/cell interventions."""
import numpy as np

from track_b_origin.environment import ACTIONS, EPISODE, OBS
from track_b_origin.representation import advance, initial
from track_b_v03.worlds import world

from .alignment import Alignment, mse, prediction
from .decision import gate_margins, measure, verdict


def compare_identity(model, banks, data):
    x, a, y = data.arrays()
    identity = Alignment(np.eye(OBS), np.zeros(OBS))
    rows = {}
    for name, bank in banks.items():
        pairs = []
        cells = list(bank.live.values())
        for j, first in enumerate(cells):
            for second in cells[j+1:]:
                if first.action!=second.action:
                    continue
                p, p_ids, _, _ = prediction(model, identity, (first,), x, a)
                q, q_ids, _, _ = prediction(model, identity, (second,), x, a)
                selected = (p_ids>=0)&(q_ids>=0)
                if selected.any():
                    pairs.append(dict(cells=[[c.identity,c.revision] for c in (first,second)],
                                      overlap=int(selected.sum()),
                                      evidence=[data.ids[i] for i in np.flatnonzero(selected)],
                                      effect_distance_ratio=mse(p[selected], q[selected])/
                                      max(mse(p[selected], x[selected,:OBS]), 1e-12),
                                      first_mse=mse(y[selected], p[selected]),
                                      second_mse=mse(y[selected], q[selected])))
        rows[name] = pairs
    return rows


def causal_probe(config, model, bank, preregister):
    seed = config.environment_seed+300000
    env = world(config.kind, seed, 0)
    random = np.random.default_rng(seed+99)
    history = initial(env.reset())
    states, outcomes, goals = [], [], []
    for i in range(64):
        actual = np.stack([env.clone().step(a) for a in range(ACTIONS)])
        states.append(history.copy())
        outcomes.append(actual)
        goals.append(actual[int(random.integers(ACTIONS))])
        a = int(random.integers(ACTIONS))
        history = advance(history, a, env.step(a))
        if (i+1)%EPISODE==0:
            history = initial(env.reset())
    truth = np.stack(outcomes)
    goals = np.stack(goals)
    x = np.repeat(np.stack(states), ACTIONS, axis=0)
    a = np.tile(np.arange(ACTIONS), len(states))
    ident = Alignment(np.eye(OBS), np.zeros(OBS))
    active = tuple(bank.live.values())
    arms = {"live":active, "ablate_all":()}
    for cell in active:
        first = min((rev for (i, rev) in bank.snapshots if i==cell.identity))
        arms[f"remove/{cell.identity}"] = tuple(c for c in active if c is not cell)
        arms[f"replace/{cell.identity}"] = tuple(bank.snapshots[c.identity, first] if c is cell else c
                                                for c in active)
    plans = {}
    for name, cells in arms.items():
        predicted, routed, scores, correction = prediction(model, ident, cells, x, a)
        predicted = predicted.reshape(truth.shape)
        score = np.square(predicted-goals[:, None]).mean(2)
        plans[name] = dict(predicted=predicted, action=score.argmin(1), scores=score,
                           routed=routed, router_scores=scores, correction=correction,
                           cells=[[c.identity,c.revision] for c in cells])
    preregister(dict(seed=seed, histories=x, goals=goals, plans=plans))
    return dict(trials=truth, results={name:dict(
        action_changes=int((p["action"]!=plans["live"]["action"]).sum()),
        goal_mse=mse(goals, truth[np.arange(len(states)), p["action"]]),
        effect_mse=mse(truth[:, 1:]-truth[:, :1], p["predicted"][:, 1:]-p["predicted"][:, :1]))
        for name,p in plans.items()})


def transplant(gpu_frames, cpu_frames, gate, device):
    """Cross the fitting origin, parameter origin and evaluation device."""
    from .decision import diff, frame_evaluation

    rows = []
    for cpu, gpu in zip(cpu_frames, gpu_frames, strict=True):
        equality = {key: float((value-gpu["weights"][key]).abs().max())
                    for key, value in cpu["weights"].items()}
        cases = {}
        for label, frame in (("cpu_proposal", cpu), ("cuda_proposal", gpu)):
            crossed = {}
            for origin, source in (("cpu_weights",cpu),("cuda_weights",gpu)):
                for target, location in (("cpu_eval","cpu"),("cuda_eval",device)):
                    data = frame | {"weights": source["weights"]}
                    crossed[origin+"/"+target], _ = frame_evaluation(location, data, gate)
            cases[label] = [dict(candidate=c.operation, anchor=c.anchor,
                weights_only=diff(crossed["cpu_weights/cpu_eval"][i],crossed["cuda_weights/cpu_eval"][i]),
                device_only=diff(crossed["cpu_weights/cpu_eval"][i],crossed["cpu_weights/cuda_eval"][i]),
                cuda_device_only=diff(crossed["cuda_weights/cpu_eval"][i],crossed["cuda_weights/cuda_eval"][i]))
                for i,c in enumerate(frame["candidates"])]
        rows.append(dict(cycle=cpu["cycle"], weight_delta=equality, **cases))
    return rows
