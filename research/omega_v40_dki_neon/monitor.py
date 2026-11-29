"""Prequential monitoring in an independent nonlinear lifetime."""
from time import process_time_ns

import numpy as np

from core import Learner
from dynamic import ACTIONS, PAIRS, DynamicWorld, ancestors, interface, representation

REGIMES = ("stable", "demand", "noise", "law", "misspecified", "recurrence")


def run(root, regime, normalized):
    rng = np.random.default_rng(np.random.SeedSequence([root, REGIMES.index(regime), 405]))
    world = DynamicWorld.make(root, "delayed")
    start = process_time_ns()
    phi = representation(world, "learned")
    ip = interface(world, phi)
    parents = ancestors(world, phi)
    model = Learner(ip, parents, horizon=0)
    source_cpu = process_time_ns() - start
    recent, alarms, boundaries, rows, memory = [], [], [], [], []
    cpu, env_cpu, eval_cpu = 0, 0, 0
    alt = .60 * np.sin(np.arange(PAIRS)) if regime == "misspecified" else .85 * world.signal[ACTIONS:]
    last = 0
    for t in range(64):
        s = int(t >= 24) if regime in ("law", "misspecified") else int(24 <= t < 46 and regime == "recurrence")
        demand = np.roll(world.demand, 5) if regime == "demand" and t >= 24 else world.demand
        start = process_time_ns()
        default = int(rng.choice(PAIRS, p=demand))
        noise = rng.normal(0, .34 if regime == "noise" and t >= 24 else .17)
        idx = default + ACTIONS
        y = float(world.base[idx] + s * alt[default] + noise)
        env_cpu += process_time_ns() - start
        start = process_time_ns()
        choice = model.pick("decision")
        mu, var, _ = model.predictive(idx)
        denominator = var[choice] if normalized else ip.noise[idx]
        recent.append((y - mu[choice]) ** 2 / denominator)
        if len(recent) >= 8 and np.mean(recent[-8:]) > 3.1 and t - last >= 12:
            alarms.append(t)
            memory.append(model.state())
            model = Learner(ip, parents, horizon=0)
            recent = []
            last = t
        model.observe(idx, y)
        cpu += process_time_ns() - start
        start = process_time_ns()
        if t and rows[-1]["regime"] != s:
            boundaries.append(t)
        loss = float(np.mean((phi[ACTIONS:] @ model.mean[model.pick("decision")] - world.base[ACTIONS:] - s * alt) ** 2))
        eval_cpu += process_time_ns() - start
        rows.append({"a": default, "y": y, "regime": int(s), "mse": loss})
    return {"alarms": alarms, "true_boundaries": boundaries, "rows": rows, "cpu": cpu,
            "env_cpu": env_cpu, "eval_cpu": eval_cpu, "source_cpu": source_cpu,
            "memory": memory, "final_state": model.state()}


def battery(root):
    return {regime: {name: run(root, regime, name == "normalized") for name in ("raw", "normalized")}
            for regime in REGIMES}
