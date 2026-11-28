"""DEV sensory environments and evaluator-only same-state interventions."""
import hashlib

import numpy as np
import torch

DELAY = "SFK_delay_dev"
INTEGRATOR = "SFK_integrator_dev"
MIXED = "SFK_mixed_dev"
NULL = "SFK_strict_null_dev"
READ = (30, 38, 46)
STEPS = 48


def seed(*pieces):
    return int.from_bytes(hashlib.sha256("|".join(map(str, pieces)).encode()).digest()[:4], "little")


def transition_signal(family, state, action, domain):
    x, y = state.T
    a, b, _ = action.T
    if domain == "unrelated":
        return np.stack((0.75 * np.sin(2 * a), 0.62 * b**2, -0.32 * a * b, 0.36 * np.cos(2 * b)), axis=-1)
    if domain == "source":
        return np.stack((0.85 * x * (0.65 + a), 0.80 * y * (0.65 - b), 0.40 * x - 0.32 * y, 0.36 * y * a), axis=-1)
    if family == INTEGRATOR:
        signal = (0.84 * x * np.cos(y + a), 0.76 * y * np.sin(x - b),
                  0.60 * (x * y + 0.4 * a), -0.42 * (x + y) * b)
    else:
        signal = (0.90 * (x + 0.55 * y) * a, 0.75 * (y - 0.30 * x) * (0.65 - b),
                  0.58 * x * y + 0.15 * a, 0.52 * np.tanh(x + y) * a * b)
    output = np.stack(signal, axis=-1)
    if domain == "changed":
        output[:, 0] = np.where(a > 0.0, -output[:, 0], output[:, 0])
    return output


def batch(family, root, stream, index, episodes, domain="target", *, intervention=None):
    env = np.random.default_rng(seed("physical", family, root, stream, index))
    actor = np.random.default_rng(seed("action", family, root, stream, index))
    geometry = np.random.default_rng(seed("world", family, root))
    action = actor.uniform(-0.70, 0.70, (episodes, STEPS, 3))
    action[:, READ, 2] = actor.uniform(0.86, 1.25, (episodes, len(READ)))
    if intervention is not None:
        action[:, READ[0], 0] = float(intervention)
    if family == NULL:
        return torch.from_numpy(env.normal(0.0, 0.42, (episodes, STEPS + 1, 4)).astype("float32")), torch.from_numpy(action.astype("float32"))

    noise = env.normal(0.0, 0.036, (episodes, STEPS + 1, 4))
    state = env.normal(0, 0.86, (episodes, 2)).clip(-1.7, 1.7)
    if family != INTEGRATOR:
        state = np.sign(state) * (0.65 + 0.26 * np.abs(state))
    obs = noise.copy()
    obs[:, :4, :2] += state[:, None, :] * np.array([1.05, 0.80, 1.00, 0.58])[None, :, None]
    obs[:, :4, 3] += 0.30
    driver = geometry.uniform(-0.7, 0.7, (3, 2))
    mixing = np.eye(4) + geometry.normal(0.0, 0.08, (4, 4))
    for t in range(4, STEPS):
        a = action[:, t]
        obs[:, t + 1, :3] += 0.08 * np.sin(a)
        if t in READ:
            y = transition_signal(family, state, a, domain)
            obs[:, t + 1] += y @ mixing
            if family == MIXED:
                obs[:, t + 1, 3] += env.normal(0, 0.55, episodes)
        pulse = np.tanh(a @ driver)
        if family == INTEGRATOR:
            state = 0.986 * state + 0.27 * pulse + 0.07 * np.sin(2 * state)
            state = state.clip(-1.5, 1.5)
        elif 7 <= t <= 18:
            state = state + 0.11 * pulse
    return torch.from_numpy(obs.astype("float32")), torch.from_numpy(action.astype("float32"))


def paired_intervention(family, root, episodes=48):
    first = batch(family, root, 701, 0, episodes, intervention=-0.58)
    second = batch(family, root, 701, 0, episodes, intervention=0.58)
    t = READ[0]
    if not torch.equal(first[0][:, :t + 1], second[0][:, :t + 1]):
        raise RuntimeError("Matched intervention history diverged")
    actual = second[0][:, t + 1] - first[0][:, t + 1]
    return first, second, actual


def alias_fixture():
    # Two early observation corrections equalize both exponential traces at t=30.
    t = READ[0]
    x = np.zeros((2, STEPS + 1, 4), dtype=np.float64)
    x[:, 0, 0] = [1.0, -1.0]
    indices = (5, 11)
    beta = np.array([0.5, 0.85])
    matrix = np.stack([(1 - beta) * beta ** (t - p) for p in indices], axis=1)
    for episode in range(2):
        x[episode, list(indices), 0] = np.linalg.solve(matrix, -(beta**t) * x[episode, 0, 0])
    action = np.zeros((2, STEPS, 3), dtype=np.float64)
    action[:, t] = [0.7, -0.4, 1.05]
    states = np.stack((x[:, 0, 0], np.full(2, 0.65)), axis=1)
    x[:, t + 1] = transition_signal(DELAY, states, action[:, t], "target")
    return torch.from_numpy(x), torch.from_numpy(action)
