"""Simulator and evaluator boundary. The learner receives numeric episodes only."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from track_b_origin.environment import ACTIONS, OBS
from track_b_origin.exploration import Policy
from track_b_origin.representation import advance, initial
from track_b_v02.evidence import Evidence
from track_b_v03.worlds import world
from track_b_v04.sensor_env import SensorWorld


@dataclass(frozen=True)
class Episode:
    identity: str
    history: np.ndarray
    actions: np.ndarray
    outcomes: np.ndarray

    @property
    def ids(self):
        return tuple(f"{self.identity}/{i}" for i in range(len(self.actions)))

    def histories(self):
        rows = [self.history]
        for action, outcome in zip(self.actions[:-1], self.outcomes[:-1], strict=True):
            rows.append(advance(rows[-1], action, outcome))
        return np.stack(rows)


def evidence(episodes):
    result = Evidence()
    for ep in episodes:
        for x, a, y, identity in zip(ep.histories(), ep.actions, ep.outcomes, ep.ids, strict=True):
            result.add(x, a, y, identity)
    return result


class RelationWorld:
    """One controlled effect, interchangeable-looking actions and a null mode."""

    def __init__(self, seed, mode):
        self.rng = np.random.default_rng(seed)
        self.mode = mode

    def reset(self):
        self.obs = self.rng.uniform(-.8, .8, OBS).astype(np.float32)
        self.previous = -1
        return self.obs.copy()

    def step(self, action):
        x, y, z, u, v, w = self.obs
        offset = (.68, .58, -.68, -.48, .23)[action]
        gate = max(float(x), 0.)
        interaction = (self.previous == 0 and action == 2) * gate * self.mode
        self.obs = np.array([
            x, .35*y+offset+.20*np.sin(7*x),
            .16*z+(.10 if action == 2 else -.25)+1.70*interaction,
            .32*u+.22*np.sin(7*x+action), .22*v+offset*x, .38*w+.24*np.cos(6*x-action),
        ], dtype=np.float32)
        self.previous = action
        return self.obs.copy()


def simulator(kind, seed):
    if kind in ("E5", "E5-Null", "E5-Shift", "E5-Changed"):
        return RelationWorld(seed, {"E5": 1., "E5-Null": 0., "E5-Shift": .55, "E5-Changed": -1.}[kind])
    if kind in ("E4", "E4-Negative"):
        return SensorWorld(seed, kind == "E4-Negative")
    return world(kind, seed)


def collect(kind, seed, prefix, count, model=None):
    """A model-driven progress policy is used for fitting when a predictor is supplied."""
    env = simulator(kind, seed)
    rng = np.random.default_rng(seed+11)
    policy = Policy("progress", seed+19)
    for index in range(count):
        start = history = initial(env.reset())
        actions, outcomes = [], []
        for _ in range(12):
            if model is None:
                action = int(rng.integers(ACTIONS))
            else:
                means = model.predict(np.repeat(history[None], ACTIONS, axis=0), np.arange(ACTIONS))[0]
                action = policy.select(history, means)[0]
            result = env.step(action)
            if model is not None:
                policy.observe(history, action, float(np.square(means[action]-result).mean()))
            actions.append(action)
            outcomes.append(result)
            history = advance(history, action, result)
        yield Episode(f"{prefix}/{index}", start, np.array(actions), np.stack(outcomes))


def execute(env, state, actions):
    """Reset to the same evaluator checkpoint and preserve the noise stream."""
    from copy import deepcopy

    branch = deepcopy(env)
    history = state.copy()
    outcomes = []
    for action in actions:
        obs = branch.step(action)
        history = advance(history, action, obs)
        outcomes.append(obs)
    return np.stack(outcomes)


def scenarios(kind, seed, count, horizon):
    """Goals are predeclared numeric targets. Reachability is independently measured."""
    env = simulator(kind, seed)
    candidates = list(product(range(ACTIONS), repeat=horizon))
    for i in range(count):
        start = initial(env.reset())
        target = (.65 if i % 2 == 0 else -.25) if kind.startswith("E5") else (1.25 if i % 2 == 0 else -.18)
        axis = 2
        tolerance = .24 if kind.startswith("E5") else .14
        one_step = [execute(env, start, (a,))[-1] for a in range(ACTIONS)]
        oracle = np.array([execute(env, start, sequence)[-1, axis] for sequence in candidates])
        yield env, start, candidates, axis, target, tolerance, one_step, oracle
