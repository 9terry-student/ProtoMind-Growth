"""E4 sensors and independent transition audit. Core sees sampled vectors only."""
import numpy as np

from track_b_origin.environment import ACTIONS, EPISODE
from track_b_origin.representation import advance, initial
from track_b_v02.evidence import Evidence
from track_b_v03.worlds import RelationalWorld

_rng = np.random.default_rng(873421)
_permutation = np.eye(6)[[3, 5, 0, 4, 2, 1]]
_SENSOR = _permutation @ (np.eye(6)+_rng.normal(0., .23, (6, 6)))
_BIAS = np.array([.11, -.17, .03, .09, -.09, .04])


class SensorWorld(RelationalWorld):
    def __init__(self, seed, negative):
        self.negative = negative
        super().__init__("E2", seed, 0)

    def _observe(self, noise_gain):
        raw = super()._observe(noise_gain)
        transformed = raw@_SENSOR+_BIAS
        # A sensor-only nuisance with its own random draw. No influence on dynamics.
        transformed[-1] += .055*self.rng.normal()
        return transformed.astype(np.float32)

    def step(self, action):
        if self.negative:
            action = (action+(1 if self.state[1]>=0 else 3))%ACTIONS
        return super().step(action)


def simulator(kind, seed):
    return RelationalWorld("E2", seed, 0) if kind=="E2" else SensorWorld(seed, kind=="E4-Negative")


def collect_sensor(kind, seed, prefix, episodes):
    env = simulator(kind, seed)
    rng = np.random.default_rng(seed+19)
    data = Evidence()
    for i in range(episodes):
        history = initial(env.reset())
        for j in range(EPISODE):
            action = int(rng.integers(ACTIONS))
            observed = env.step(action)
            data.add(history, action, observed, f"{prefix}/{i}/{j}")
            history = advance(history, action, observed)
    return data


def oracle_coefficients():
    inverse = np.linalg.inv(_SENSOR)
    return inverse, -_BIAS@inverse


def branches(kind, seed, rows):
    """Create same-state interventions before any selected action is evaluated."""
    env = simulator(kind, seed)
    rng = np.random.default_rng(seed+21)
    history = initial(env.reset())
    for i in range(rows):
        outcomes = np.stack([env.clone().step(a) for a in range(ACTIONS)])
        goal_action = int(rng.integers(ACTIONS))
        yield history.copy(), outcomes, outcomes[goal_action].copy()
        action = int(rng.integers(ACTIONS))
        history = advance(history, action, env.step(action))
        if (i+1)%EPISODE==0:
            history = initial(env.reset())
