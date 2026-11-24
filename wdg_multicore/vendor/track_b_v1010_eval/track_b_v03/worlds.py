"""Simulators and numeric observation collection. Hidden state stays in this module."""
from itertools import product

import numpy as np

from track_b_origin.environment import ACTIONS, EPISODE, World
from track_b_origin.exploration import Policy
from track_b_origin.representation import advance, initial
from track_b_v02.evidence import Evidence, validation_action


class RelationalWorld(World):
    def __init__(self, kind, seed, variant):
        self.kind, self.seed, self.variant = kind, seed, variant
        self.rng = np.random.default_rng(seed)
        self.reset()

    def _observe(self, noise_gain):
        x, y, z, u, v = self.state
        if self.kind == "E2":
            return np.array([x, y, z, u, v, y*v], dtype=np.float32)
        return np.array([.65*x+.55*y, .75*y-.45*z, np.tanh(z+x*y), u, .4*y*u, .5*z*x],
                        dtype=np.float32)

    def step(self, action):
        if not 0 <= action < ACTIONS:
            raise ValueError(action)
        x, y, z, u, v = self.state
        polarity = 1 if self.variant == 0 else -1
        if self.kind == "E2":
            dx = (polarity*.46, polarity*-.42, .19*v*y, -.16*z, .10*y)[action]
            dy = (.15*z, -.28*u, .32*x, -.40, .15*v)[action]
            dz = .24 + .98*(u > .60) if action == 2 else -.17 if action == 3 else 0.
            self.state = np.clip([.8*x+dx, .58*y+dy, .20*z+dz, .87 if action == 0 else .24*u,
                                  .65*v+.29*x*y-.12*(action == 2)], -1.3, 1.3)
        else:
            du = polarity*.16 if action == 4 else (-.32 if action == 1 else .19*np.sin(v+x))
            self.state = np.tanh([.51*x+.43*y*u+(.25 if action == 1 else -.15),
                                  .65*y+.33*v+(.42*z if action == 2 else .04),
                                  .69*z+.38*np.sin(u*y)+.31*(action == 3),
                                  1.07*u+.17*z*y+du, .65*v+.36*x*z-.23*(action == 4)])
        self.tick += 1
        return self._observe(0)


def world(kind, seed, variant=0):
    if kind in ("E2", "E3"):
        return RelationalWorld(kind, seed, variant)
    return World(kind, seed, variant)


def collect(kind, variant, seed, prefix, episodes, policy="random", model=None, bank=None,
            candidate=None, start=0):
    """Collect independent whole episodes. Policy choice sees observations and predictions."""
    simulator = world(kind, seed, variant)
    rng = np.random.default_rng(seed+29)
    chooser = Policy("progress", seed+31)
    data = Evidence()
    counts = [0]*ACTIONS
    for episode in range(episodes):
        history = initial(simulator.reset())
        for step in range(EPISODE):
            if policy == "random":
                action = int(rng.integers(ACTIONS))
            else:
                x = np.repeat(history[None], ACTIONS, axis=0)
                actions = np.arange(ACTIONS)
                base = model.predict(x, actions)[0]
                means = bank.route(x, actions, base)[0]
                if policy == "active" and candidate is not None:
                    action = validation_action(history, means, base, bank, candidate, counts, rng)[0]
                else:
                    action = chooser.select(history, means)[0]
            counts[action] += 1
            observed = simulator.step(action)
            if policy == "self":
                chooser.observe(history, action, float(((means[action]-observed)**2).mean()))
            data.add(history, action, observed, f"{prefix}/{start+episode*EPISODE+step}")
            history = advance(history, action, observed)
    return data


def subset(data, rows):
    result = Evidence()
    for i in rows:
        result.add(data.x[i], data.a[i], data.y[i], data.ids[i])
    return result


def extend(to, data):
    for x, a, y, identity in zip(data.x, data.a, data.y, data.ids, strict=True):
        to.add(x, a, y, identity)


def oracle_branches(simulator, horizon, goal, threshold):
    """Evaluator-only exhaustive reachability under a frozen simulator and noise stream."""
    outcomes = []
    for actions in product(range(ACTIONS), repeat=horizon):
        branch = simulator.clone()
        for action in actions:
            obs = branch.step(action)
        outcomes.append((actions, bool(abs(float(obs[2])-goal) <= threshold)))
    return outcomes


def shared_probe(seed):
    """Evaluator checks the predeclared component against randomized hidden initial states."""
    result = {}
    rng = np.random.default_rng(seed)
    for source, target, action, axis in (("E0", "E2", 0, 0), ("E0", "E2", 1, 0), ("E1", "E3", 4, 3)):
        for variant in (0, 1):
            errors = []
            for _ in range(64):
                state = rng.uniform(-1, 1, 5)
                a, b = world(source, seed), world(target, seed, variant)
                a.state, b.state = state.copy(), state.copy()
                a.step(action)
                b.step(action)
                # Source E1 observation is noisy, so compare the hidden update.
                errors.append(float(abs(a.state[axis]-b.state[axis])))
            result[f"{source}/{target}/{action}/{variant}"] = dict(rows=len(errors), max_abs=max(errors),
                                                                     mean_abs=float(np.mean(errors)))
    return result
