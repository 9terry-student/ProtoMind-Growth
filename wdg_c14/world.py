"""Evaluator-only worlds with reset single interventions and withheld action orders."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from wdg01a.common import digest


FAMILIES = ("affine", "saturation", "interaction_null")
ROOTS = tuple(int.from_bytes(sha256(f"wdg-development-01c14-relations-v1:{i}".encode()).digest()[:6], "big")
              for i in range(32))
ORDERS = ((0, 1), (1, 0))
DIM = 4


@dataclass(frozen=True)
class Design:
    root: int
    family: str


def design(i):
    return Design(ROOTS[i], FAMILIES[0 if i < 12 else 1 if i < 24 else 2])


class World:
    def __init__(self, spec):
        self.spec = spec
        rng = np.random.default_rng([spec.root, 17977])
        self.weights = []
        self.offsets = []
        for action in range(3):
            w = np.diag(rng.uniform(.25, .62, DIM))
            parents = rng.permutation(DIM)
            for j in range(DIM):
                other = (j+1) % DIM if parents[j] == j else parents[j]
                w[j, other] = rng.choice([-1, 1])*rng.uniform(.55, 1.1)
            self.weights.append(w)
            self.offsets.append(rng.uniform(-.28, .28, DIM))
        self.interaction = rng.choice([-1, 1], DIM)*rng.uniform(.38, .72, DIM)
        self.steps = 0

    def starts(self, stream, count):
        rng = np.random.default_rng([self.spec.root, stream])
        return rng.uniform(-1.3, 1.3, (count, DIM)).tolist()

    def goals(self, count):
        rng = np.random.default_rng([self.spec.root, 36900])
        return rng.uniform(-.75, .75, (count, DIM)).tolist()

    def transition(self, start, action):
        x = np.asarray(start)
        p = self.weights[action] @ x + self.offsets[action]
        if self.spec.family == "saturation":
            return np.tanh(1.7*p) + .17*np.sin(2.1*x)*np.roll(x, 1)
        return p

    def run(self, start, path, twin=0):
        trace = [start]
        for i, action in enumerate(path):
            y = self.transition(trace[-1], action)
            if i == 1 and self.spec.family == "interaction_null":
                y += twin * (1 if path == ORDERS[0] else -1) * self.interaction * (1 + .2*np.tanh(start[0]))
            trace.append(y.tolist())
            self.steps += 1
        return trace


def certificate(w, start):
    """Exact source equivalence is structural: the interaction executes only at index one."""
    if w.spec.family == "interaction_null":
        for action in range(3):
            assert w.run(start, (action,), -1) == w.run(start, (action,), 1)
        separation = [np.mean((np.array(w.run(start, p, -1)[-1])-w.run(start, p, 1)[-1])**2)
                      for p in ORDERS]
        return {"source_equivalence": True, "twin_forecast_mse_floor": float(np.mean(separation)/4)}
    forward, reverse = (np.array(w.run(start, p)[-1]) for p in ORDERS)
    return {"different_orders": bool(np.max(np.abs(forward-reverse)) > 1e-8),
            "order_difference_mse": float(np.mean((forward-reverse)**2))}


def lineage(spec):
    return digest(["wdg-development-01c14-relations-v1", spec.root, spec.family])
