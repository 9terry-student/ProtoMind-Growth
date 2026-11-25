"""Evaluator-only two-object dynamics, permanent and episodic interactions."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from wdg01a.common import digest

FAMILIES = ("stable", "local_contact", "primitive_change", "hidden_contact")
PATHS = ((0, 1), (1, 0), (0, 2), (1, 2), (2, 0))
ROOTS = tuple(int.from_bytes(sha256(f"wdg-development-01c15-selective-v1:{i}".encode()).digest()[:6], "big")
              for i in range(32))


@dataclass(frozen=True)
class Design:
    index: int
    root: int
    family: str


def design(i):
    return Design(i, ROOTS[i], FAMILIES[i//8])


class World:
    def __init__(self, d):
        self.d = d
        rng = np.random.default_rng([d.root, 6793])
        self.weights = [np.diag(rng.uniform(.33, .65, 4)) + rng.uniform(-.24, .24, (4, 4)) for _ in range(3)]
        self.bias = rng.uniform(-.16, .16, (3, 4))
        self.path = PATHS[d.index % 4]
        self.action = d.index % 2
        self.channel = int(rng.integers(4))
        pair = int(rng.integers(2))
        self.axis = 2*pair + int(rng.integers(2))
        self.other = (self.axis+2) % 4
        self.sign = rng.choice((-1., 1.))
        self.threshold = rng.uniform(-.20, .28)
        self.mix = rng.uniform(.55, .95) if d.index % 2 else 0.
        self.strength = rng.choice((-1., 1.))*rng.uniform(1.05, 1.55)
        self.steps = 0

    def starts(self, key, n):
        return np.random.default_rng([self.d.root, key]).uniform(-1.25, 1.25, (n, 4)).tolist()

    def targets(self, n):
        return np.random.default_rng([self.d.root, 34]).uniform(-.85, .85, (n, 4)).tolist()

    def signatures(self, start, path):
        family = self.d.family
        inside = self.sign*(start[self.axis]+self.mix*start[self.other]) > self.threshold
        return {"affected": bool(family == "primitive_change" and self.action in path
                                  or family == "local_contact" and path == self.path and inside
                                  or family == "hidden_contact" and path == self.path),
                "contact_path": path == self.path, "inside": bool(inside)}

    def run(self, start, path, after, eta):
        trace = [start]
        a = np.array(start)
        sig = self.signatures(start, path)
        for i, t in enumerate(path):
            x = a
            a = self.weights[t] @ x + self.bias[t]
            if after and self.d.family == "primitive_change" and t == self.action:
                a[self.channel] += self.strength*(.7 + .3*x[self.other])
            if after and i == 1:
                if self.d.family == "local_contact" and sig["affected"]:
                    a[self.channel] += self.strength*(.85+.14*np.cos(x[self.other]))
                if self.d.family == "hidden_contact" and sig["affected"]:
                    a[self.channel] += eta * self.strength
            if after and self.d.family == "stable":
                a = a + eta*.10*np.array([1., -.5, -.7, .4])
            trace.append(a.tolist())
            self.steps += 1
        return trace


def lineage(d):
    return digest(["wdg-development-01c15-selective-v1", d.root, d.family])
