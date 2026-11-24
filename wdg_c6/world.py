
"""Evaluator-only generation of independent cue/response laws and holdouts."""
import numpy as np


class World:
    def __init__(self, root, condition, family):
        self.condition = condition
        self.family = family
        draw = np.random.default_rng(root)
        self.orientation = draw.choice((-1, 1))
        self.coef = draw.uniform(.28, .53, (2, 4))
        self.cue_orientation = draw.choice((-1, 1))
        self.rows = {}
        for scope, n in (("training", 72), ("holdout", 40), ("changed_sensor", 40)):
            items = []
            for t in range(n):
                c = int(t >= 24) if scope == "training" and t < 48 else t % 2
                u, v = draw.uniform(-.95, .95, 2)
                separation = {"overlap": .32, "alias": 0.}.get(condition, .85)
                sd = .40 if condition == "overlap" else .08
                z = self.cue_orientation * (2*c-1)*separation+draw.normal(0., sd)
                if scope == "changed_sensor":
                    z = -z
                items.append({"observation": [u, v, z], "regime": c,
                              "noise": draw.normal(0., .40 if condition == "null" else .04, 2).tolist()})
            self.rows[scope] = items

    def expected(self, r):
        if self.condition == "null":
            return [0., 0.]
        u, v, _ = r["observation"]
        c = 0 if self.condition == "same" else r["regime"]
        k = self.coef[c]
        varying = k[0]*u + k[1]*v
        if self.family == "interaction":
            varying += k[2]*u*v + k[3]*v*v
        sign = self.orientation * (1-2*c)
        return [float(sign*(.68+.30*varying)), float(-sign*(.68-.30*varying))]

    def release(self, r, action):
        return float(self.expected(r)[action]+r["noise"][action])
