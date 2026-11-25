"""Nonlinguistic transition induction with explicit learned directed supports."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from wdg01a.common import check, digest


ARMS = ("graph", "dense", "rff_transition", "raw_rff", "blocked", "swapped", "sham", "restored")
ADAPT = ARMS[:4]
ORDERS = ((0, 1), (1, 0))
SUBSETS = tuple(c for i in range(5) for c in combinations(range(4), i))


def fit(x, y, reg):
    mat = np.column_stack((np.ones(len(x)), x))
    penalty = np.eye(mat.shape[1])*reg
    penalty[0, 0] = 0
    return np.linalg.solve(mat.T @ mat + penalty, mat.T @ y)


def predict(x, w):
    return np.column_stack((np.ones(len(x)), x)) @ w


def local(x, cols):
    z = x[:, list(cols)]
    return np.column_stack((z, np.tanh(1.5*z)))


def code(paths):
    x = np.zeros((len(paths), 6))
    for i, path in enumerate(paths):
        for t, action in enumerate(path):
            x[i, t*3+action] = 1
    return x


class Agent:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.source = []
        self.calibration = []
        self.graphs = []
        self.dense = []
        self.rff = []
        self.raw = []
        self.revision = 0
        self.pairs = {}
        self.orders = [list(s) for s in SUBSETS]
        self.freq = {k: self.rng.normal(0, .95, (dim, n)).tolist()
                     for k, dim, n in (("step", 4, 48), ("raw", 10, 64))}
        self.phase = {k: self.rng.uniform(0, 2*np.pi, len(v[0])).tolist() for k, v in self.freq.items()}

    def state(self):
        return {k: v for k, v in vars(self).items() if k != "rng"} | {"rng": self.rng.bit_generator.state}

    @classmethod
    def restore(cls, stamp):
        state = json.loads(Path("/state/input.json").read_bytes())
        check(digest(state) == stamp, "checkpoint hash mismatch")
        obj = cls(0)
        obj.rng.bit_generator.state = state.pop("rng")
        for k, v in state.items():
            setattr(obj, k, v)
        return obj

    def features(self, x, variant):
        z = np.cos(x @ np.asarray(self.freq[variant]) + self.phase[variant])
        return np.column_stack((x, z*np.sqrt(2/z.shape[1])))

    def learn(self, rows):
        check(len(rows) == 72 and all(len(r["path"]) == 1 for r in rows), "single actions only")
        check(self.revision == 0, "source already learned")
        self.source = rows
        for a in range(3):
            sub = [r for r in rows if r["path"] == [a]]
            check(len(sub) == 24, "action budget")
            x = np.array([r["start"] for r in sub])
            y = np.array([r["end"] for r in sub])
            nodes = []
            for j in range(4):
                scores = []
                for cols in self.orders:
                    z = local(x, cols)
                    w = fit(z[:16], y[:16, j], .12)
                    scores.append(float(np.mean((predict(z[16:], w)-y[16:, j])**2) + .012*len(cols)))
                pos = min(range(len(scores)), key=scores.__getitem__)
                cols = self.orders[pos]
                nodes.append({"parents": cols, "beta": fit(local(x, cols), y[:, j], .12).tolist(),
                              "score": scores, "chosen": pos})
            self.graphs.append({"action":a, "nodes": nodes, "source_sha256":digest(sub)})
            self.dense.append(fit(local(x, range(4)), y, .12).tolist())
            self.rff.append(fit(self.features(x, "step"), y, .12).tolist())
        xx = np.array([r["start"] for r in rows])
        self.raw = fit(self.features(np.column_stack((xx, code([r["path"] for r in rows]))), "raw"),
                       np.array([r["end"] for r in rows]), .12).tolist()
        self.revision = 1
        return digest(self.state())

    def step(self, x, action, arm):
        if arm == "dense":
            return predict(local(x, range(4)), self.dense[action])
        if arm == "rff_transition":
            return predict(self.features(x, "step"), self.rff[action])
        source = (1-action if action < 2 else action) if arm == "swapped" else action
        if arm == "sham" and action == 2:
            source = 0
        nodes = self.graphs[source]["nodes"]
        if arm == "blocked":
            return np.broadcast_to([n["beta"][0] for n in nodes], x.shape)
        return np.column_stack([predict(local(x, n["parents"]), n["beta"]) for n in nodes])

    def rollout(self, x, path, arm):
        if arm == "raw_rff":
            return predict(self.features(np.column_stack((x, code([path]*len(x)))), "raw"), self.raw)
        for action in path:
            x = self.step(x, action, arm)
        return x

    def forecast(self, starts, goals, adapted):
        x, target = np.array(starts), np.array(goals)
        preds = {}
        for arm in ADAPT if adapted else ARMS:
            records = []
            for i, path in enumerate(ORDERS):
                y = self.rollout(x, path, arm)
                if adapted:
                    y = y + self.pairs[arm][i]
                records.append(y)
            both = np.stack(records, axis=1)
            costs = np.mean((both-target[:, None, :])**2, axis=2)
            preds[arm] = {"terminal": both.tolist(), "decision": costs.argmin(axis=1).tolist()}
        return preds

    def update(self, rows):
        check(self.revision == 1 and len(rows) == 8, "pair calibration budget")
        self.calibration = rows
        self.pairs = {}
        for arm in ADAPT:
            offsets = []
            for order in ORDERS:
                sub = [r for r in rows if tuple(r["path"]) == order]
                check(len(sub) == 4, "pair order budget")
                perm = self.rng.permutation(4)
                x = np.array([sub[i]["start"] for i in perm])
                y = np.array([sub[i]["end"] for i in perm])
                offsets.append((.8 * (y-self.rollout(x, order, arm)).mean(axis=0)).tolist())
            self.pairs[arm] = offsets
        self.revision = 2
        return digest(self.state())
