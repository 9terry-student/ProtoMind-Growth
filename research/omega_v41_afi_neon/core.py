"""Learned predictive coordinates, callable dynamics and matched direct estimators."""
from dataclasses import dataclass

import numpy as np

A = 4
LAG = 3
EYE = np.eye(A)


def windows(obs, width=LAG):
    return np.lib.stride_tricks.sliding_window_view(obs, width, axis=0).transpose(0, 2, 1)


def add_bias(x):
    return np.concatenate([x, np.ones((*x.shape[:-1], 1))], axis=-1)


def solve(x, y, penalty=.12, center=None):
    reg = np.eye(x.shape[-1]) * penalty if np.ndim(penalty) == 0 else penalty
    rhs = x.T @ y
    if center is not None:
        rhs += reg @ center
    return np.linalg.solve(x.T @ x + reg, rhs)


@dataclass
class Encoder:
    mean: np.ndarray
    scale: np.ndarray
    projection: np.ndarray
    decode: np.ndarray
    mode: str

    def encode(self, history):
        h = (history - self.mean) / self.scale
        return h.reshape(*h.shape[:-2], -1) @ self.projection

    def read(self, z):
        return add_bias(z) @ self.decode * self.scale + self.mean

    def state(self):
        return {k: getattr(self, k).tolist() for k in ("mean", "scale", "projection", "decode")} | {"mode": self.mode}

    @classmethod
    def restore(cls, state):
        return cls(*(np.array(state[k]) for k in ("mean", "scale", "projection", "decode")), state["mode"])


def learn_encoder(obs, actions, mode):
    mean = obs.mean(axis=0)
    scale = obs.std(axis=0).clip(.045, None)
    normalized = (obs - mean) / scale
    x = windows(normalized).reshape(len(obs) - LAG + 1, -1)
    if mode == "raw":
        proj = np.eye(x.shape[1])
    elif mode == "cov":
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        proj = vt[:5].T
    else:
        # Learn a supervised predictive subspace from source tuples, using actions
        # only as conditioning variables. No environment state is available.
        n = len(x) - 4
        t = np.arange(n) + LAG - 1
        future = np.concatenate([normalized[t+h] for h in range(1, 5)], axis=-1)
        by_action = EYE[actions[t]]
        features = np.concatenate([x[:n], by_action], axis=-1)
        weight = solve(features, future, .22)[:x.shape[1]]
        u, _, _ = np.linalg.svd(weight, full_matrices=False)
        proj = u[:, :5]
    dec = solve(add_bias(x @ proj), normalized[LAG - 1:], .09)
    return Encoder(mean, scale, proj, dec, mode)


@dataclass
class Operator:
    matrix: np.ndarray
    calls: int = 0

    def call(self, row):
        self.calls += int(np.prod(row.shape[:-1]))
        return row @ self.matrix


class Rollout:
    def __init__(self, enc, center, penalties, flat=False):
        self.enc = enc
        self.ops = [Operator(m.copy()) for m in center]
        self.delta = np.zeros_like(center)
        self.g = penalties.copy()
        self.b = np.zeros_like(center)
        self.rows = 0
        self.flat = flat

    def feed(self, history, action, next_history):
        x = add_bias(self.enc.encode(history))
        y = self.enc.encode(next_history)
        baseline = self.ops[action].call(x) if not self.flat else x @ self.ops[action].matrix
        self.g[action] += np.outer(x, x)
        self.b[action] += np.outer(x, y - baseline)
        self.rows += 1

    def adapt(self):
        self.delta = np.linalg.solve(self.g, self.b)

    def forecast(self, history, actions):
        z = self.enc.encode(history)
        output = []
        for a in actions.T:
            x = add_bias(z)
            z = np.empty_like(z)
            for i in range(A):
                ix = a == i
                if not np.any(ix):
                    continue
                if self.flat:
                    z[ix] = x[ix] @ (self.ops[i].matrix + self.delta[i])
                else:
                    z[ix] = self.ops[i].call(x[ix]) + x[ix] @ self.delta[i]
            output.append(self.enc.read(z))
        return np.stack(output, axis=1)

    def state(self):
        return {"encoder": self.enc.state(), "center": [op.matrix.tolist() for op in self.ops],
                "calls": [op.calls for op in self.ops], "delta": self.delta.tolist(), "g": self.g.tolist(),
                "b": self.b.tolist(), "rows": self.rows, "flat": self.flat}

    @classmethod
    def restore(cls, state):
        obj = cls(Encoder.restore(state["encoder"]), np.array(state["center"]), np.array(state["g"]), state["flat"])
        for fun, calls in zip(obj.ops, state["calls"]):
            fun.calls = calls
        obj.delta = np.array(state["delta"])
        obj.b = np.array(state["b"])
        obj.rows = state["rows"]
        return obj

    def active_bytes(self):
        return sum(a.nbytes for a in (self.delta, self.g, self.b, self.enc.projection, self.enc.decode,
                                      self.enc.mean, self.enc.scale)) + sum(op.matrix.nbytes for op in self.ops)


def source_operators(enc, obs, actions):
    latent = enc.encode(windows(obs))
    x = add_bias(latent[:-1])
    y = latent[1:]
    a = actions[LAG - 1:]
    pooled = solve(x, y, .6)
    op = np.array([solve(x[a == i], y[a == i], .45, pooled) for i in range(A)])
    per = []
    span = np.arange(len(x)) // 120
    for k in range(4):
        per.append(np.array([solve(x[(a == i) & (span == k)], y[(a == i) & (span == k)], 1.0, op[i])
                             for i in range(A)]))
    return op, np.array(per)


def rollout_prior(obs, actions, mode):
    enc = learn_encoder(obs, actions, mode)
    centers, source_partition = source_operators(enc, obs, actions)
    dim = centers.shape[1]
    if mode == "cov":
        variability = np.mean(np.var(source_partition, axis=0), axis=-1)
        normalization = np.mean(variability, axis=-1, keepdims=True) + .015
        penalty = 3.2 * (1 + variability / normalization) ** -1
        gram = np.array([np.diag(row) for row in penalty])
    else:
        gram = np.tile(3.2 * np.eye(dim), (A, 1, 1))
    return enc, centers, gram


def direct_features(hist, seq, mean, std):
    x = ((hist - mean) / std).reshape(len(hist), -1)
    oh = EYE[seq]
    valid_horizon = seq.shape[1]
    weight = .64 ** np.arange(valid_horizon - 1, -1, -1)
    recent = oh[:, -1, :]
    decay = np.einsum("nha,h->na", oh, weight)
    first = oh[:, 0, :]
    transitions = np.einsum("nha,nhb,h->nab", oh[:, :-1], oh[:, 1:], weight[1:]).reshape(len(x), -1)
    nonlinear = (x[:, :, None] * x[:, None, :])[:, np.triu_indices(x.shape[1])[0], np.triu_indices(x.shape[1])[1]]
    return np.c_[np.ones(len(x)), x, .3 * nonlinear, recent, decay, first, transitions,
                 np.einsum("ni,nj->nij", x, recent).reshape(len(x), -1),
                 np.einsum("ni,nj->nij", x, decay).reshape(len(x), -1),
                 np.full(len(x), 1 - .64 ** valid_horizon)]


def direct_samples(obs, actions, horizon=8, stride=2):
    history = windows(obs)
    for h in range(1, horizon + 1):
        ix = np.arange(0, len(history) - h, stride)
        y = obs[ix + LAG - 1 + h]
        act_window = np.lib.stride_tricks.sliding_window_view(actions, h)
        yield history[ix], act_window[ix + LAG - 1], y, (ix + LAG - 1) // 120


def radial(x, z):
    x2 = (x * x).sum(axis=1)
    z2 = (z * z).sum(axis=1)
    dist = (x2[:, None] + z2 - 2 * x @ z.T).clip(0, None)
    return np.exp(-dist / 15.)


class Direct:
    def __init__(self, obs, actions, mode):
        self.mode = mode
        self.mean = obs.mean(axis=0)
        self.scale = obs.std(axis=0).clip(.045, None)
        self.centres = None
        samples = list(direct_samples(obs, actions))
        raw = np.r_[tuple(self.features(x, a) for x, a, _, _ in samples)]
        y = (np.r_[tuple(y for _, _, y, _ in samples)] - self.mean) / self.scale
        tasks = np.r_[tuple(k for _, _, _, k in samples)]
        if mode == "kernel_direct":
            indices = np.linspace(0, len(raw) - 1, 80, dtype=int)
            self.centres = raw[indices]
            eig, vec = np.linalg.eigh(radial(self.centres, self.centres))
            self.white = vec / np.sqrt(eig.clip(.003, None))
            x = self.join(raw)
        else:
            x = raw
        self.base = solve(x, y, 1.8)
        self.precision = np.eye(x.shape[1]) * 5
        if mode == "multitask":
            individuals = np.array([solve(x[tasks == k], y[tasks == k], 4., self.base) for k in range(4)])
            # Low-rank regularization of coefficient adaptation, estimated from
            # the exact same source trajectories.
            u, s, _ = np.linalg.svd((individuals - self.base).transpose(1, 0, 2).reshape(x.shape[1], -1),
                                    full_matrices=False)
            self.precision -= (u[:, :6] * (4 * s[:6] / (s[:6] + .2))) @ u[:, :6].T
        if mode == "flat_replay":
            self.precision += .065 * x.T @ x
        self.current = self.base.copy()

    def join(self, x):
        if self.centres is None:
            return x
        return np.c_[x, radial(x, self.centres) @ self.white]

    def features(self, x, a):
        return direct_features(x, a, self.mean, self.scale)

    def adapt(self, obs, actions):
        if len(obs) <= LAG + 1:
            return
        samples = list(direct_samples(obs, actions, horizon=min(8, len(obs) - LAG), stride=1))
        x = self.join(np.r_[tuple(self.features(h, a) for h, a, _, _ in samples)])
        y = (np.r_[tuple(y for _, _, y, _ in samples)] - self.mean) / self.scale
        self.current = solve(x, y, self.precision, self.base)

    def forecast(self, hist, actions):
        return np.stack([self.join(self.features(hist, actions[:, :step])) @ self.current * self.scale + self.mean
                         for step in range(1, actions.shape[1] + 1)], axis=1)

    def active_bytes(self):
        names = ["base", "current", "precision", "mean", "scale"]
        if self.centres is not None:
            names += ["centres", "white"]
        return sum(getattr(self, k).nbytes for k in names)
