"""Evaluator-only controlled sensorimotor worlds and exact finite-history aliases."""
from dataclasses import dataclass
from time import process_time_ns

import numpy as np

A = 4
S = 3
T = 80
FAMILIES = ("markov", "short", "delay", "integrator", "variable", "impossible")
LONG = ("delay", "integrator", "variable")


@dataclass
class PacketWorld:
    family: str
    hidden: float
    impulse: np.ndarray
    actions: np.ndarray
    sensors: np.ndarray
    noise: np.ndarray
    scores: np.ndarray
    t: int = 0

    def act(self, a):
        if self.family == "integrator":
            self.hidden += self.scores[a]
        else:
            self.hidden += self.impulse[self.t]
        signal = self.hidden if a == 3 and self.family != "impossible" else 0.
        obs = self.sensors[self.t].copy()
        y = float(signal + self.noise[self.t])
        self.t += 1
        return obs, y, float(signal)

    def snapshot(self):
        return {"t": self.t, "hidden_evaluator": self.hidden}

    def restore(self, state):
        self.t = state["t"]
        self.hidden = state["hidden_evaluator"]


def packet(family, gen, scale=1., forced_sign=None, long_test=False):
    common, hidden = [np.random.default_rng(x) for x in gen.spawn(2)]
    n = int(common.integers(70, 79)) if long_test else int(common.integers(44, 67))
    noise = common.normal(0, .042, n)
    raw = common.normal(0, .026, (n, S))
    schedules = [0, n//6, n//4] if family == "variable" else [0]
    if family == "short":
        schedules = [n-2]
    if family == "markov":
        schedules = [n-1]
    if family in ("integrator", "impossible"):
        schedules = []
    impulsive = np.zeros(n)
    signed = float(hidden.choice([-1, 1])) if forced_sign is None else forced_sign
    # Physical sensor mixing is independent of action IDs and of the pulse amplitude.
    amplitude = signed * hidden.uniform(.32, .90) * scale
    for index, t in enumerate(schedules):
        impulsive[t] = (.72**index) * amplitude / (1.55 if family == "variable" else 1)
        raw[t] += impulsive[t] * np.array([.7, -.4, .3])
    actions = common.choice(3, n, p=[.76,.12,.12])
    # All discriminating actions of the integrator are older than the fixed suffix.
    if family == "integrator":
        width = max(4, n-35)
        actions[width:-1] = 0
        if forced_sign is not None:
            actions[:width] = 0
            actions[:min(width,8)] = 1 if signed > 0 else 2
    actions[-1] = 3
    scores = scale * np.array([0., .18, -.18, 0.])
    w = PacketWorld(family, amplitude if family == "impossible" else 0., impulsive, actions, raw, noise, scores)
    data = [w.act(a) for a in actions[:n//2]]
    checkpoint = w.snapshot()
    suffix = [w.act(a) for a in actions[n//2:]]
    final = w.snapshot()
    w.restore(checkpoint)
    assert all(np.array_equal(z[0], zz[0]) and z[1:] == zz[1:]
               for z,zz in zip(suffix, (w.act(a) for a in actions[n//2:])))
    assert final == w.snapshot()
    observations, observed, signal = zip(*(data+suffix))
    return np.array(observations), actions, np.array(observed), signal[-1], checkpoint


def collect(family, seed, count, scale=1., long_test=False):
    return [packet(family, c, scale, long_test=long_test) for c in seed.spawn(count)]


def pairs(family, seed):
    result = []
    for p in seed.spawn(16):
        a = packet(family, np.random.SeedSequence(p.entropy, spawn_key=p.spawn_key), forced_sign=1, long_test=True)
        b = packet(family, np.random.SeedSequence(p.entropy, spawn_key=p.spawn_key), forced_sign=-1, long_test=True)
        n = len(a[1])
        if family in (*LONG, "impossible"):
            assert np.array_equal(a[0][-32:],b[0][-32:]) and np.array_equal(a[1][-32:],b[1][-32:])
            assert np.array_equal(a[2][-32:-1],b[2][-32:-1])
        if family == "impossible":
            assert np.array_equal(a[2],b[2]) and a[3] == b[3]
        if family in LONG:
            assert abs(a[3] - b[3]) > .2 and n > 32
        result.extend([a,b])
    return result


def state_world(root, family):
    tick = process_time_ns()
    rand = np.random.SeedSequence([root, 4201, FAMILIES.index(family)])
    source, target, early, alias = rand.spawn(4)
    ancestry = collect(family, source, 64)
    new = collect(family, target, 24, 1.18, long_test=True)
    shots = collect(family, early, 12, 1.18)
    paired = pairs(family, alias)
    return ancestry, new, shots, paired, process_time_ns() - tick


def factual_rows(packet):
    x, a, y, _, _ = packet
    return {"sensor": x.tolist(), "action": a.tolist(), "y": y.tolist()}


def hidden_signal(packet):
    return packet[3]


def masked_inputs(packet, actions=True, permute=None):
    sensor, ac, y, _, _ = packet
    hist = np.r_[-1,ac[:-1]]
    if permute is not None:
        hist[1:] = permute.permutation(hist[1:])
    one = np.eye(A+1)[hist+1][:,1:]
    if not actions:
        one *= 0
    return np.c_[sensor, np.r_[0.,y[:-1]], one]
