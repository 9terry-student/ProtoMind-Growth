"""Persistent physical simulation. Only arrays returned as observations enter the learners."""
from dataclasses import dataclass
from time import process_time_ns

import numpy as np

A = 4
D = 3
LAG = 3
WORLDS = ("related", "partial", "unrelated", "alias", "remap")
BIRTH = ("shared", "partial", "none", "static", "alias")


def orthogonal(rng, n):
    return np.linalg.qr(rng.normal(size=(n, n)))[0]


def generate_maps(rng):
    raw = rng.normal(size=(A, D, D))
    singular = np.linalg.svd(raw, compute_uv=False)[:, 0]
    mats = .52 * np.eye(D) + .31 * raw / singular[:, None, None]
    offs = rng.normal(0, .25, (A, D))
    return mats, offs


@dataclass
class World:
    mat: np.ndarray
    offset: np.ndarray
    sensor: np.ndarray
    residual: np.ndarray
    out: np.ndarray
    state: np.ndarray
    noise: np.random.Generator

    def observe(self):
        return (self.sensor @ (self.state + .10 * self.state ** 2)
                + self.noise.normal(0, .021, D))

    def act(self, action):
        gate = .07 * self.out[action] @ np.tanh(2 * self.state)
        correction = self.residual[action] * np.tanh(gate)
        self.state = (self.mat[action] @ self.state + self.offset[action] + correction
                      + self.noise.normal(0, .012, D))
        return self.observe()

    def state_dict(self):
        return {k: getattr(self, k).tolist() for k in ("mat", "offset", "sensor", "residual", "out", "state")} | {
            "rng": self.noise.bit_generator.state
        }

    @classmethod
    def restore(cls, saved):
        rng = np.random.default_rng(0)
        rng.bit_generator.state = saved["rng"]
        return cls(*(np.array(saved[k]) for k in ("mat", "offset", "sensor", "residual", "out", "state")), rng)


def setup(root, tag, regime, birth=False):
    variants = BIRTH if birth else WORLDS
    seq = np.random.SeedSequence([root, tag, variants.index(regime)])
    g, drift, calibration = map(np.random.default_rng, seq.spawn(3))
    mat, offset = generate_maps(g)
    mix = orthogonal(g, 3) @ np.diag([1., .8, .22])
    residual = g.uniform(.10, .26, (A, D))
    out = g.normal(0, 1.2, (A, D))
    order = calibration.permutation(A)
    forbidden = {(int(order[i]), int(order[(i + 2) % A])) for i in range(3)}
    if regime == "alias":
        mat[:, :2, 2] = 0
        mix[:, 2] = 0
        out[:, 2] = 0
    return seq, drift, (mat, offset, mix, residual, out), forbidden


def make(param, rng, start_scale=.3):
    return World(*[p.copy() for p in param], rng.normal(0, start_scale, D), rng)


def perturb(param, rng, strength=.055, mode="related"):
    mat, off, sensor, residual, out = (p.copy() for p in param)
    if mode == "unrelated":
        return (*generate_maps(rng), sensor, residual, rng.normal(0, 1.2, out.shape))
    mat += rng.normal(0, strength / 2, mat.shape)
    off += rng.normal(0, strength, off.shape)
    if mode == "partial":
        choice = int(rng.integers(A))
        mat[choice] = .53 * np.eye(D) - .24 * mat[choice]
        off[choice] += rng.normal(0, .35, D)
    if mode == "alias":
        mat[:, :2, 2] = 0
        off[:, 2] += .40
        out[:, 2] = 0
    if mode == "remap":
        sensor = orthogonal(rng, D) @ sensor
    return mat, off, sensor, residual, out


def safe_actions(rng, n, forbidden, last=None):
    ans = []
    for _ in range(n):
        allowed = [a for a in range(A) if (last, a) not in forbidden]
        last = int(rng.choice(allowed))
        ans.append(last)
    return np.array(ans, dtype=int)


def stream(world, actions, continuation=None):
    z = [world.observe() if continuation is None else continuation]
    for action in actions:
        z.append(world.act(action))
    return np.array(z)


def panel(spec, rng, forbidden, h=8, count=8):
    cases = {}
    forbidden = sorted(forbidden)
    for scenario in ("seen", "unseen", "long", "new_start"):
        xs, acts, ys = [], [], []
        for i in range(count):
            w = make(spec, rng, start_scale=.85 if scenario == "new_start" else .32)
            pre = safe_actions(rng, LAG - 1, set(forbidden))
            x = stream(w, pre)
            n = h if scenario == "long" else 4
            if scenario == "seen":
                a = safe_actions(rng, n, set(forbidden), int(pre[-1]))
            else:
                a = rng.integers(A, size=n)
                a[:2] = forbidden[i % len(forbidden)]
            y = stream(w, a, continuation=x[-1])[1:]
            xs.append(x)
            acts.append(a)
            ys.append(y)
        cases[scenario] = (np.array(xs), np.array(acts), np.array(ys))
    return cases


def main_world(root, regime):
    start = process_time_ns()
    seq, drift, base, forbidden = setup(root, 4101, regime)
    ancestors_rng, target_rng, sample, test = map(np.random.default_rng, seq.spawn(4))
    specs = [perturb(base, drift, .045, "alias" if regime == "alias" else "related") for _ in range(4)]
    source = make(specs[0], ancestors_rng)
    src_actions = safe_actions(sample, 480, forbidden)
    obs = [source.observe()]
    for i, action in enumerate(src_actions):
        if not i % 120:
            source.mat, source.offset, source.sensor, source.residual, source.out = specs[i // 120]
        obs.append(source.act(action))
    target_spec = perturb(base, drift, .060, regime)
    target = make(target_spec, target_rng)
    ta = safe_actions(sample, 96, forbidden)
    y = stream(target, ta[:48])
    checkpoint = target.state_dict()
    tail = stream(target, ta[48:], continuation=y[-1])[1:]
    restore = World.restore(checkpoint)
    check = stream(restore, ta[48:], continuation=y[-1])[1:]
    assert np.array_equal(check, tail)
    to = np.r_[y, tail]
    env_cpu = process_time_ns() - start
    tests = panel(target_spec, test, forbidden)
    single_actions = set(src_actions) & set(ta)
    realized_pairs = set(zip(src_actions[:-1], src_actions[1:])) | set(zip(ta[:-1], ta[1:]))
    assert len(single_actions) == A and not (realized_pairs & forbidden)
    block = base[0][0] @ base[0][1] - base[0][1] @ base[0][0]
    design = {"forbidden": sorted(forbidden), "single_actions": sorted(int(a) for a in single_actions),
              "truth_commutator_norm": float(np.linalg.norm(block)), "scenario": regime}
    return np.array(obs), src_actions, to, ta, tests, design, checkpoint, env_cpu


def birth_world(root, regime):
    start = process_time_ns()
    seq, random, base, forbidden = setup(root, 4102, regime, birth=True)
    env, plan, test = map(np.random.default_rng, seq.spawn(3))
    world = make(base, env)
    actions = safe_actions(plan, 288, forbidden)
    tone = random.normal(size=D)
    tone /= np.linalg.norm(tone)
    shared = random.normal(size=D)
    shared /= np.linalg.norm(shared)
    cut = [0, 73, 151, 224]
    specs = []
    obs = [world.observe()]
    for i, a in enumerate(actions):
        if i in cut:
            context = cut.index(i)
            mat, off, sensor, residual, out = (p.copy() for p in base)
            if context and regime not in ("static", "alias"):
                if regime == "none" or (regime == "partial" and context == 2):
                    direction = random.normal(size=D)
                    direction /= np.linalg.norm(direction)
                else:
                    direction = shared
                out = np.tile(direction * 22, (A, 1))
                residual = random.choice([-1, 1], (A, 1)) * np.tile(tone, (A, 1)) * .34
            if context and regime == "alias":
                off[:, 2] += .34 * context
            spec = mat, off, sensor, residual, out
            specs.append(spec)
            world.mat, world.offset, world.sensor, world.residual, world.out = spec
        obs.append(world.act(a))
    duration = process_time_ns() - start
    tests = [panel(spec, test, forbidden, count=5) for spec in specs]
    # A separate life uses a new response strength and a fresh persistent stream.
    new = [a.copy() for a in specs[-1]]
    new[3] *= -.75
    if regime == "none":
        new[4] = random.normal(0, 15, new[4].shape)
    new_world = make(new, test)
    new_act = safe_actions(plan, 48, forbidden)
    new_obs = stream(new_world, new_act)
    heldout = panel(new, test, forbidden, count=8)
    return np.array(obs), actions, cut, tests, new_obs, new_act, heldout, duration
