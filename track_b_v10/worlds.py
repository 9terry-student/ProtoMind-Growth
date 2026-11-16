"""Evaluator only. No learner or planner imports this module."""
from itertools import product
import numpy as np
from track_b_origin.representation import initial
from track_b_v05.environment import Episode


class World:
    def __init__(self, kind, seed):
        self.kind = kind
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.obs = self.rng.uniform(-.8, .8, 6).astype(np.float32)
        self.prev = -1
        return self.obs.copy()

    def step(self, action):
        self.obs = self.transition(self.obs, np.asarray(action), np.asarray(self.prev))
        self.prev = action
        return self.obs.copy()

    def transition(self, obs, action, prev):
        x, y, z, u, v, w = np.moveaxis(obs, -1, 0)
        offset = np.asarray((.68, .58, -.68, -.48, .23))[action]
        gain = -1. if self.kind == 'reverse' else .55 if self.kind == 'shift' else 1.
        old = (prev == 0) * (action == 2) * np.maximum(x, 0) * gain
        first = (prev == 1) * (action == 3) * np.maximum(x + .3, 0)
        second = (prev == 3) * (action == 4) * np.maximum(u, 0)
        alt_a = (prev == 4) * (action == 1) * np.maximum(x + .3, 0)
        alt_b = (prev == 1) * (action == 4) * np.maximum(u, 0)
        use_a = self.kind in ('A', 'AB', 'reverse')
        use_b = self.kind in ('B', 'AB', 'reverse')
        use_a2 = self.kind in ('A2', 'A2B2')
        use_b2 = self.kind in ('B2', 'A2B2')
        return np.stack((
            x,
            .35 * y + offset + .20 * np.sin(7 * x),
            .16 * z + np.where(action == 2, .10, -.25) + 1.70 * old + use_b * 1.6 * second + use_b2 * 1.6 * alt_b,
            .32 * u + .22 * np.sin(7 * x + action) + use_a * 1.3 * first + use_a2 * 1.3 * alt_a,
            .22 * v + offset * x,
            .38 * w + .24 * np.cos(6 * x - action),
        ), axis=-1).astype(np.float32)


KINDS = ('old', 'shift', 'A', 'B', 'AB', 'reverse')
ALT_KINDS = ('old', 'A2', 'B2', 'A2B2')
SCHEDULE = (('old', 8), ('shift', 16), ('A', 16), ('B', 16), ('AB', 16), ('reverse', 16), ('old', 16))
ALT_SCHEDULE = (('old', 8), ('A2', 16), ('B2', 16), ('A2B2', 16))


def collect(kind, seed, index, length=12):
    env = World(kind, seed)
    start = initial(env.reset())
    rng = np.random.default_rng(seed + 97)
    actions = rng.integers(5, size=length)
    out = []
    for a in actions:
        out.append(env.step(int(a)))
    return Episode(f'e/{index}', start, actions, np.stack(out))


def sequences(horizon):
    return np.asarray(list(product(range(5), repeat=horizon)), dtype=np.int64)


def oracle(world, start, horizon, axis, goal):
    seq = sequences(horizon)
    obs = np.repeat(start[None, :6], len(seq), axis=0)
    prev = np.full(len(seq), -1)
    for a in seq.T:
        obs = world.transition(obs, a, prev)
        prev = a
    loss = np.abs(obs[:, axis] - goal)
    return dict(
        best=float(loss.min()),
        fraction=float(np.mean(loss <= .12)),
        span=float(np.ptp(obs[:, axis])),
        optimal_actions=seq[int(loss.argmin())].tolist(),
    )


def tasks_v09(kind, seed):
    """Preserved v0.9 7-task generator for direct regression comparison."""
    specs = (
        (2, 2, .1, 'reachable'),
        (4, 2, .55, 'reachable'),
        (5, 2, 1., 'reachable'),
        (4, 3, .25, 'reachable'),
        (5, 3, .65, 'unreachable'),
        (3, 2, -.25, 'easy'),
        (5, 2, 1.8, 'composition'),
    )
    for i, (h, axis, goal, stratum) in enumerate(specs):
        fallback = None
        for attempt in range(64):
            env = World(kind, seed + i * 37 + attempt * 101)
            start = initial(env.reset())
            stats = oracle(env, start, h, axis, goal)
            if fallback is None:
                fallback = (env, start)
            ok = (
                (stats['best'] <= .12 and stats['fraction'] <= .5) if stratum == 'reachable' else
                (stats['best'] > .12 if stratum == 'unreachable' else
                 stats['fraction'] > .5 if stratum == 'easy' else stats['best'] <= .12)
            )
            if ok:
                break
        else:
            env, start = fallback
        yield env, start, h, axis, goal, .12


def tasks(kind, seed):
    """Repaired v0.10 task generator: zero unreachable fallbacks on reachable/compositional strata."""
    g_h5 = .65 if kind == 'shift' else 1.0
    g_u = .85 if kind in ('A', 'AB', 'reverse', 'A2', 'A2B2') else .25
    stratum_u = 'single_A' if kind in ('A', 'AB', 'reverse', 'A2', 'A2B2') else 'reachable'
    has_comp = kind in ('AB', 'reverse', 'A2B2')
    specs = [
        (2, 2, .10, 'reachable'),
        (4, 2, .55, 'reachable'),
        (5, 2, g_h5, 'reachable'),
        (4, 3, g_u, stratum_u),
        (5, 3, 1.95, 'unreachable'),
        (3, 2, -.25, 'easy'),
    ]
    if kind in ('B', 'AB', 'reverse', 'B2', 'A2B2'):
        specs.append((3, 2, .25, 'single_B'))
    if has_comp:
        specs.extend([
            (4, 2, 1.48, 'composition_h4'),
            (5, 2, 1.80, 'composition_h5'),
        ])
    else:
        specs.append((5, 2, 1.80, 'comp_negative_control'))

    for i, (h, axis, goal, stratum) in enumerate(specs):
        matched = None
        for attempt in range(128):
            env = World(kind, seed + i * 37 + attempt * 101)
            start = initial(env.reset())
            stats = oracle(env, start, h, axis, goal)
            if stratum == 'reachable':
                ok = stats['best'] <= .12 and stats['fraction'] <= .5
            elif stratum == 'single_A':
                ok = stats['best'] <= .12 and stats['fraction'] <= .4
            elif stratum == 'single_B':
                ok = stats['best'] <= .12 and stats['fraction'] <= .4 and start[0] <= 0.0
            elif stratum in ('unreachable', 'comp_negative_control'):
                ok = stats['best'] > .12
            elif stratum == 'easy':
                ok = stats['fraction'] > .5
            else:
                ok = stats['best'] <= .12 and stats['fraction'] <= .05
            if ok:
                matched = (env, start, h, axis, goal, .12, stratum)
                break
        if matched is None:
            raise RuntimeError(f'Failed to sample valid task for {kind} {stratum} seed={seed}')
        yield matched


def multi_instance_compositions(seed, instances=3):
    """Multiple unseen compositional task types, negative controls, and fresh environment instances."""
    suite_specs = (
        ('AB', 4, 2, 1.48, 'chain_AB_h4'),
        ('AB', 5, 2, 1.62, 'chain_AB_mid_h5'),
        ('AB', 5, 2, 1.80, 'chain_AB_h5'),
        ('reverse', 4, 2, 1.48, 'chain_reverse_AB_h4'),
        ('reverse', 5, 2, 1.80, 'chain_reverse_AB_h5'),
        ('A', 5, 2, 1.80, 'neg_control_A_only_h5'),
        ('B', 5, 2, 1.80, 'neg_control_B_only_h5'),
        ('AB', 5, 2, 2.85, 'neg_control_unreachable_AB'),
    )
    out = []
    for s_idx, (kind, h, axis, goal, tag) in enumerate(suite_specs):
        is_neg = tag.startswith('neg_control_')
        found_count = 0
        for attempt in range(256):
            env = World(kind, seed + 70000 + s_idx * 409 + attempt * 131)
            start = initial(env.reset())
            stats = oracle(env, start, h, axis, goal)
            if is_neg:
                ok = stats['best'] > .12
            else:
                ok = stats['best'] <= .12 and stats['fraction'] <= .05
            if ok:
                out.append((kind, tag, found_count, env, start, h, axis, goal, .12, stats))
                found_count += 1
                if found_count == instances:
                    break
        if found_count < instances:
            raise RuntimeError(f'Failed to sample {instances} instances for {tag}')
    return out
