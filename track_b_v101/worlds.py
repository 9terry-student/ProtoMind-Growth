"""Evaluator only. No learner or planner imports this module.

Provides:
1. Canonical Compositional World (World) for direct blind re-verification under
   fresh unexposed seeds.
2. Procedural Blind Randomized Compositional World (BlindWorldSpec, BlindWorld)
   with randomized observation axes (driver != 0), randomized action indices,
   randomized decay/relation coefficients, randomized activation thresholds/directions,
   and multi-length / multi-topology compositions (length-2 chains, length-3 3-hop
   chains, branching DAGs, convergent DAGs, and negative controls).
"""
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


class BlindWorldSpec:
    """Procedural generator for blind compositional environments.

    Randomizes observation axes (driver guaranteed != 0), action indices, baseline
    decay coefficients, relation slopes, and activation thresholds/directions.
    Never passed to learner or planner.
    """
    def __init__(self, seed):
        self.seed = int(seed)
        rng = np.random.default_rng(seed)
        drv = int(rng.integers(1, 6))
        rem = [i for i in range(6) if i != drv]
        rng.shuffle(rem)
        # Axes: (driver, y_aux, z1_target, u1_inter, u2_inter, z2_target)
        self.axes = (drv, int(rem[0]), int(rem[1]), int(rem[2]), int(rem[3]), int(rem[4]))
        self.act_perm = tuple(int(x) for x in rng.permutation(5))
        a0, a1, a2, a3, a4 = self.act_perm

        # 7 distinct non-self directed action pairs
        self.slot_old = 5 + 5 * a0 + a2
        self.slot_A = 5 + 5 * a1 + a3
        self.slot_B = 5 + 5 * a3 + a4
        self.slot_B_mid = 5 + 5 * a3 + a2
        self.slot_C = 5 + 5 * a2 + a4
        self.slot_B_branch = 5 + 5 * a3 + a0
        self.slot_D_conv = 5 + 5 * a4 + a1

        self.gamma = np.zeros(6, dtype=np.float32)
        self.gamma[drv] = 1.0
        self.gamma[rem[0]] = float(rng.uniform(0.30, 0.39))
        self.gamma[rem[1]] = float(rng.uniform(0.15, 0.19))
        self.gamma[rem[2]] = float(rng.uniform(0.35, 0.39))
        self.gamma[rem[3]] = float(rng.uniform(0.29, 0.33))
        self.gamma[rem[4]] = float(rng.uniform(0.15, 0.19))

        base_offs = np.array([0.68, 0.58, -0.68, -0.48, 0.23], dtype=np.float32)
        self.offsets = base_offs[np.argsort(self.act_perm)]

        # Randomized activation conditions (excluding canonical -0.30) and gains
        self.dir_A = float(rng.choice([-1.0, 1.0]))
        self.th_A = float(rng.uniform(-0.23, -0.16))
        self.c_A = float(rng.uniform(1.28, 1.36))

        self.th_B = float(rng.uniform(-0.12, -0.05))
        self.c_B = float(rng.uniform(1.55, 1.64))

        self.th_B_mid = 0.0
        self.c_B_mid = float(rng.uniform(1.44, 1.52))

        self.th_C = 0.0
        self.c_C = float(rng.uniform(1.58, 1.66))

        self.th_B_branch = 0.0
        self.c_B_branch = float(rng.uniform(1.28, 1.36))

        self.c_D_conv = float(rng.uniform(1.56, 1.66))
        self.c_old = float(rng.uniform(1.62, 1.72))

        u1_typ = self.c_A * (0.62 - self.th_A)
        self.goal_chain2_h4 = round(float(-0.28 + self.c_B * (u1_typ - self.th_B) * 0.90), 2)
        self.goal_chain2_h5 = round(float(-0.28 + self.c_B * (u1_typ - self.th_B) * 1.02), 2)
        u1_conv = self.gamma[rem[2]] * (self.c_D_conv * (0.64 - self.th_A)) + self.c_A * (0.64 - self.th_A)
        self.goal_converge_h5 = round(float(-0.28 + self.c_B * (u1_conv - self.th_B) * 0.94), 2)
        self.goal_branch_h4 = round(float(-0.25 + self.c_B_branch * u1_typ * 0.88), 2)
        u2_typ = self.c_B_mid * u1_typ
        self.goal_chain3_h5 = round(float(-0.25 + self.c_C * u2_typ * 0.82), 2)

    def metadata(self):
        return dict(
            seed=self.seed,
            axes=list(self.axes),
            act_perm=list(self.act_perm),
            slots=dict(
                old=self.slot_old,
                A=self.slot_A,
                B=self.slot_B,
                B_mid=self.slot_B_mid,
                C=self.slot_C,
                B_branch=self.slot_B_branch,
                D_conv=self.slot_D_conv,
            ),
            gamma=[round(float(x), 5) for x in self.gamma],
            dir_A=self.dir_A,
            th_A=round(self.th_A, 5),
            c_A=round(self.c_A, 5),
            th_B=round(self.th_B, 5),
            c_B=round(self.c_B, 5),
            c_B_mid=round(self.c_B_mid, 5),
            c_C=round(self.c_C, 5),
            c_B_branch=round(self.c_B_branch, 5),
            c_D_conv=round(self.c_D_conv, 5),
            c_old=round(self.c_old, 5),
        )


class BlindWorld:
    def __init__(self, kind, seed, spec=None, disable=()):
        self.kind = kind
        self.seed = seed
        self.spec = spec if spec is not None else BlindWorldSpec(seed)
        self.disable = set(disable)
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
        sp = self.spec
        drv, ay, az1, au1, au2, az2 = sp.axes
        a0, a1, a2, a3, a4 = sp.act_perm
        x_drv, y_v, z1_v, u1_v, u2_v, z2_v = (
            obs[..., drv], obs[..., ay], obs[..., az1], obs[..., au1], obs[..., au2], obs[..., az2]
        )
        offset = sp.offsets[action]
        gain = -1.0 if self.kind == 'reverse' else 0.55 if self.kind == 'shift' else 1.0

        act_drv_pos = np.maximum(sp.dir_A * x_drv, 0.0)
        act_A_hinge = np.maximum(sp.dir_A * x_drv - sp.th_A, 0.0)
        act_B_hinge = np.maximum(u1_v - sp.th_B, 0.0)
        act_u1_pos = np.maximum(u1_v, 0.0)
        act_u2_pos = np.maximum(u2_v, 0.0)

        r_old = (prev == a0) * (action == a2) * act_drv_pos * gain
        r_A = 0.0 if 'A' in self.disable else (prev == a1) * (action == a3) * act_A_hinge
        r_B = 0.0 if 'B' in self.disable else (prev == a3) * (action == a4) * act_B_hinge
        r_B_mid = 0.0 if 'B_mid' in self.disable else (prev == a3) * (action == a2) * act_u1_pos
        r_C = 0.0 if 'C' in self.disable else (prev == a2) * (action == a4) * act_u2_pos
        r_B_br = 0.0 if 'B_branch' in self.disable else (prev == a3) * (action == a0) * act_u1_pos
        r_D_cv = 0.0 if 'D_conv' in self.disable else (prev == a4) * (action == a1) * act_A_hinge

        use_a = self.kind in ('A', 'ABC', 'reverse')
        use_b = self.kind in ('B', 'ABC', 'reverse')
        use_c = self.kind in ('C', 'ABC', 'reverse')

        out = np.empty_like(obs, dtype=np.float32)
        out[..., drv] = x_drv
        out[..., ay] = sp.gamma[ay] * y_v + offset + 0.20 * np.sin(7.0 * x_drv)
        out[..., az1] = (
            sp.gamma[az1] * z1_v
            + np.where(action == a2, 0.10, -0.25)
            + sp.c_old * r_old
            + use_b * sp.c_B * r_B
        )
        out[..., au1] = (
            sp.gamma[au1] * u1_v
            + 0.28 * np.sin(7.0 * x_drv + action)
            + use_a * sp.c_A * r_A
            + use_c * sp.c_D_conv * r_D_cv
        )
        out[..., au2] = (
            sp.gamma[au2] * u2_v
            + 0.28 * np.cos(5.0 * x_drv - action)
            + use_b * sp.c_B_mid * r_B_mid
        )
        out[..., az2] = (
            sp.gamma[az2] * z2_v
            + np.where(action == a4, 0.08, -0.22)
            + use_b * sp.c_B_branch * r_B_br
            + use_c * sp.c_C * r_C
        )
        return out.astype(np.float32)


KINDS = ('old', 'shift', 'A', 'B', 'AB', 'reverse')
ALT_KINDS = ('old', 'A2', 'B2', 'A2B2')
SCHEDULE = (('old', 8), ('shift', 16), ('A', 16), ('B', 16), ('AB', 16), ('reverse', 16), ('old', 16))
ALT_SCHEDULE = (('old', 8), ('A2', 16), ('B2', 16), ('A2B2', 16))

BLIND_KINDS = ('old', 'A', 'B', 'C', 'ABC', 'reverse')
BLIND_SCHEDULE = (('old', 8), ('A', 16), ('B', 16), ('C', 16), ('ABC', 16), ('reverse', 16), ('old', 16))


def collect(kind, seed, index, length=12):
    env = World(kind, seed)
    start = initial(env.reset())
    rng = np.random.default_rng(seed + 97)
    actions = rng.integers(5, size=length)
    out = []
    for a in actions:
        out.append(env.step(int(a)))
    return Episode(f'e/{index}', start, actions, np.stack(out))


def collect_blind(kind, seed, index, spec, length=12):
    env = BlindWorld(kind, seed, spec=spec)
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


def tasks_blind(kind, seed, spec):
    """Task generator for BlindWorld across single-relation, reachable, and compositional strata."""
    drv, ay, az1, au1, au2, az2 = spec.axes
    g_u1 = 0.82 if kind in ('A', 'ABC', 'reverse') else 0.25
    stratum_u1 = 'single_A' if kind in ('A', 'ABC', 'reverse') else 'reachable'
    has_comp = kind in ('ABC', 'reverse')
    specs = [
        (2, az1, 0.10, 'reachable'),
        (4, az1, 0.55, 'reachable'),
        (4, au1, g_u1, stratum_u1),
        (5, au1, 2.40, 'unreachable'),
        (3, az1, -0.25, 'easy'),
    ]
    if kind in ('B', 'ABC', 'reverse'):
        specs.append((3, az1, 0.25, 'single_B'))
    if kind in ('C', 'ABC', 'reverse'):
        specs.append((3, az2, 0.22, 'single_C'))
    if has_comp:
        specs.extend([
            (4, az1, spec.goal_chain2_h4, 'composition_h4'),
            (5, az1, spec.goal_chain2_h5, 'composition_h5'),
            (5, az2, spec.goal_chain3_h5, 'composition_chain3_h5'),
            (4, az2, spec.goal_branch_h4, 'composition_branch_h4'),
            (5, az1, spec.goal_converge_h5, 'composition_converge_h5'),
        ])
    else:
        specs.append((5, az1, spec.goal_chain2_h5, 'comp_negative_control'))

    for i, (h, axis, goal, stratum) in enumerate(specs):
        matched = None
        for attempt in range(256):
            s_env = seed + i * 37 + attempt * 101
            env = BlindWorld(kind, s_env, spec=spec)
            start = initial(env.reset())
            stats = oracle(env, start, h, axis, goal)
            if stratum == 'reachable':
                ok = stats['best'] <= 0.12 and stats['fraction'] <= 0.5
            elif stratum == 'single_A':
                ok = stats['best'] <= 0.12 and stats['fraction'] <= 0.4
                if ok:
                    env_no = BlindWorld(kind, s_env, spec=spec, disable=('A',))
                    ok = oracle(env_no, start, h, axis, goal)['best'] > 0.16
            elif stratum == 'single_B':
                ok = stats['best'] <= 0.12 and stats['fraction'] <= 0.4 and (spec.dir_A * start[drv]) <= 0.0
                if ok:
                    env_no = BlindWorld(kind, s_env, spec=spec, disable=('B',))
                    ok = oracle(env_no, start, h, axis, goal)['best'] > 0.16
            elif stratum == 'single_C':
                ok = stats['best'] <= 0.12 and stats['fraction'] <= 0.4 and (spec.dir_A * start[drv]) <= 0.0
                if ok:
                    env_no = BlindWorld(kind, s_env, spec=spec, disable=('C',))
                    ok = oracle(env_no, start, h, axis, goal)['best'] > 0.16
            elif stratum in ('unreachable', 'comp_negative_control'):
                ok = stats['best'] > 0.12
            elif stratum == 'easy':
                ok = stats['fraction'] > 0.5
            else:
                ok = stats['best'] <= 0.12 and stats['fraction'] <= 0.06
                if ok:
                    req = {
                        'composition_h4': ('A', 'B'),
                        'composition_h5': ('A', 'B'),
                        'composition_chain3_h5': ('A', 'B_mid', 'C'),
                        'composition_branch_h4': ('A', 'B_branch'),
                        'composition_converge_h5': ('A', 'B', 'D_conv'),
                    }[stratum]
                    for r_dis in req:
                        env_d = BlindWorld(kind, s_env, spec=spec, disable=(r_dis,))
                        if oracle(env_d, start, h, axis, goal)['best'] <= 0.16:
                            ok = False
                            break
            if ok:
                matched = (env, start, h, axis, goal, 0.12, stratum)
                break
        if matched is None:
            raise RuntimeError(f'Failed to sample valid blind task for {kind} {stratum} seed={seed}')
        yield matched


def multi_instance_blind_compositions(seed, spec, instances=3):
    """Multi-topology unseen compositions and negative controls in BlindWorld."""
    drv, ay, az1, au1, au2, az2 = spec.axes
    suite_specs = (
        ('ABC', 4, az1, spec.goal_chain2_h4, 'blind_chain2_h4', ('A', 'B')),
        ('ABC', 5, az1, spec.goal_chain2_h5, 'blind_chain2_h5', ('A', 'B')),
        ('ABC', 5, az2, spec.goal_chain3_h5, 'blind_chain3_h5', ('A', 'B_mid', 'C')),
        ('ABC', 4, az2, spec.goal_branch_h4, 'blind_branch_h4', ('A', 'B_branch')),
        ('ABC', 5, az1, spec.goal_converge_h5, 'blind_converge_h5', ('A', 'B', 'D_conv')),
        ('reverse', 5, az1, spec.goal_chain2_h5, 'blind_reverse_chain2_h5', ('A', 'B')),
        ('A', 5, az1, spec.goal_chain2_h5, 'neg_control_blind_A_only', ()),
        ('B', 5, az2, spec.goal_chain3_h5, 'neg_control_blind_B_only', ()),
        ('ABC', 5, az1, 3.40, 'neg_control_blind_unreachable', ()),
    )
    out = []
    for s_idx, (kind, h, axis, goal, tag, req) in enumerate(suite_specs):
        is_neg = tag.startswith('neg_control_')
        found_count = 0
        for attempt in range(256):
            s_env = seed + 90000 + s_idx * 409 + attempt * 131
            env = BlindWorld(kind, s_env, spec=spec)
            start = initial(env.reset())
            stats = oracle(env, start, h, axis, goal)
            if is_neg:
                ok = stats['best'] > 0.12
            else:
                ok = stats['best'] <= 0.12 and stats['fraction'] <= 0.06
                if ok:
                    for r_dis in req:
                        env_d = BlindWorld(kind, s_env, spec=spec, disable=(r_dis,))
                        if oracle(env_d, start, h, axis, goal)['best'] <= 0.16:
                            ok = False
                            break
            if ok:
                out.append((kind, tag, found_count, env, start, h, axis, goal, 0.12, stats))
                found_count += 1
                if found_count == instances:
                    break
        if found_count < instances:
            raise RuntimeError(f'Failed to sample {instances} blind instances for {tag}')
    return out
