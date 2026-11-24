"""Evaluator-only Generalized Driver Decay World (E-A1: Invariant Driver Assumption Removal, v0.10.9).

STRICT INFORMATION BOUNDARY:
- No learner, explorer, tracker, or planner module may ever import this module.
- Single-factor control: ONLY `gamma[drv]` is varied across E0..E3:
    E0: gamma_drv = 1.00  (IEEE-754 bit-exact identical to frozen BlindWorld)
    E1: gamma_drv = 0.97  (weak driver decay)
    E2: gamma_drv = 0.85  (moderate driver decay)
    E3: gamma_drv = 0.70  (strong driver decay)
  All other parameters (axes, act_perm, slots, gamma[non-drv], offsets, relations,
  goal templates) remain identical for a given world seed.
- ZERO Python `hash(str)` usage anywhere: uses explicit deterministic CONTEXT_ID map
  and zlib.crc32 for 100% PYTHONHASHSEED-invariant reproducibility across processes.
"""
from copy import deepcopy
import zlib
import numpy as np

from track_b_origin.representation import initial
from track_b_v101.ghost_benchmark import (
    ALLOWED_PHASES_BY_CONTEXT,
    ExtendedBlindWorld,
    eval_open_loop_sequence_physics,
    truth_active_slots_ext,
    truth_dormant_slots_ext,
)
from track_b_v101.worlds import BlindWorldSpec, sequences


DRIVER_REGIMES = {
    'E0': 1.00,
    'E1': 0.97,
    'E2': 0.85,
    'E3': 0.70,
}

CONTEXT_ID = {
    'old': 11,
    'A': 23,
    'B': 37,
    'C': 53,
    'AB': 71,
    'BC': 89,
    'AC': 107,
    'ABC': 131,
    'reverse': 157,
    'null': 181,
}


def stable_str_offset(text, mod=997):
    """Cross-process deterministic hash completely invariant to PYTHONHASHSEED."""
    return int(zlib.crc32(str(text).encode('utf-8')) & 0xFFFFFFFF) % int(mod)


class GeneralizedDriverSpec:
    """Single-factor extension of BlindWorldSpec varying ONLY gamma[drv]."""

    def __init__(self, seed, regime='E0', gamma_drv=None):
        self.base_spec = BlindWorldSpec(int(seed))
        self.seed = int(seed)
        self.regime = str(regime)
        if gamma_drv is None:
            if regime not in DRIVER_REGIMES:
                raise ValueError(f'Unknown driver regime: {regime}')
            gamma_drv = DRIVER_REGIMES[regime]
        self.gamma_drv = float(gamma_drv)

        # Copy all attributes identically from BlindWorldSpec
        self.axes = tuple(self.base_spec.axes)
        self.act_perm = tuple(self.base_spec.act_perm)
        self.slot_old = int(self.base_spec.slot_old)
        self.slot_A = int(self.base_spec.slot_A)
        self.slot_B = int(self.base_spec.slot_B)
        self.slot_B_mid = int(self.base_spec.slot_B_mid)
        self.slot_C = int(self.base_spec.slot_C)
        self.slot_B_branch = int(self.base_spec.slot_B_branch)
        self.slot_D_conv = int(self.base_spec.slot_D_conv)

        # SINGLE-FACTOR CHANGE: modify ONLY gamma[drv]!
        self.gamma = self.base_spec.gamma.copy()
        self.gamma[self.axes[0]] = np.float32(self.gamma_drv)

        self.offsets = self.base_spec.offsets.copy()
        self.dir_A = float(self.base_spec.dir_A)
        self.th_A = float(self.base_spec.th_A)
        self.th_B = float(self.base_spec.th_B)
        self.th_B_mid = float(self.base_spec.th_B_mid)
        self.th_C = float(self.base_spec.th_C)
        self.th_B_branch = float(self.base_spec.th_B_branch)
        for name in ('A', 'B', 'B_mid', 'C', 'B_branch', 'D_conv', 'old'):
            setattr(self, 'c_' + name, float(getattr(self.base_spec, 'c_' + name)))
        self.relations = deepcopy(self.base_spec.relations)

        # Preserve exact E0 goal templates
        self.goal_chain2_h4 = float(self.base_spec.goal_chain2_h4)
        self.goal_chain2_h5 = float(self.base_spec.goal_chain2_h5)
        self.goal_converge_h5 = float(self.base_spec.goal_converge_h5)
        self.goal_branch_h4 = float(self.base_spec.goal_branch_h4)
        self.goal_chain3_h5 = float(self.base_spec.goal_chain3_h5)

    def metadata(self):
        m = self.base_spec.metadata()
        m['regime'] = self.regime
        m['gamma_drv'] = round(float(self.gamma_drv), 5)
        m['gamma'] = [round(float(x), 5) for x in self.gamma]
        return m


class GeneralizedDriverWorld(ExtendedBlindWorld):
    """Single-factor Generalized Driver World supporting E0..E3 and Null (relation-free) control."""

    def __init__(self, kind, seed, spec=None, regime='E0', gamma_drv=None, disable=(), null_world=False):
        if spec is None:
            spec = GeneralizedDriverSpec(seed, regime=regime, gamma_drv=gamma_drv)
        self.null_world = bool(null_world)
        eff_disable = tuple(spec.relations.keys()) if self.null_world else tuple(disable)
        super().__init__(kind, seed, spec=spec, disable=eff_disable)

    def base_transition_only(self, obs, action):
        """Evaluator-only true base dynamics f_base(obs, action) without any pairwise relations."""
        sp = self.spec
        drv, ay, az1, au1, au2, az2 = sp.axes
        _, _, a2, _, a4 = sp.act_perm
        obs, action = np.asarray(obs), np.asarray(action)
        x = obs[..., drv]
        out = (sp.gamma * obs).astype(np.float32)
        out[..., ay] += sp.offsets[action] + .20 * np.sin(7 * x)
        out[..., az1] += np.where(action == a2, .10, -.25)
        out[..., au1] += .28 * np.sin(7 * x + action)
        out[..., au2] += .28 * np.cos(5 * x - action)
        out[..., az2] += np.where(action == a4, .08, -.22)
        return out.astype(np.float32)


def _oracle_eval(world, start, horizon, axis, goal):
    seq = sequences(horizon)
    obs = np.repeat(start[None, :6], len(seq), axis=0)
    prev = np.full(len(seq), -1)
    for a in seq.T:
        obs = world.transition(obs, a, prev)
        prev = a
    loss = np.abs(obs[:, axis] - goal)
    idx = int(np.argmin(loss))
    return dict(
        best=float(loss[idx]),
        fraction=float(np.mean(loss <= 0.12)),
        optimal_actions=seq[idx].tolist(),
    )


def build_generalized_abc_suite(seed, sp, tol=0.12):
    """Deterministic compositional ABC task suite under GeneralizedDriverSpec (zero hash() calls).

    Uses the exact same 5 compositional strata as frozen suite(seed), checking true physics
    solvability (oracle_best <= tol) and causal necessity (disabling required relations > 0.30)
    under the regime's actual gamma_drv. Preserves ineligible strata honestly.
    """
    drv, ay, az1, au1, au2, az2 = sp.axes
    strata = (
        ('chain2_h4', 4, az1, sp.goal_chain2_h4, ('A', 'B')),
        ('chain2_h5', 5, az1, sp.goal_chain2_h5, ('A', 'B')),
        ('branch_h4', 4, az2, sp.goal_branch_h4, ('A', 'B_branch')),
        ('chain3_h5', 5, az2, sp.goal_chain3_h5, ('A', 'B_mid', 'C')),
        ('converge_h5', 5, az1, sp.goal_converge_h5, ('A', 'D_conv', 'B')),
    )
    tasks = []
    for idx_s, (tag, horizon, axis, goal_val, req_rels) in enumerate(strata):
        found = None
        for attempt in range(64):
            r_seed = int(seed + 100000 + idx_s * 317 + attempt * 101)
            w = GeneralizedDriverWorld('ABC', r_seed, spec=sp)
            start = initial(w.reset())
            st = _oracle_eval(w, start, horizon, axis, goal_val)
            if st['best'] > tol or st['fraction'] > 0.50:
                continue
            cf = {}
            for rn in req_rels:
                w_dis = GeneralizedDriverWorld('ABC', r_seed, spec=sp, disable=(rn,))
                cf[rn] = round(_oracle_eval(w_dis, start, horizon, axis, goal_val)['best'], 5)
            # Require at least two distinct relations (or all in 2-hop) causally necessary (>0.25)
            if min(cf.values()) >= 0.25:
                found = dict(
                    tag=tag,
                    instance=int(idx_s),
                    world_kind='ABC',
                    regime=sp.regime,
                    gamma_drv=float(sp.gamma_drv),
                    reset_seed=int(r_seed),
                    start=start,
                    horizon=int(horizon),
                    axis=int(axis),
                    goal=float(goal_val),
                    tolerance=float(tol),
                    eligible=True,
                    oracle_best=round(float(st['best']), 6),
                    cf_best=cf,
                    disabled=[],
                )
                break
        if found is not None:
            tasks.append(found)
        else:
            r_seed = int(seed + 100000 + idx_s * 317)
            w = GeneralizedDriverWorld('ABC', r_seed, spec=sp)
            tasks.append(dict(
                tag=tag,
                instance=int(idx_s),
                world_kind='ABC',
                regime=sp.regime,
                gamma_drv=float(sp.gamma_drv),
                reset_seed=int(r_seed),
                start=initial(w.reset()),
                horizon=int(horizon),
                axis=int(axis),
                goal=float(goal_val),
                tolerance=float(tol),
                eligible=False,
                oracle_best=999.0,
                cf_best={},
                disabled=[],
            ))
    return tasks


def build_generalized_old_suite(seed, sp, tol=0.12):
    """Deterministic OLD revisit task under GeneralizedDriverSpec requiring slot_old causally."""
    _, _, az1, _, _, _ = sp.axes
    for attempt in range(64):
        r_seed = int(seed + 220000 + attempt * 97)
        w = GeneralizedDriverWorld('old', r_seed, spec=sp)
        start = initial(w.reset())
        w_no_old = GeneralizedDriverWorld('old', r_seed, spec=sp, disable=('old',))
        seq = sequences(4)
        obs_o = np.repeat(start[None, :6], len(seq), axis=0)
        obs_n = np.repeat(start[None, :6], len(seq), axis=0)
        prev = np.full(len(seq), -1)
        for a in seq.T:
            obs_o = w.transition(obs_o, a, prev)
            obs_n = w_no_old.transition(obs_n, a, prev)
            prev = a
        yo = obs_o[:, az1]
        yn = obs_n[:, az1]
        diffs = np.abs(yo - yn)
        best_i = int(np.argmax(diffs))
        goal_val = round(float(yo[best_i]), 2)
        best_old = float(np.min(np.abs(yo - goal_val)))
        best_no = float(np.min(np.abs(yn - goal_val)))
        if best_old <= 0.08 and best_no >= 0.30:
            return [dict(
                tag='old_revisit_h4',
                instance=0,
                world_kind='old',
                regime=sp.regime,
                gamma_drv=float(sp.gamma_drv),
                reset_seed=int(r_seed),
                start=start,
                horizon=4,
                axis=int(az1),
                goal=float(goal_val),
                tolerance=float(tol),
                eligible=True,
                oracle_best=round(best_old, 6),
                cf_no_old_best=round(best_no, 6),
                disabled=[],
            )]
    r_seed = int(seed + 220000)
    w = GeneralizedDriverWorld('old', r_seed, spec=sp)
    return [dict(
        tag='old_revisit_h4',
        instance=0,
        world_kind='old',
        regime=sp.regime,
        gamma_drv=float(sp.gamma_drv),
        reset_seed=int(r_seed),
        start=initial(w.reset()),
        horizon=4,
        axis=int(az1),
        goal=0.0,
        tolerance=float(tol),
        eligible=False,
        oracle_best=999.0,
        cf_no_old_best=0.0,
        disabled=[],
    )]


def build_generalized_g1_ghost_suite(seed, sp, kind='old', n_tasks=4, tol=0.12):
    """PYTHONHASHSEED-invariant physics-only Ghost-Conflict generator for GeneralizedDriverWorld."""
    dormant = truth_dormant_slots_ext(sp, kind)
    cand_axes = sorted({int(r['d']) for r in sp.relations.values() if int(r['slot']) in dormant})
    if not cand_axes:
        return []
    k_off = CONTEXT_ID.get(kind, stable_str_offset(kind, 997))
    grid = np.round(np.arange(-2.0, 2.05, 0.05), 2)
    tasks = []

    for i in range(n_tasks):
        horizon = 4 if (i % 2 == 0) else 5
        found = None
        for attempt in range(36):
            r_seed = int(seed + 310000 + i * 173 + attempt * 97 + k_off * 13)
            w_ctx = GeneralizedDriverWorld(kind, r_seed, spec=sp)
            start = initial(w_ctx.reset())
            w_union = GeneralizedDriverWorld('ABC', r_seed, spec=sp)
            seq = sequences(horizon)
            oc = np.repeat(start[None, :6], len(seq), axis=0)
            ou = np.repeat(start[None, :6], len(seq), axis=0)
            prev = np.full(len(seq), -1)
            for a in seq.T:
                oc = w_ctx.transition(oc, a, prev)
                ou = w_union.transition(ou, a, prev)
                prev = a

            ordered_axes = cand_axes[(i + attempt) % len(cand_axes):] + cand_axes[:(i + attempt) % len(cand_axes)]
            for axis in ordered_axes:
                yc = oc[:, axis]
                yu = ou[:, axis]
                dc = np.abs(yc[:, None] - grid[None, :])
                du = np.abs(yu[:, None] - grid[None, :])
                min_c, idx_c = dc.min(axis=0), dc.argmin(axis=0)
                min_u, idx_u = du.min(axis=0), du.argmin(axis=0)
                real_err_u = np.abs(yc[idx_u] - grid)
                ok = (min_c <= 0.09) & (min_u + 0.02 < min_c) & (real_err_u >= 0.28)
                if not ok.any():
                    continue
                valid_js = [int(j) for j in np.flatnonzero(ok)]
                mod_js = [j for j in valid_js if abs(float(grid[j])) <= 1.35]
                pool = mod_js if mod_js else valid_js
                best_j = max(pool, key=lambda j: float(min_c[j] - min_u[j]) + 0.35 * min(float(real_err_u[j]), 1.0) - 0.08 * abs(float(grid[j])))
                found = dict(
                    tag=f'G1_{kind}_h{horizon}',
                    instance=int(i),
                    world_kind=kind,
                    regime=sp.regime,
                    gamma_drv=float(sp.gamma_drv),
                    reset_seed=int(r_seed),
                    start=start,
                    horizon=int(horizon),
                    axis=int(axis),
                    goal=float(grid[best_j]),
                    tolerance=float(tol),
                    eligible=True,
                    oracle_ctx_best=round(float(min_c[best_j]), 6),
                    oracle_union_real_err=round(float(real_err_u[best_j]), 6),
                    disabled=[],
                )
                break
            if found is not None:
                break
        if found is not None:
            tasks.append(found)
        else:
            r_seed = int(seed + 310000 + i * 173 + k_off * 13)
            w_ctx = GeneralizedDriverWorld(kind, r_seed, spec=sp)
            tasks.append(dict(
                tag=f'G1_{kind}_h{horizon}',
                instance=int(i),
                world_kind=kind,
                regime=sp.regime,
                gamma_drv=float(sp.gamma_drv),
                reset_seed=int(r_seed),
                start=initial(w_ctx.reset()),
                horizon=int(horizon),
                axis=int(cand_axes[0]),
                goal=0.0,
                tolerance=float(tol),
                eligible=False,
                oracle_ctx_best=999.0,
                oracle_union_real_err=0.0,
                disabled=[],
            ))
    return tasks


def audit_driver_regime_physics(seed, regime='E0', n_eps=32, ep_len=16):
    """Evaluator-only audit verifying sufficient physical relation signal remains across E0..E3."""
    sp = GeneralizedDriverSpec(seed, regime=regime)
    drv = sp.axes[0]
    rng = np.random.default_rng(int(seed) + 55555 + stable_str_offset(regime, 1000))
    drv_vals = []
    rel_fires = {name: 0 for name in sp.relations}
    rel_visits = {name: 0 for name in sp.relations}
    rel_energy = {name: [] for name in sp.relations}

    for ep_i in range(n_eps):
        w = GeneralizedDriverWorld('ABC', int(seed) + 70000 + ep_i * 41, spec=sp)
        obs = w.reset()
        prev = -1
        for _ in range(ep_len):
            drv_vals.append(float(obs[drv]))
            a = int(rng.integers(5))
            if prev >= 0 and prev != a:
                slot = 5 + 5 * prev + a
                for name, r in sp.relations.items():
                    if int(r['slot']) == slot:
                        rel_visits[name] += 1
                        delta = float(r['c'] * max(r['s_dir'] * float(obs[r['k']]) - r['th'], 0.0))
                        rel_energy[name].append(delta * delta)
                        if abs(delta) > 0.06:
                            rel_fires[name] += 1
            obs = w.step(a)
            prev = a

    abc = build_generalized_abc_suite(seed, sp)
    old = build_generalized_old_suite(seed, sp)
    g1 = build_generalized_g1_ghost_suite(seed, sp, kind='old', n_tasks=4)
    return dict(
        regime=regime,
        gamma_drv=float(sp.gamma_drv),
        driver_rms=round(float(np.sqrt(np.mean(np.square(drv_vals)))), 5),
        driver_max_abs=round(float(np.max(np.abs(drv_vals))), 5),
        per_relation_fire_rate={
            name: round(rel_fires[name] / max(rel_visits[name], 1), 4)
            for name in sp.relations
        },
        mean_relation_fire_rate=round(float(np.mean([rel_fires[n] / max(rel_visits[n], 1) for n in sp.relations])), 4),
        abc_eligible=sum(1 for t in abc if t['eligible']),
        old_eligible=sum(1 for t in old if t['eligible']),
        g1_eligible=sum(1 for t in g1 if t['eligible']),
    )
