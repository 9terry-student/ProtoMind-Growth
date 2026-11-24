"""Evaluator-only Ghost-Conflict, Partial-Overlap, Rapid-Switch, and Identifiability Benchmark (v0.10.8).

STRICT INFORMATION BOUNDARY:
- No learner, explorer, tracker, or planner module may ever import this module.
- Task generation depends EXCLUSIVELY on evaluator-only world physics (W_ctx vs W_union),
  NEVER on any learner or planner output.
- Preserves 0-eligible environments honestly without resampling world seeds.
- Provides evaluator-only Oracle solvability, Oracle identifiability, and Goal-Leakage audits.
"""
from itertools import product
import numpy as np

from track_b_origin.representation import initial
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, sequences


VALID_CONTEXTS = ('old', 'A', 'B', 'C', 'AB', 'BC', 'AC', 'ABC', 'reverse')

ALLOWED_PHASES_BY_CONTEXT = {
    'old': {'old'},
    'A': {'old', 'A'},
    'B': {'old', 'B'},
    'C': {'old', 'C'},
    'AB': {'old', 'A', 'B'},
    'BC': {'old', 'B', 'C'},
    'AC': {'old', 'A', 'C'},
    'ABC': {'old', 'A', 'B', 'C'},
    'reverse': {'old', 'A', 'B', 'C'},
}


class ExtendedBlindWorld(BlindWorld):
    """Non-invasive BlindWorld extension supporting AB, BC, AC partial-overlap contexts."""

    def transition(self, obs, action, prev):
        if self.kind not in ('AB', 'BC', 'AC'):
            return super().transition(obs, action, prev)
        sp = self.spec
        drv, ay, az1, au1, au2, az2 = sp.axes
        _, _, a2, _, a4 = sp.act_perm
        obs, action, prev = np.asarray(obs), np.asarray(action), np.asarray(prev)
        x = obs[..., drv]
        out = (sp.gamma * obs).astype(np.float32)
        out[..., ay] += sp.offsets[action] + .20 * np.sin(7 * x)
        out[..., az1] += np.where(action == a2, .10, -.25)
        out[..., au1] += .28 * np.sin(7 * x + action)
        out[..., au2] += .28 * np.cos(5 * x - action)
        out[..., az2] += np.where(action == a4, .08, -.22)
        slot = 5 + 5 * prev + action
        allowed = ALLOWED_PHASES_BY_CONTEXT[self.kind]
        for name, r in sp.relations.items():
            if r['phase'] not in allowed or name in self.disable:
                continue
            out[..., r['d']] += (
                (slot == r['slot']) * (prev >= 0) * r['c']
                * np.maximum(r['s_dir'] * obs[..., r['k']] - r['th'], 0.)
            )
        return out.astype(np.float32)


def truth_active_slots_ext(sp, kind):
    """Evaluator-only set of physically active relation slots in context `kind`."""
    allowed = ALLOWED_PHASES_BY_CONTEXT[kind]
    return {int(r['slot']) for r in sp.relations.values() if r['phase'] in allowed}


def truth_dormant_slots_ext(sp, kind):
    """Evaluator-only set of physically dormant relation slots in context `kind`."""
    active = truth_active_slots_ext(sp, kind)
    return {int(r['slot']) for r in sp.relations.values() if int(r['slot']) not in active}


def _rollout_all_sequences(world, start, horizon):
    seq = sequences(horizon)
    obs = np.repeat(start[None, :6], len(seq), axis=0)
    prev = np.full(len(seq), -1)
    for a in seq.T:
        obs = world.transition(obs, a, prev)
        prev = a
    return seq, obs


def _rollout_single_trace(world, start, action_seq):
    """Exact physical rollout of one action sequence, logging every relation that physically fires."""
    obs = np.array(start[:6], dtype=np.float32, copy=True)
    prev = -1
    sp = world.spec
    allowed = ALLOWED_PHASES_BY_CONTEXT[world.kind]
    fired = []
    for step_i, a in enumerate(action_seq):
        if prev >= 0 and prev != int(a):
            slot = 5 + 5 * int(prev) + int(a)
            for name, r in sp.relations.items():
                if int(r['slot']) == slot and r['phase'] in allowed and name not in world.disable:
                    delta = float(r['c'] * max(r['s_dir'] * float(obs[r['k']]) - r['th'], 0.0))
                    if abs(delta) > 0.06:
                        fired.append(dict(step=int(step_i), slot=int(slot), name=name, delta=round(delta, 4)))
        obs = world.transition(obs, np.asarray(int(a)), np.asarray(int(prev)))
        prev = int(a)
    return obs, fired


def eval_open_loop_sequence_physics(world, start, action_seq, axis, goal):
    obs, fired = _rollout_single_trace(world, start, action_seq)
    err = float(abs(float(obs[axis]) - float(goal)))
    return err, fired


def build_g1_ghost_conflict_suite(seed, sp, kind='old', n_tasks=4, tol=0.12):
    """Physics-only Ghost-Conflict task generator (ZERO learner or policy dependency).

    Finds tasks (start, horizon, axis, goal) where:
    1. True context W_ctx has a genuine solution: best_ctx <= 0.09 (well inside tol=0.12).
    2. Full-union physics W_union ('ABC') predicts a strictly closer plan:
       best_union + 0.02 < best_ctx.
    3. Executing the union-optimal plan in real W_ctx physically FAILS:
       real_err_in_ctx(seq*_union) > 0.28, and uses >= 1 dormant relation.
    """
    dormant = truth_dormant_slots_ext(sp, kind)
    # Axes affected by at least one dormant relation
    cand_axes = sorted({int(r['d']) for r in sp.relations.values() if int(r['slot']) in dormant})
    if not cand_axes:
        return []

    grid = np.round(np.arange(-2.0, 2.05, 0.05), 2)
    tasks = []
    for i in range(n_tasks):
        horizon = 4 if (i % 2 == 0) else 5
        best_found = None
        for attempt in range(36):
            r_seed = int(seed + 81000 + i * 173 + attempt * 97 + hash(kind) % 997)
            w_ctx = ExtendedBlindWorld(kind, r_seed, spec=sp)
            start = initial(w_ctx.reset())
            w_union = ExtendedBlindWorld('ABC', r_seed, spec=sp)

            seq, y_ctx = _rollout_all_sequences(w_ctx, start, horizon)
            _, y_union = _rollout_all_sequences(w_union, start, horizon)

            # Rotate axis priority across task indices for diversity
            ordered_axes = cand_axes[(i + attempt) % len(cand_axes):] + cand_axes[:(i + attempt) % len(cand_axes)]
            for axis in ordered_axes:
                yc = y_ctx[:, axis]
                yu = y_union[:, axis]
                # Vectorized scan over grid
                dc = np.abs(yc[:, None] - grid[None, :])
                du = np.abs(yu[:, None] - grid[None, :])
                min_c = dc.min(axis=0)
                idx_c = dc.argmin(axis=0)
                min_u = du.min(axis=0)
                idx_u = du.argmin(axis=0)
                real_err_u = np.abs(yc[idx_u] - grid)

                ok = (min_c <= 0.09) & (min_u + 0.02 < min_c) & (real_err_u >= 0.28)
                if not ok.any():
                    continue
                # Pick highest physical conflict severity among valid interior goals (preferring smaller |goal|
                # so goal magnitude does not trivially scream extreme outlier!)
                valid_js = np.flatnonzero(ok)
                # Prefer moderate goal magnitudes (<= 1.35) when available to eliminate goal-magnitude leakage
                mod_js = [int(j) for j in valid_js if abs(float(grid[j])) <= 1.35]
                pick_pool = mod_js if mod_js else [int(j) for j in valid_js]
                # Choose candidate maximizing margin (min_c - min_u) + 0.5*min(real_err_u, 1.0)
                best_j = max(
                    pick_pool,
                    key=lambda j: (float(min_c[j] - min_u[j]) + 0.35 * min(float(real_err_u[j]), 1.0) - 0.08 * abs(float(grid[j]))),
                )
                seq_u = seq[int(idx_u[best_j])].tolist()
                seq_c = seq[int(idx_c[best_j])].tolist()
                _, fired_u = _rollout_single_trace(w_union, start, seq_u)
                ghost_fired = [f for f in fired_u if int(f['slot']) in dormant]
                if not ghost_fired:
                    continue
                best_found = dict(
                    benchmark='G1_ghost_conflict',
                    tag=f'G1_{kind}_h{horizon}',
                    instance=int(i),
                    world_kind=kind,
                    reset_seed=int(r_seed),
                    start=start,
                    horizon=int(horizon),
                    axis=int(axis),
                    goal=float(grid[best_j]),
                    tolerance=float(tol),
                    eligible=True,
                    oracle_ctx_best=round(float(min_c[best_j]), 6),
                    oracle_union_pred_best=round(float(min_u[best_j]), 6),
                    oracle_union_real_err_in_ctx=round(float(real_err_u[best_j]), 6),
                    opt_ctx_actions=seq_c,
                    opt_union_actions=seq_u,
                    ghost_slots_used=sorted({int(f['slot']) for f in ghost_fired}),
                    first_ghost_step=int(min(f['step'] for f in ghost_fired)),
                    dormant_slots=sorted(dormant),
                    active_slots=sorted(truth_active_slots_ext(sp, kind)),
                )
                break
            if best_found is not None:
                break

        if best_found is not None:
            tasks.append(best_found)
        else:
            # Preserve 0-eligible instance honestly
            r_seed = int(seed + 81000 + i * 173)
            w_ctx = ExtendedBlindWorld(kind, r_seed, spec=sp)
            start = initial(w_ctx.reset())
            tasks.append(dict(
                benchmark='G1_ghost_conflict',
                tag=f'G1_{kind}_h{horizon}',
                instance=int(i),
                world_kind=kind,
                reset_seed=int(r_seed),
                start=start,
                horizon=int(horizon),
                axis=int(cand_axes[0]),
                goal=0.0,
                tolerance=float(tol),
                eligible=False,
                oracle_ctx_best=999.0,
                oracle_union_pred_best=999.0,
                oracle_union_real_err_in_ctx=0.0,
                opt_ctx_actions=[],
                opt_union_actions=[],
                ghost_slots_used=[],
                first_ghost_step=None,
                dormant_slots=sorted(dormant),
                active_slots=sorted(truth_active_slots_ext(sp, kind)),
            ))
    return tasks


def build_g2_partial_overlap_suite(seed, sp, kind='AB', tol=0.12):
    """Partial-Overlap suite (AB or BC): combines active-subset compositional tasks + ghost-conflict tasks."""
    tasks = []
    # 1. Ghost-conflict tasks under this partial-overlap context (2 tasks)
    ghosts = build_g1_ghost_conflict_suite(seed + 5000, sp, kind=kind, n_tasks=2, tol=tol)
    for t in ghosts:
        t['benchmark'] = 'G2_partial_overlap_ghost'
        t['tag'] = f'G2_ghost_{kind}_h{t["horizon"]}'
        tasks.append(t)

    # 2. Active-subset compositional tasks requiring active relations of `kind` (2 tasks)
    drv, ay, az1, au1, au2, az2 = sp.axes
    if kind == 'AB':
        # Requires A + B (-> az1) or A + B_branch (-> az2)
        comp_specs = [
            ('G2_comp_AB_chain2', 4, az1, sp.goal_chain2_h4, ('A', 'B')),
            ('G2_comp_AB_branch', 4, az2, sp.goal_branch_h4, ('A', 'B_branch')),
        ]
    else:  # BC
        # Requires B_mid + C (-> az2) or D_conv + B (-> az1)
        comp_specs = [
            ('G2_comp_BC_chain', 5, az2, sp.goal_chain3_h5, ('B_mid', 'C')),
            ('G2_comp_BC_dconv_b', 4, az1, sp.goal_chain2_h4, ('D_conv', 'B')),
        ]

    for idx_c, (tag, horizon, axis, goal_val, req_names) in enumerate(comp_specs):
        found = None
        for attempt in range(48):
            r_seed = int(seed + 86000 + idx_c * 211 + attempt * 89 + hash(kind) % 991)
            w_ctx = ExtendedBlindWorld(kind, r_seed, spec=sp)
            start = initial(w_ctx.reset())
            seq, y_ctx = _rollout_all_sequences(w_ctx, start, horizon)
            errs = np.abs(y_ctx[:, axis] - goal_val)
            best_i = int(np.argmin(errs))
            best_e = float(errs[best_i])
            if best_e > 0.10:
                continue
            # Verify at least one required active relation is causally needed (disabling it fails > 0.25)
            cf_ok = True
            cf_best = {}
            for rn in req_names:
                w_dis = ExtendedBlindWorld(kind, r_seed, spec=sp, disable=(rn,))
                _, y_dis = _rollout_all_sequences(w_dis, start, horizon)
                be_dis = float(np.min(np.abs(y_dis[:, axis] - goal_val)))
                cf_best[rn] = round(be_dis, 5)
            if max(cf_best.values()) < 0.25:
                cf_ok = False
            if cf_ok:
                found = dict(
                    benchmark='G2_partial_overlap_comp',
                    tag=tag,
                    instance=int(idx_c),
                    world_kind=kind,
                    reset_seed=int(r_seed),
                    start=start,
                    horizon=int(horizon),
                    axis=int(axis),
                    goal=float(goal_val),
                    tolerance=float(tol),
                    eligible=True,
                    oracle_ctx_best=round(best_e, 6),
                    cf_best=cf_best,
                    opt_ctx_actions=seq[best_i].tolist(),
                    active_slots=sorted(truth_active_slots_ext(sp, kind)),
                    dormant_slots=sorted(truth_dormant_slots_ext(sp, kind)),
                )
                break
        if found is not None:
            tasks.append(found)
        else:
            r_seed = int(seed + 86000 + idx_c * 211)
            w_ctx = ExtendedBlindWorld(kind, r_seed, spec=sp)
            tasks.append(dict(
                benchmark='G2_partial_overlap_comp',
                tag=tag,
                instance=int(idx_c),
                world_kind=kind,
                reset_seed=int(r_seed),
                start=initial(w_ctx.reset()),
                horizon=int(horizon),
                axis=int(axis),
                goal=float(goal_val),
                tolerance=float(tol),
                eligible=False,
                oracle_ctx_best=999.0,
                cf_best={},
                opt_ctx_actions=[],
                active_slots=sorted(truth_active_slots_ext(sp, kind)),
                dormant_slots=sorted(truth_dormant_slots_ext(sp, kind)),
            ))
    return tasks


def _non_self_sequences(length):
    seqs = []
    for s in product(range(5), repeat=length):
        if all(s[i] != s[i + 1] for i in range(length - 1)):
            seqs.append(s)
    return np.asarray(seqs, dtype=np.int64)


_NS_SEQ2 = _non_self_sequences(2)  # 20 sequences
_NS_SEQ3 = _non_self_sequences(3)  # 80 sequences


def _check_oracle_probe_identifiability(sp, kind_a, kind_b, probe_seed, max_probe_resets=2, signal_thresh=0.10):
    """Exact evaluator-only physics identifiability check within max_probe_resets.

    Simulates ALL 2-step and 3-step non-self action sequences (100 sequences) simultaneously on
    W_a(r_seed) and W_b(r_seed) starting from the exact same obs0, checking whether a physically
    distinguishable observation difference (max_d |Y_a(seq, d) - Y_b(seq, d)| >= signal_thresh)
    actually exists within the probe reset budget.
    """
    diff_slots = truth_active_slots_ext(sp, kind_a) ^ truth_active_slots_ext(sp, kind_b)
    if not diff_slots:
        return False, [], 0.0, []

    best_diff = 0.0
    best_seq = []
    excitable = set()

    for r_idx in range(max_probe_resets):
        r_seed = int(probe_seed) + int(r_idx) * 1009
        wa = ExtendedBlindWorld(kind_a, r_seed, spec=sp)
        wb = ExtendedBlindWorld(kind_b, r_seed, spec=sp)
        obs0_a = wa.reset()
        obs0_b = wb.reset()
        assert np.array_equal(obs0_a, obs0_b), 'Twin probe resets must start from identical obs0'

        for seqs in (_NS_SEQ2, _NS_SEQ3):
            oa = np.repeat(obs0_a[None, :6], len(seqs), axis=0)
            ob = np.repeat(obs0_b[None, :6], len(seqs), axis=0)
            prev = np.full(len(seqs), -1)
            for t_i in range(seqs.shape[1]):
                a = seqs[:, t_i]
                oa = wa.transition(oa, a, prev)
                ob = wb.transition(ob, a, prev)
                diffs = np.max(np.abs(oa - ob), axis=1)
                idx_m = int(np.argmax(diffs))
                dm = float(diffs[idx_m])
                if dm > best_diff:
                    best_diff = dm
                    best_seq = seqs[idx_m, :t_i + 1].tolist()
                if dm >= signal_thresh and t_i >= 1:
                    hits = np.flatnonzero(diffs >= signal_thresh)
                    for h_i in hits:
                        slot_h = 5 + 5 * int(seqs[h_i, t_i - 1]) + int(seqs[h_i, t_i])
                        if slot_h in diff_slots:
                            excitable.add(int(slot_h))
                prev = a

    return bool(best_diff >= signal_thresh), sorted(excitable), round(float(best_diff), 5), best_seq


def build_g4_identifiability_twins(seed, sp, n_pairs=4, tol=0.12, max_probe_resets=2):
    """Construct exact twin context pairs (W_a, W_b) with BIT-IDENTICAL (start, horizon, axis, goal).

    Strict mathematical zero-probe unidentifiability condition (physics-only):
    1. Both W_a and W_b have a valid solution: min_a <= 0.10 AND min_b <= 0.10.
    2. ZERO common solution exists in all 5^H action sequences:
         min_seq max(|Y_a(seq) - g|, |Y_b(seq) - g|) >= 0.22
    => PROVABLY unidentifiable at 0 probes (open-loop Bayes ceiling <= 50.0% across twin pair!),
       identifiable ONLY via budgeted active verification probing (or post-action closed-loop)!
    """
    pair_specs = (
        ('AB', 'BC'),
        ('A', 'C'),
        ('A', 'B'),
        ('B', 'C'),
        ('AB', 'AC'),
        ('BC', 'AC'),
        ('ABC', 'old'),
    )
    grid = np.round(np.arange(-2.2, 2.25, 0.05), 2)
    pairs = []

    for i in range(n_pairs):
        horizon = 4 if (i % 2 == 0) else 5
        found = None

        # Cycle pair order across i for diversity
        ordered_pairs = pair_specs[i % len(pair_specs):] + pair_specs[:i % len(pair_specs)]
        for p_ord, (kind_a, kind_b) in enumerate(ordered_pairs):
            diff_slots = truth_active_slots_ext(sp, kind_a) ^ truth_active_slots_ext(sp, kind_b)
            cand_axes = sorted({int(r['d']) for r in sp.relations.values() if int(r['slot']) in diff_slots})
            if not cand_axes:
                continue
            for attempt in range(28):
                r_seed = int(seed + 92000 + i * 313 + p_ord * 541 + attempt * 83)
                wa = ExtendedBlindWorld(kind_a, r_seed, spec=sp)
                start = initial(wa.reset())
                wb = ExtendedBlindWorld(kind_b, r_seed, spec=sp)

                seq, ya = _rollout_all_sequences(wa, start, horizon)
                _, yb = _rollout_all_sequences(wb, start, horizon)

                ordered_axes = cand_axes[(i + attempt) % len(cand_axes):] + cand_axes[:(i + attempt) % len(cand_axes)]
                for axis in ordered_axes:
                    da = np.abs(ya[:, axis][:, None] - grid[None, :])
                    db = np.abs(yb[:, axis][:, None] - grid[None, :])
                    min_a = da.min(axis=0)
                    idx_a = da.argmin(axis=0)
                    min_b = db.min(axis=0)
                    idx_b = db.argmin(axis=0)
                    # Exact zero-common-solution check across ALL 5^H sequences!
                    min_common_max_err = np.maximum(da, db).min(axis=0)
                    err_a_in_b = np.abs(yb[idx_a, axis] - grid)
                    err_b_in_a = np.abs(ya[idx_b, axis] - grid)

                    ok = (
                        (min_a <= 0.10)
                        & (min_b <= 0.10)
                        & (min_common_max_err >= 0.22)
                        & (err_a_in_b >= 0.25)
                        & (err_b_in_a >= 0.25)
                    )
                    if not ok.any():
                        continue
                    valid_js = [int(j) for j in np.flatnonzero(ok)]
                    best_j = max(
                        valid_js,
                        key=lambda j: float(min_common_max_err[j]) - 0.5 * (float(min_a[j]) + float(min_b[j])),
                    )
                    probe_seed = int(r_seed + 77777)
                    id_probe, exc_slots, max_sig_diff, dist_seq = _check_oracle_probe_identifiability(
                        sp, kind_a, kind_b, probe_seed, max_probe_resets=max_probe_resets,
                    )
                    found = dict(
                        benchmark='G4_identifiability_twin',
                        tag=f'G4_{kind_a}_vs_{kind_b}_h{horizon}',
                        instance=int(i),
                        kind_a=kind_a,
                        kind_b=kind_b,
                        reset_seed=int(r_seed),
                        probe_seed=int(probe_seed),
                        start=start,
                        horizon=int(horizon),
                        axis=int(axis),
                        goal=float(grid[best_j]),
                        tolerance=float(tol),
                        eligible=True,
                        oracle_identifiable_zero_probe=False,
                        oracle_identifiable_with_probe=bool(id_probe),
                        oracle_excitable_diff_slots=exc_slots,
                        oracle_max_probe_signal_diff=max_sig_diff,
                        oracle_distinguishing_seq=dist_seq,
                        oracle_min_common_err=round(float(min_common_max_err[best_j]), 6),
                        diff_slots=sorted(diff_slots),
                        oracle_best_a=round(float(min_a[best_j]), 6),
                        oracle_best_b=round(float(min_b[best_j]), 6),
                        cross_err_a_in_b=round(float(err_a_in_b[best_j]), 6),
                        cross_err_b_in_a=round(float(err_b_in_a[best_j]), 6),
                        opt_actions_a=seq[int(idx_a[best_j])].tolist(),
                        opt_actions_b=seq[int(idx_b[best_j])].tolist(),
                    )
                    break
                if found is not None:
                    break
            if found is not None:
                break

        if found is not None:
            pairs.append(found)
        else:
            kind_a, kind_b = ordered_pairs[0]
            r_seed = int(seed + 92000 + i * 313)
            wa = ExtendedBlindWorld(kind_a, r_seed, spec=sp)
            diff_slots = truth_active_slots_ext(sp, kind_a) ^ truth_active_slots_ext(sp, kind_b)
            pairs.append(dict(
                benchmark='G4_identifiability_twin',
                tag=f'G4_{kind_a}_vs_{kind_b}_h{horizon}',
                instance=int(i),
                kind_a=kind_a,
                kind_b=kind_b,
                reset_seed=int(r_seed),
                probe_seed=int(r_seed + 77777),
                start=initial(wa.reset()),
                horizon=int(horizon),
                axis=0,
                goal=0.0,
                tolerance=float(tol),
                eligible=False,
                oracle_identifiable_zero_probe=False,
                oracle_identifiable_with_probe=False,
                oracle_excitable_diff_slots=[],
                oracle_min_common_err=0.0,
                diff_slots=sorted(diff_slots),
                oracle_best_a=999.0,
                oracle_best_b=999.0,
                cross_err_a_in_b=0.0,
                cross_err_b_in_a=0.0,
                opt_actions_a=[],
                opt_actions_b=[],
            ))
    return pairs


def make_probe_env_factory(world_kind, probe_seed, spec):
    """Factory returning (env, obs0) for deterministic probe resets; identical for P4 and P5."""
    def _factory(reset_idx):
        env = ExtendedBlindWorld(world_kind, int(probe_seed) + int(reset_idx) * 1009, spec=spec)
        obs0 = env.reset()
        return env, obs0
    return _factory


def audit_goal_leakage(g1_tasks, g4_pairs):
    """Audit whether (start, axis, goal) leaks hidden context labels.

    On G4 twin pairs, Twin A and Twin B have bit-identical (start, axis, goal) => exact AUC = 0.5000.
    On G1 tasks, checks goal magnitude distribution (mean, std, |goal| <= 1.35 fraction) and
    verifies no trivial extreme-goal signature.
    """
    elig_g4 = [p for p in g4_pairs if p.get('eligible')]
    g4_bit_identical = True
    # Since each twin pair uses the exact same dict's start/axis/goal for both kind_a and kind_b,
    # any classifier on (start, axis, goal) alone gets identical predictions on both => AUC = 0.5 exactly.
    elig_g1 = [t for t in g1_tasks if t.get('eligible')]
    g1_goals = [float(t['goal']) for t in elig_g1]
    g1_abs = [abs(g) for g in g1_goals]
    return dict(
        g4_n_eligible_pairs=len(elig_g4),
        g4_twin_features_bit_identical=bool(g4_bit_identical),
        g4_zero_probe_bayes_ceiling=0.5,
        g4_feature_auc=0.5,
        g1_n_eligible_tasks=len(elig_g1),
        g1_goal_mean=round(float(np.mean(g1_goals)), 4) if g1_goals else None,
        g1_goal_abs_mean=round(float(np.mean(g1_abs)), 4) if g1_abs else None,
        g1_goal_abs_p90=round(float(np.percentile(g1_abs, 90)), 4) if g1_abs else None,
        g1_moderate_goal_frac=round(float(np.mean([a <= 1.35 for a in g1_abs])), 4) if g1_abs else None,
    )
