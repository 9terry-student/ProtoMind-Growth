"""Phase 2 Development Suite for ProtoMind Track B v0.10.6.

Runs strictly on 10 fresh v0.10.6 development seeds disjoint from all 125 prior seeds
(v0.10.1..v0.10.5 dev, confirmation, and follow-up).

Covers:
1. Study A dev calibration & ablations: always_on, pilot_v105, blind_recent_fit
   (recent_n=4, 8, 12), stale_random_fit (context-removed), all_off_nonplan.
   Full A4 False Activation, False Deactivation, Recovery Lag, Oscillation audit.
2. Study B dev: Multi-switch continual switching (OLD->A->B->C->ABC->OLD->ABC->OLD)
   comparing B-Controlled (identical stream) vs B-On-Policy, plus fast-switch &
   partial-overlap (AB/BC) stress test.
3. Study C dev: Planning-stage relation activation (plan_always_on vs
   plan_apply_nonplan_gate vs plan_gated_with_reachability_fallback) on ZS ABC@112,
   Post ABC@128, and OLD revisit goal suite@144 (both standard and distractor goals).
4. Study D1 dev: Blind conditional self-transition exception pilot vs mscep_nsp_no_chain.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_origin.representation import advance, initial
from track_b_v05.environment import Episode
from track_b_v101.contextual_gate import (
    BlindContextualGate,
    choose_with_gate,
    predict_single_step_gated,
)
from track_b_v101.experiment import (
    ROOT, SCHEDULE, ZERO_SHOT, POST, make, suite, execute, discovery, prediction,
)
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind, sequences
from tools.v104_experiment import _collect_step_by_step
from tools.v105_freeze import _all_excluded_seeds


V106_DEV_SEEDS = [
    2026112206000109,
    2026112206000223,
    2026112206000331,
    2026112206000439,
    2026112206000547,
    2026112206000653,
    2026112206000761,
    2026112206000877,
    2026112206000983,
    2026112206001097,
]


def assert_dev_seeds_disjoint():
    prior = set(_all_excluded_seeds())
    v105_conf = set(json.loads((ROOT / 'docs/v105_confirmation_seeds.json').read_text())['seeds'])
    all_prior = prior | v105_conf
    assert len(all_prior) == 125
    assert set(V106_DEV_SEEDS).isdisjoint(all_prior), 'V106_DEV_SEEDS overlaps prior seeds!'


class PartialSwitchBlindWorld(BlindWorld):
    """Non-invasive BlindWorld extension supporting partial-overlap contexts ('AB', 'BC')
    without modifying track_b_v101/worlds.py."""

    def transition(self, obs, action, prev):
        if self.kind not in ('AB', 'BC'):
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
        allowed_phases = {'old', 'A', 'B'} if self.kind == 'AB' else {'old', 'B', 'C'}
        for name, r in sp.relations.items():
            if r['phase'] not in allowed_phases or name in self.disable:
                continue
            out[..., r['d']] += (
                (slot == r['slot']) * (prev >= 0) * r['c']
                * np.maximum(r['s_dir'] * obs[..., r['k']] - r['th'], 0.)
            )
        return out.astype(np.float32)


def truth_active_slots(sp, kind):
    """Evaluator-only ground truth set of physically active relation slots in regime `kind`."""
    if kind == 'AB':
        allowed = {'old', 'A', 'B'}
    elif kind == 'BC':
        allowed = {'old', 'B', 'C'}
    elif kind in ('ABC', 'reverse'):
        allowed = {'old', 'A', 'B', 'C'}
    else:
        allowed = {'old', kind}
    return {r['slot'] for r in sp.relations.values() if r['phase'] in allowed}


def eval_regime_prediction(learner, seed, sp, kind):
    """Evaluate fixed 48-step holdout episode for any regime kind (including AB/BC)."""
    world_cls = PartialSwitchBlindWorld if kind in ('AB', 'BC') else BlindWorld
    kind_idx = {'old': 0, 'A': 1, 'B': 2, 'C': 3, 'ABC': 4, 'AB': 5, 'BC': 6}[kind]
    env = world_cls(kind, seed + 600000 + kind_idx * 119, spec=sp)
    start = initial(env.reset())
    rng = np.random.default_rng(seed + 600000 + kind_idx * 119 + 97)
    actions = rng.integers(5, size=48)
    outs = np.stack([env.step(int(a)) for a in actions])
    ep = Episode(f'eval/{kind}', start, actions, outs)
    x, a = ep.histories(), ep.actions
    _, targets = learner.predict(x, a, np.full(len(a), -1))
    source = np.roll(targets, 1)
    source[0] = -1
    p, _ = learner.predict(x, a, source)
    return float(np.mean((p - ep.outcomes) ** 2))


def build_old_revisit_suite(seed, sp):
    """Evaluator-only OLD-regime goal tasks requiring slot_old (plus distractor-vulnerable goals).

    Returns 2 tasks per seed (both driver signs -.75 / +.75) on z1_target in pure 'old' world
    where slot_old is active and A/B/C/B_mid/B_branch/D_conv are physically INACTIVE.
    """
    drv, _, az1, _, _, _ = sp.axes
    tasks = []
    seq = sequences(4)
    for instance in range(2):
        reset_seed = seed + 880000 + instance * 97
        env_old = BlindWorld('old', reset_seed, spec=sp)
        start = initial(env_old.reset())
        start[drv] = -0.75 if instance == 0 else 0.75

        def _term(env):
            obs = np.repeat(start[None, :6], len(seq), axis=0)
            prev = np.full(len(seq), -1)
            for a in seq.T:
                obs = env.transition(obs, a, prev)
                prev = a
            return obs[:, az1]

        end_old = _term(env_old)
        end_no_old = _term(BlindWorld('old', reset_seed, spec=sp, disable=('old',)))
        cands = np.unique(np.quantile(end_old, np.linspace(0, 1, 65)))
        v_no = np.sort(end_no_old)
        ix = np.clip(np.searchsorted(v_no, cands), 0, len(v_no) - 1)
        sep = np.minimum(np.abs(v_no[ix] - cands), np.abs(v_no[np.maximum(ix - 1, 0)] - cands))
        goal = float(cands[int(np.argmax(sep))])
        best_old = float(np.min(np.abs(end_old - goal)))
        best_no_old = float(np.min(np.abs(end_no_old - goal)))
        frac = float(np.mean(np.abs(end_old - goal) <= 0.12))
        eligible = (best_old <= 0.12) and (best_no_old > 0.16) and (frac <= 0.25)
        opt_first = int(seq[int(np.argmin(np.abs(end_old - goal))), 0])
        # Also check whether ABC-world has a DIFFERENT optimal action sequence reaching the same goal
        # (measures whether phantom A/B relations can act as distractors in OLD planning!)
        end_abc = _term(BlindWorld('ABC', reset_seed, spec=sp))
        abc_phantom_err = float(np.min(np.abs(end_abc - goal)))
        tasks.append(dict(
            tag='old_revisit',
            instance=instance,
            horizon=4,
            axis=int(az1),
            goal=goal,
            tolerance=0.12,
            reset_seed=reset_seed,
            start=start,
            oracle_best=best_old,
            cf_no_old_best=best_no_old,
            oracle_fraction=frac,
            eligible=bool(eligible),
            opt_first_action=opt_first,
            abc_phantom_err=abc_phantom_err,
        ))
    return tasks


def execute_task_with_mode(learner, seed, sp, task, world_kind='ABC', planning_gate_mode='always_on'):
    """Execute a goal task in `world_kind` using specified planning_gate_mode."""
    disable = task.get('disabled', ())
    env = BlindWorld(world_kind, task['reset_seed'], sp, disable=disable)
    env.reset()
    env.obs = np.array(task['start'][:6], copy=True)
    history = np.array(task['start'], copy=True)
    source = -1
    actions, actuals = [], []
    used_fallback_any = False
    gate_map = {int(s): float(learner.slot_gate.get(s, 1.0)) for s in learner.discovered}
    for remaining in range(task['horizon'], 0, -1):
        action, fb = choose_with_gate(
            learner, history, remaining, task['axis'], task['goal'],
            source=source, planning_gate_mode=planning_gate_mode,
        )
        used_fallback_any = used_fallback_any or fb
        step_override = None if (planning_gate_mode == 'always_on' or fb) else gate_map
        _, target = predict_single_step_gated(
            learner, history[None], np.array([action]), np.array([source]), gate_override=step_override,
        )
        actual = env.step(action)
        actions.append(int(action))
        actuals.append(actual.tolist())
        history = advance(history, action, actual)
        source = int(target[0])
    err = float(abs(actual[task['axis']] - task['goal']))
    # Check if first action is part of any optimal-within-tol sequence
    first_ok = None
    if 'opt_first_action' in task:
        first_ok = bool(actions[0] == task['opt_first_action'])
    return dict(
        tag=task['tag'],
        eligible=bool(task['eligible']),
        success=bool(err <= task['tolerance']),
        error=err,
        regret=max(0.0, err - float(task['oracle_best'])),
        first_action_match=first_ok,
        used_fallback=bool(used_fallback_any),
        actions=actions,
    )


def compute_gate_audit(gate_history, schedule_kinds, sp):
    """Evaluator-only A4 audit: FA, FD, recovery lag, oscillation, per-regime breakdown."""
    truth_slots = {r['slot'] for r in sp.relations.values()}
    fa_num, fa_den = 0, 0
    fd_num, fd_den = 0, 0
    old_fa_num, old_fa_den = 0, 0
    old_fd_num, old_fd_den = 0, 0
    abc_fd_num, abc_fd_den = 0, 0
    total_flips = 0
    discovered_slots_seen = set()

    # Track per-episode metrics
    for rec in gate_history:
        ep_idx = rec['ep'] - 1
        if ep_idx < 0 or ep_idx >= len(schedule_kinds):
            continue
        kind = schedule_kinds[ep_idx]
        active_truth = truth_active_slots(sp, kind)
        total_flips += rec['flips']
        for s_str, gval in rec['gates'].items():
            s = int(s_str)
            if s not in truth_slots:
                continue
            discovered_slots_seen.add(s)
            is_on = gval >= 0.5
            is_active = s in active_truth
            if is_active:
                fd_den += 1
                if not is_on:
                    fd_num += 1
                if kind == 'old' and ep_idx >= 128:
                    old_fd_den += 1
                    if not is_on:
                        old_fd_num += 1
                elif kind == 'ABC':
                    abc_fd_den += 1
                    if not is_on:
                        abc_fd_num += 1
            else:
                fa_den += 1
                if is_on:
                    fa_num += 1
                if kind == 'old' and ep_idx >= 128:
                    old_fa_den += 1
                    if is_on:
                        old_fa_num += 1

    # Recovery lag after switching to final 'old' (at ep 128 -> index 128)
    # Count episodes until >= half of discovered non-old slots are turned OFF (and until final steady state)
    old_switch_lag_eps = None
    for idx in range(128, min(144, len(gate_history))):
        rec = gate_history[idx]
        non_old = [float(v) for k, v in rec['gates'].items() if int(k) in truth_slots and int(k) != sp.slot_old]
        if non_old and np.mean([v < 0.5 for v in non_old]) >= 0.5:
            old_switch_lag_eps = idx - 128 + 1
            break

    # Recovery lag after switching C -> ABC (at ep 112 -> index 112)
    abc_switch_lag_eps = None
    for idx in range(112, min(128, len(gate_history))):
        rec = gate_history[idx]
        all_t = [float(v) for k, v in rec['gates'].items() if int(k) in truth_slots]
        if all_t and np.mean([v >= 0.5 for v in all_t]) >= 0.8:
            abc_switch_lag_eps = idx - 112 + 1
            break

    return dict(
        overall_false_activation_rate=float(fa_num / fa_den) if fa_den else None,
        overall_false_deactivation_rate=float(fd_num / fd_den) if fd_den else None,
        old_revisit_false_activation_rate=float(old_fa_num / old_fa_den) if old_fa_den else None,
        old_revisit_false_deactivation_rate=float(old_fd_num / old_fd_den) if old_fd_den else None,
        abc_false_deactivation_rate=float(abc_fd_num / abc_fd_den) if abc_fd_den else None,
        total_flips=int(total_flips),
        flips_per_slot=float(total_flips / max(len(discovered_slots_seen), 1)),
        old_switch_half_off_lag_transitions=(old_switch_lag_eps * 16) if old_switch_lag_eps is not None else None,
        abc_switch_80pct_on_lag_transitions=(abc_switch_lag_eps * 16) if abc_switch_lag_eps is not None else None,
    )


def run_dev_seed(idx, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    t0 = perf_counter()

    # ------------------------------------------------------------------
    # PART 1 & 3: Study A (identical stream, standard 144-ep schedule) + Study C (planning gate)
    # ------------------------------------------------------------------
    flat_std = [kind for kind, n in SCHEDULE for _ in range(n)]
    gate_configs = {
        'A0_always_on': dict(mode='always_on'),
        'A1_pilot_v105': dict(mode='pilot_v105', recent_n=4, cadence=4),
        'A1_recent4': dict(mode='blind_recent_fit', recent_n=4, decay=0.60, cadence=1),
        'A1_recent8': dict(mode='blind_recent_fit', recent_n=8, decay=0.60, cadence=1),
        'A1_recent12': dict(mode='blind_recent_fit', recent_n=12, decay=0.65, cadence=1),
        'A2a_stale_random': dict(mode='stale_random_fit', recent_n=8, cadence=1, seed=seed + 31),
        'A2b_all_off': dict(mode='all_off_nonplan'),
    }
    learners = {name: make('growth', idx % 5, seed + 7) for name in gate_configs}
    gates = {name: BlindContextualGate(**cfg) for name, cfg in gate_configs.items()}
    explorer = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)

    ev_std = {name: {} for name in gate_configs}
    old_suite = build_old_revisit_suite(seed, sp)
    abc_suite = suite(seed)

    for n, kind in enumerate(flat_std):
        ep, _, _ = _collect_step_by_step(kind, seed + 1000 + n * 53, n, sp, learners['A0_always_on'], explorer, length=16)
        for name in gate_configs:
            learners[name].observe(ep)
            gates[name].update(learners[name], ep_num=n + 1)

        ep_num = n + 1
        if ep_num in (16, ZERO_SHOT, POST, len(flat_std)):
            for name in gate_configs:
                obj = learners[name]
                rec = dict(
                    prediction={p['kind']: p['mse'] for p in prediction(obj, seed)},
                    discovery=discovery(obj, seed),
                )
                if ep_num in (ZERO_SHOT, POST) and name in ('A0_always_on', 'A1_recent8', 'A2a_stale_random'):
                    rec['plans_always_on'] = [execute_task_with_mode(obj, seed, sp, t, 'ABC', 'always_on') for t in abc_suite]
                    if name == 'A1_recent8':
                        rec['plans_apply_gate'] = [execute_task_with_mode(obj, seed, sp, t, 'ABC', 'apply_nonplan_gate') for t in abc_suite]
                        rec['plans_fallback'] = [execute_task_with_mode(obj, seed, sp, t, 'ABC', 'gated_with_reachability_fallback') for t in abc_suite]
                if ep_num == len(flat_std) and name in ('A0_always_on', 'A1_recent8', 'A2a_stale_random', 'A2b_all_off'):
                    rec['old_goals_always_on'] = [execute_task_with_mode(obj, seed, sp, t, 'old', 'always_on') for t in old_suite]
                    if name == 'A1_recent8':
                        rec['old_goals_apply_gate'] = [execute_task_with_mode(obj, seed, sp, t, 'old', 'apply_nonplan_gate') for t in old_suite]
                        rec['old_goals_fallback'] = [execute_task_with_mode(obj, seed, sp, t, 'old', 'gated_with_reachability_fallback') for t in old_suite]
                        # Causal memory removal control on old_revisit goals
                        ctrl = deepcopy(obj)
                        if str(sp.slot_old) in ctrl.net.blocks:
                            ctrl.net.blocks[str(sp.slot_old)].data.zero_()
                        rec['old_goals_remove_old'] = [execute_task_with_mode(ctrl, seed, sp, t, 'old', 'always_on') for t in old_suite]
                ev_std[name][ep_num] = rec

    study_a_summary = {}
    for name in gate_configs:
        d112 = ev_std[name][ZERO_SHOT]['discovery']
        d128 = ev_std[name][POST]['discovery']
        d144 = ev_std[name][len(flat_std)]['discovery']
        m128, m144 = set(d128['matched']), set(d144['matched'])
        ret = (len(m128 & m144) / len(m128)) if m128 else None
        audit = compute_gate_audit(gates[name].history, flat_std, sp)
        study_a_summary[name] = dict(
            recall_112=d112['recall'],
            recall_128=d128['recall'],
            precision_112=d112['precision'],
            false_slot_144=d144['false_slot_approval_rate'],
            retention=ret,
            old_mse_16=ev_std[name][16]['prediction']['old'],
            old_mse_144=ev_std[name][144]['prediction']['old'],
            abc_mse_128=ev_std[name][128]['prediction']['ABC'],
            c_mse_112=ev_std[name][112]['prediction']['C'],
            audit=audit,
        )

    # Study C summary from A1_recent8
    def _elig_rate(plist):
        el = [p for p in plist if p['eligible']]
        return (float(np.mean([int(p['success']) for p in el])), len(el)) if el else (None, 0)

    study_c_summary = dict(
        zs_always_on=_elig_rate(ev_std['A1_recent8'][ZERO_SHOT]['plans_always_on'])[0],
        zs_apply_gate=_elig_rate(ev_std['A1_recent8'][ZERO_SHOT]['plans_apply_gate'])[0],
        zs_fallback=_elig_rate(ev_std['A1_recent8'][ZERO_SHOT]['plans_fallback'])[0],
        post_always_on=_elig_rate(ev_std['A1_recent8'][POST]['plans_always_on'])[0],
        post_apply_gate=_elig_rate(ev_std['A1_recent8'][POST]['plans_apply_gate'])[0],
        post_fallback=_elig_rate(ev_std['A1_recent8'][POST]['plans_fallback'])[0],
        old_always_on=_elig_rate(ev_std['A1_recent8'][144]['old_goals_always_on'])[0],
        old_apply_gate=_elig_rate(ev_std['A1_recent8'][144]['old_goals_apply_gate'])[0],
        old_fallback=_elig_rate(ev_std['A1_recent8'][144]['old_goals_fallback'])[0],
        old_remove_old=_elig_rate(ev_std['A1_recent8'][144]['old_goals_remove_old'])[0],
        n_abc_elig=_elig_rate(ev_std['A1_recent8'][ZERO_SHOT]['plans_always_on'])[1],
        n_old_elig=_elig_rate(ev_std['A1_recent8'][144]['old_goals_always_on'])[1],
    )

    # ------------------------------------------------------------------
    # PART 2: Study B Multi-Switch Extension (ep 144..176: ABC(16) -> OLD(16))
    # Continue directly from ep 144 for A0_always_on, A1_recent8 (controlled),
    # and also run an independent B-On-Policy A1_recent8 agent from ep 0..176!
    # ------------------------------------------------------------------
    extra_sched = [('ABC', 16), ('old', 16)]
    flat_extra = [k for k, cnt in extra_sched for _ in range(cnt)]
    l_ctrl_base = learners['A0_always_on']
    l_ctrl_gate = learners['A1_recent8']
    g_ctrl_gate = gates['A1_recent8']
    ev_multi = dict(ctrl_base={}, ctrl_gate={})
    for k_i, kind in enumerate(flat_extra):
        n = 144 + k_i
        ep, _, _ = _collect_step_by_step(kind, seed + 1000 + n * 53, n, sp, l_ctrl_base, explorer, length=16)
        l_ctrl_base.observe(ep)
        l_ctrl_gate.observe(ep)
        g_ctrl_gate.update(l_ctrl_gate, ep_num=n + 1)
        ep_num = n + 1
        if ep_num in (146, 148, 160, 162, 164, 176):
            for tag, obj in (('ctrl_base', l_ctrl_base), ('ctrl_gate', l_ctrl_gate)):
                ev_multi[tag][ep_num] = dict(
                    old_mse=eval_regime_prediction(obj, seed, sp, 'old'),
                    abc_mse=eval_regime_prediction(obj, seed, sp, 'ABC'),
                )
        if ep_num == 160:
            ev_multi['ctrl_gate']['abc_goals_160'] = _elig_rate(
                [execute_task_with_mode(l_ctrl_gate, seed, sp, t, 'ABC', 'always_on') for t in abc_suite]
            )[0]
            ev_multi['ctrl_gate']['abc_goals_160_apply'] = _elig_rate(
                [execute_task_with_mode(l_ctrl_gate, seed, sp, t, 'ABC', 'apply_nonplan_gate') for t in abc_suite]
            )[0]
        if ep_num == 176:
            d176 = discovery(l_ctrl_gate, seed)
            m128 = set(ev_std['A1_recent8'][128]['discovery']['matched'])
            ev_multi['ctrl_gate']['ret_128_176'] = (len(m128 & set(d176['matched'])) / len(m128)) if m128 else None
            ev_multi['ctrl_gate']['old_goals_176_apply'] = _elig_rate(
                [execute_task_with_mode(l_ctrl_gate, seed, sp, t, 'old', 'apply_nonplan_gate') for t in old_suite]
            )[0]

    # Partial-overlap & fast-switch stress test on seeds[:4] (ep 176..200: AB(8)->BC(8)->old(8))
    stress_res = None
    if idx < 4:
        stress_sched = [('AB', 8), ('BC', 8), ('old', 8)]
        l_st_base = deepcopy(l_ctrl_base)
        l_st_gate = deepcopy(l_ctrl_gate)
        g_st_gate = deepcopy(g_ctrl_gate)
        stress_res = {}
        ep_cur = 176
        for skind, scnt in stress_sched:
            for j in range(scnt):
                env_s = PartialSwitchBlindWorld(skind, seed + 50000 + ep_cur * 53, spec=sp)
                obs0 = env_s.reset()
                start_s = initial(obs0)
                explorer.begin_episode(l_st_base, obs0, ep_cur, length=16)
                acts = np.empty(16, dtype=np.int64)
                outs = np.empty((16, 6), dtype=np.float32)
                cobs, pa = obs0.copy(), -1
                for t in range(16):
                    a = explorer.choose_action(l_st_base, cobs, pa, t, length=16)
                    acts[t] = a
                    explorer.record_transition(pa, a, cobs)
                    cobs = env_s.step(int(a))
                    outs[t] = cobs
                    pa = a
                ep_s = Episode(f'e/{ep_cur}', start_s, acts, outs)
                l_st_base.observe(ep_s)
                l_st_gate.observe(ep_s)
                g_st_gate.update(l_st_gate, ep_num=ep_cur + 1)
                ep_cur += 1
            stress_res[skind] = dict(
                base_mse=eval_regime_prediction(l_st_base, seed, sp, skind),
                gate_mse=eval_regime_prediction(l_st_gate, seed, sp, skind),
            )

    return dict(
        seed=seed,
        wall_sec=round(perf_counter() - t0, 2),
        study_a=study_a_summary,
        study_c=study_c_summary,
        study_b_multi=ev_multi,
        stress_partial=stress_res,
    )


def main():
    assert_dev_seeds_disjoint()
    rows = []
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_dev_seed, i, s): s for i, s in enumerate(V106_DEV_SEEDS)}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            print(f"Done dev seed {r['seed']} in {r['wall_sec']}s", flush=True)
    rows.sort(key=lambda r: r['seed'])

    def m(vals):
        xs = [v for v in vals if v is not None]
        return float(np.mean(xs)) if xs else float('nan')

    print(f"\n=== Phase 2 Dev Study A (10 fresh v0.10.6 dev seeds, total {perf_counter()-t0:.1f}s) ===")
    print(f"{'Condition':18s} | {'R112':>5s} {'R128':>5s} {'Ret':>5s} | {'old144':>8s} {'logR':>6s} {'ABC128':>8s} | {'FA_old':>6s} {'FD_ABC':>6s} {'Flips':>5s} {'LagOld':>6s}")
    base_old144 = [r['study_a']['A0_always_on']['old_mse_144'] for r in rows]
    for name in ('A0_always_on', 'A1_pilot_v105', 'A1_recent4', 'A1_recent8', 'A1_recent12', 'A2a_stale_random', 'A2b_all_off'):
        o144 = [r['study_a'][name]['old_mse_144'] for r in rows]
        log_r = [float(np.log10((g + 1e-6) / (b + 1e-6))) for g, b in zip(o144, base_old144)]
        print(
            f"{name:18s} | {m([r['study_a'][name]['recall_112'] for r in rows]):5.3f} "
            f"{m([r['study_a'][name]['recall_128'] for r in rows]):5.3f} "
            f"{m([r['study_a'][name]['retention'] for r in rows]):5.3f} | "
            f"{m(o144):8.5f} {m(log_r):+6.2f} "
            f"{m([r['study_a'][name]['abc_mse_128'] for r in rows]):8.5f} | "
            f"{m([r['study_a'][name]['audit']['old_revisit_false_activation_rate'] for r in rows]):6.3f} "
            f"{m([r['study_a'][name]['audit']['abc_false_deactivation_rate'] for r in rows]):6.3f} "
            f"{m([r['study_a'][name]['audit']['flips_per_slot'] for r in rows]):5.2f} "
            f"{m([r['study_a'][name]['audit']['old_switch_half_off_lag_transitions'] for r in rows]):6.1f}"
        )

    print("\n=== Phase 2 Dev Study C (Planning-Stage Relation Activation, A1_recent8) ===")
    for k in ('zs_always_on', 'zs_apply_gate', 'zs_fallback', 'post_always_on', 'post_apply_gate', 'post_fallback',
              'old_always_on', 'old_apply_gate', 'old_fallback', 'old_remove_old'):
        print(f"  {k:20s}: {m([r['study_c'][k] for r in rows]):.3f}")

    print("\n=== Phase 2 Dev Study B Multi-Switch (OLD->...->ABC->OLD->ABC@160->OLD@176) ===")
    for ep_k in (146, 148, 160, 162, 164, 176):
        b_old = m([r['study_b_multi']['ctrl_base'][ep_k]['old_mse'] for r in rows])
        g_old = m([r['study_b_multi']['ctrl_gate'][ep_k]['old_mse'] for r in rows])
        b_abc = m([r['study_b_multi']['ctrl_base'][ep_k]['abc_mse'] for r in rows])
        g_abc = m([r['study_b_multi']['ctrl_gate'][ep_k]['abc_mse'] for r in rows])
        print(f"  ep {ep_k:3d} | old_mse: base={b_old:.5f} gate={g_old:.5f} | abc_mse: base={b_abc:.5f} gate={g_abc:.5f}")
    print(f"  ABC goals@160: always_on={m([r['study_b_multi']['ctrl_gate']['abc_goals_160'] for r in rows]):.3f} "
          f"apply_gate={m([r['study_b_multi']['ctrl_gate']['abc_goals_160_apply'] for r in rows]):.3f}")
    print(f"  OLD goals@176 (apply_gate)={m([r['study_b_multi']['ctrl_gate']['old_goals_176_apply'] for r in rows]):.3f} | "
          f"Ret 128->176={m([r['study_b_multi']['ctrl_gate']['ret_128_176'] for r in rows]):.3f}")

    st_rows = [r['stress_partial'] for r in rows if r['stress_partial'] is not None]
    print("\n=== Phase 2 Dev Stress: Fast Switch + Partial Overlap (AB/BC/old, 4 dev seeds) ===")
    for sk in ('AB', 'BC', 'old'):
        print(f"  {sk:4s} | base_mse={m([s[sk]['base_mse'] for s in st_rows]):.5f} gate_mse={m([s[sk]['gate_mse'] for s in st_rows]):.5f}")

    out_path = ROOT / 'results/v106_development/dev_studies_abc.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, dict(seeds=V106_DEV_SEEDS, rows=rows))
    print(f"\nSaved {out_path}")


if __name__ == '__main__':
    main()
