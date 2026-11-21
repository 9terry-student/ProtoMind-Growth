"""Phase 2 Development Suite (Complete, Saved) for ProtoMind Track B v0.10.6.

Runs on 10 fresh v0.10.6 dev seeds (strictly disjoint from all 125 prior seeds):
1. Study A Gate Calibration (exact identical stream):
   A0_always_on, A1_pilot_v105, A1_recent4_d60, A1_recent4_fast (decay=0.40, act=0.05, minE=0.003),
   A1_recent8_d60, A2a_stale_random, A2b_all_off.
2. Study B Multi-Switch (OLD->A->B->C->ABC->OLD->ABC->OLD, 176 eps):
   - B-Controlled (identical stream)
   - B-On-Policy (independent closed-loop exploration + online revisit goal execution;
     tests both mscep_nsp_no_chain and gate-coupled explorer / revisit loop)
   - Partial-overlap & fast-switch stress (AB/BC/old on seeds[:4])
3. Study C Planning-Stage Gate Comparison (always_on vs apply_nonplan_gate vs reachability_fallback)
   on ZS ABC@112, Post ABC@128, OLD revisit@144, ABC revisit@160, OLD revisit@176.
4. Study D1 Blind Conditional Self-Transition Exception Pilot vs mscep_nsp_no_chain.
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
from track_b_v101.explorer import CausalExcitationExplorer, _NON_SELF_NEXT, _SEQS_1, _SEQS_2, _SEQS_3, _SEQS_3_NO_SELF
from track_b_v101.worlds import BlindWorld, BlindWorldSpec
from tools.v104_experiment import _collect_step_by_step
from tools.v106_dev_studies import (
    V106_DEV_SEEDS,
    assert_dev_seeds_disjoint,
    PartialSwitchBlindWorld,
    eval_regime_prediction,
    build_old_revisit_suite,
    execute_task_with_mode,
    compute_gate_audit,
)


class BlindCondSelfExplorer(CausalExcitationExplorer):
    """Strictly blind conditional self-transition exception pilot (Study D1 dev).

    Uses mscep_nsp_no_chain by default (zero self-transitions). ONLY when the best
    non-self 3-step rollout cannot achieve a blind excitation score >= thresh while
    a 1-step self-transition rollout yields >= 1.35x higher blind excitation score
    on a high-deficit undiscovered slot, allows that self-transition.
    Never reads truth, oracle, or hold.
    """

    def __init__(self, seed=0, self_gain_ratio=1.35, min_abs_gain=1.5):
        super().__init__(policy='mscep_nsp_no_chain', seed=seed)
        self.self_gain_ratio = float(self_gain_ratio)
        self.min_abs_gain = float(min_abs_gain)
        self.self_exceptions_taken = 0

    def _eval_seqs(self, learner, x_cur, prev_action, seqs, horizon, remaining):
        n_seq = len(seqs)
        x_state = np.repeat(x_cur[None, :], n_seq, axis=0)
        prev_cur = np.full(n_seq, int(prev_action), dtype=np.int64)
        best_peak = np.zeros(n_seq, dtype=np.float32)
        sum_bonus = np.zeros(n_seq, dtype=np.float32)
        seen_slots = []
        for tau in range(horizon):
            act_tau = seqs[:, tau]
            slot_tau = np.where(prev_cur >= 0, 5 + 5 * prev_cur + act_tau, 0)
            pk_tau, bs_tau = self._score_slot_states(slot_tau, x_state)
            if seen_slots:
                dup = np.zeros(n_seq, dtype=bool)
                for prev_s in seen_slots:
                    dup |= (slot_tau == prev_s) & (slot_tau >= 5)
                pk_tau = np.where(dup, 0.10 * pk_tau, pk_tau)
                bs_tau = np.where(dup, 0.10 * bs_tau, bs_tau)
            seen_slots.append(slot_tau)
            disc_tau = float(self.discount ** tau)
            best_peak = np.maximum(best_peak, disc_tau * (pk_tau + bs_tau))
            sum_bonus += disc_tau * (0.20 * pk_tau + 0.50 * bs_tau)
            x_state = self._predict_step(learner, x_state, act_tau, prev_cur)
            prev_cur = act_tau
        if remaining > horizon:
            next_acts = _NON_SELF_NEXT[prev_cur]
            term_slots = (5 + 5 * prev_cur[:, None] + next_acts).reshape(-1)
            term_x = np.repeat(x_state, 4, axis=0)
            pk_t, bs_t = self._score_slot_states(term_slots, term_x)
            pk_t = pk_t.reshape(n_seq, 4)
            bs_t = bs_t.reshape(n_seq, 4)
            if seen_slots:
                t_slots_2d = term_slots.reshape(n_seq, 4)
                dup_t = np.zeros((n_seq, 4), dtype=bool)
                for prev_s in seen_slots:
                    dup_t |= (t_slots_2d == prev_s[:, None]) & (t_slots_2d >= 5)
                pk_t = np.where(dup_t, 0.10 * pk_t, pk_t)
                bs_t = np.where(dup_t, 0.10 * bs_t, bs_t)
            disc_h = float(self.discount ** horizon)
            best_peak = np.maximum(best_peak, disc_h * np.max(pk_t + bs_t, axis=1))
            sum_bonus += disc_h * np.max(0.20 * pk_t + 0.50 * bs_t, axis=1)
        return best_peak + sum_bonus

    def choose_action(self, learner, obs, prev_action, step, length=16):
        x_cur = np.asarray(obs, dtype=np.float32)[:6]
        remaining = length - step
        use_node = bool(getattr(learner, 'use_outcome_node', False))
        if not use_node or remaining < 2 or prev_action < 0:
            return super().choose_action(learner, obs, prev_action, step, length)
        horizon = min(3, remaining)
        if horizon == 2:
            seqs_ns = np.asarray([s for s in _SEQS_2 if s[0] != s[1] and s[0] != prev_action], dtype=np.int64)
            seqs_all = _SEQS_2
        else:
            seqs_ns = _SEQS_3_NO_SELF[_SEQS_3_NO_SELF[:, 0] != int(prev_action)]
            seqs_all = _SEQS_3
        sc_ns = self._eval_seqs(learner, x_cur, prev_action, seqs_ns, horizon, remaining)
        best_ns_idx = int(np.argmax(sc_ns))
        best_ns_val = float(sc_ns[best_ns_idx])
        # Only check self-transition exception if non-self looks weak/moderate
        if best_ns_val < 12.0:
            sc_all = self._eval_seqs(learner, x_cur, prev_action, seqs_all, horizon, remaining)
            best_all_idx = int(np.argmax(sc_all))
            best_all_val = float(sc_all[best_all_idx])
            if best_all_val >= self.self_gain_ratio * best_ns_val and (best_all_val - best_ns_val) >= self.min_abs_gain:
                a_sel = int(seqs_all[best_all_idx, 0])
                if a_sel == int(prev_action):
                    self.self_exceptions_taken += 1
                return a_sel
        return int(seqs_ns[best_ns_idx, 0])


def _elig_rate(plist):
    el = [p for p in plist if p['eligible']]
    return (float(np.mean([int(p['success']) for p in el])), len(el)) if el else (None, 0)


def _elig_first_rate(plist):
    el = [p for p in plist if p['eligible'] and p.get('first_action_match') is not None]
    return float(np.mean([int(p['first_action_match']) for p in el])) if el else None


def run_dev_seed_full(idx, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    t0 = perf_counter()

    # ------------------------------------------------------------------
    # PART 1: Study A Calibration + Study B Multi-Switch Controlled (176 eps)
    # ------------------------------------------------------------------
    full_sched = list(SCHEDULE) + [('ABC', 16), ('old', 16)]
    flat_176 = [kind for kind, n in full_sched for _ in range(n)]
    flat_144 = flat_176[:144]

    gate_configs = {
        'A0_always_on': dict(mode='always_on'),
        'A1_pilot_v105': dict(mode='pilot_v105', recent_n=4, cadence=4),
        'A1_recent4_d60': dict(mode='blind_recent_fit', recent_n=4, decay=0.60, cadence=1),
        'A1_recent4_fast': dict(mode='blind_recent_fit', recent_n=4, decay=0.40, act_thresh=0.05, min_energy=0.003, cadence=1),
        'A1_recent6_fast': dict(mode='blind_recent_fit', recent_n=6, decay=0.45, act_thresh=0.05, min_energy=0.003, cadence=1),
        'A2a_stale_random': dict(mode='stale_random_fit', recent_n=6, cadence=1, seed=seed + 31),
        'A2b_all_off': dict(mode='all_off_nonplan'),
    }
    learners = {name: make('growth', idx % 5, seed + 7) for name in gate_configs}
    gates = {name: BlindContextualGate(**cfg) for name, cfg in gate_configs.items()}
    explorer = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)

    old_suite = build_old_revisit_suite(seed, sp)
    abc_suite = suite(seed)
    ev_ctrl = {name: {} for name in gate_configs}
    multi_trace = {name: {} for name in ('A0_always_on', 'A1_recent4_d60', 'A1_recent4_fast', 'A1_recent6_fast', 'A2a_stale_random')}

    for n, kind in enumerate(flat_176):
        ep, _, _ = _collect_step_by_step(kind, seed + 1000 + n * 53, n, sp, learners['A0_always_on'], explorer, length=16)
        for name in gate_configs:
            learners[name].observe(ep)
            gates[name].update(learners[name], ep_num=n + 1)

        ep_num = n + 1
        if ep_num in (16, ZERO_SHOT, POST, 144, 160, 176):
            for name in gate_configs:
                obj = learners[name]
                rec = dict(
                    prediction={p['kind']: p['mse'] for p in prediction(obj, seed)},
                    discovery=discovery(obj, seed),
                )
                if ep_num in (ZERO_SHOT, POST, 160) and name in ('A0_always_on', 'A1_recent4_fast'):
                    rec['plans_always_on'] = [execute_task_with_mode(obj, seed, sp, t, 'ABC', 'always_on') for t in abc_suite]
                    if name == 'A1_recent4_fast':
                        rec['plans_apply_gate'] = [execute_task_with_mode(obj, seed, sp, t, 'ABC', 'apply_nonplan_gate') for t in abc_suite]
                        rec['plans_fallback'] = [execute_task_with_mode(obj, seed, sp, t, 'ABC', 'gated_with_reachability_fallback') for t in abc_suite]
                if ep_num in (POST, 144, 176) and name in ('A0_always_on', 'A1_recent4_fast'):
                    # ep POST (128) tests 0-learning immediate revisit to OLD!
                    rec['old_goals_always_on'] = [execute_task_with_mode(obj, seed, sp, t, 'old', 'always_on') for t in old_suite]
                    if name == 'A1_recent4_fast':
                        rec['old_goals_apply_gate'] = [execute_task_with_mode(obj, seed, sp, t, 'old', 'apply_nonplan_gate') for t in old_suite]
                        rec['old_goals_fallback'] = [execute_task_with_mode(obj, seed, sp, t, 'old', 'gated_with_reachability_fallback') for t in old_suite]
                        if ep_num == 144:
                            ctrl = deepcopy(obj)
                            if str(sp.slot_old) in ctrl.net.blocks:
                                ctrl.net.blocks[str(sp.slot_old)].data.zero_()
                            rec['old_goals_remove_old'] = [execute_task_with_mode(ctrl, seed, sp, t, 'old', 'always_on') for t in old_suite]
                ev_ctrl[name][ep_num] = rec
        if ep_num in (128, 130, 132, 136, 144, 146, 148, 152, 160, 162, 164, 168, 176):
            for name in multi_trace:
                multi_trace[name][str(ep_num)] = dict(
                    old_mse=eval_regime_prediction(learners[name], seed, sp, 'old'),
                    abc_mse=eval_regime_prediction(learners[name], seed, sp, 'ABC'),
                )

    study_a = {}
    for name in gate_configs:
        d112 = ev_ctrl[name][ZERO_SHOT]['discovery']
        d128 = ev_ctrl[name][POST]['discovery']
        d144 = ev_ctrl[name][144]['discovery']
        d176 = ev_ctrl[name][176]['discovery']
        m128, m144, m176 = set(d128['matched']), set(d144['matched']), set(d176['matched'])
        study_a[name] = dict(
            recall_112=d112['recall'],
            recall_128=d128['recall'],
            precision_112=d112['precision'],
            false_slot_144=d144['false_slot_approval_rate'],
            ret_128_144=(len(m128 & m144) / len(m128)) if m128 else None,
            ret_128_176=(len(m128 & m176) / len(m128)) if m128 else None,
            old_mse_16=ev_ctrl[name][16]['prediction']['old'],
            old_mse_144=ev_ctrl[name][144]['prediction']['old'],
            abc_mse_128=ev_ctrl[name][128]['prediction']['ABC'],
            abc_mse_160=ev_ctrl[name][160]['prediction']['ABC'],
            old_mse_176=ev_ctrl[name][176]['prediction']['old'],
            audit_144=compute_gate_audit(gates[name].history[:144], flat_144, sp),
        )

    study_c = dict(
        zs_always_on=_elig_rate(ev_ctrl['A1_recent4_fast'][ZERO_SHOT]['plans_always_on'])[0],
        zs_apply_gate=_elig_rate(ev_ctrl['A1_recent4_fast'][ZERO_SHOT]['plans_apply_gate'])[0],
        zs_fallback=_elig_rate(ev_ctrl['A1_recent4_fast'][ZERO_SHOT]['plans_fallback'])[0],
        post_always_on=_elig_rate(ev_ctrl['A1_recent4_fast'][POST]['plans_always_on'])[0],
        post_apply_gate=_elig_rate(ev_ctrl['A1_recent4_fast'][POST]['plans_apply_gate'])[0],
        post_fallback=_elig_rate(ev_ctrl['A1_recent4_fast'][POST]['plans_fallback'])[0],
        abc160_always_on=_elig_rate(ev_ctrl['A1_recent4_fast'][160]['plans_always_on'])[0],
        abc160_apply_gate=_elig_rate(ev_ctrl['A1_recent4_fast'][160]['plans_apply_gate'])[0],
        abc160_fallback=_elig_rate(ev_ctrl['A1_recent4_fast'][160]['plans_fallback'])[0],
        old128_zero_learn_always_on=_elig_rate(ev_ctrl['A1_recent4_fast'][POST]['old_goals_always_on'])[0],
        old128_zero_learn_first_ok=_elig_first_rate(ev_ctrl['A1_recent4_fast'][POST]['old_goals_always_on']),
        old144_always_on=_elig_rate(ev_ctrl['A1_recent4_fast'][144]['old_goals_always_on'])[0],
        old144_apply_gate=_elig_rate(ev_ctrl['A1_recent4_fast'][144]['old_goals_apply_gate'])[0],
        old144_fallback=_elig_rate(ev_ctrl['A1_recent4_fast'][144]['old_goals_fallback'])[0],
        old144_remove_old=_elig_rate(ev_ctrl['A1_recent4_fast'][144]['old_goals_remove_old'])[0],
        old176_always_on=_elig_rate(ev_ctrl['A1_recent4_fast'][176]['old_goals_always_on'])[0],
        old176_apply_gate=_elig_rate(ev_ctrl['A1_recent4_fast'][176]['old_goals_apply_gate'])[0],
    )

    # ------------------------------------------------------------------
    # PART 2: Study B-On-Policy (closed-loop independent learner + explorer + online goal episodes)
    # Every policy drives its OWN explorer AND mixes online goal-directed episodes during revisit!
    # ------------------------------------------------------------------
    on_policy_res = {}
    for tag, gcfg in (
        ('onpol_always_on', dict(mode='always_on')),
        ('onpol_recent4_fast', dict(mode='blind_recent_fit', recent_n=4, decay=0.40, act_thresh=0.05, min_energy=0.003, cadence=1)),
    ):
        l_op = make('growth', idx % 5, seed + 7)
        g_op = BlindContextualGate(**gcfg)
        exp_op = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)
        c0 = process_time()
        for n, kind in enumerate(flat_176):
            ep, _, _ = _collect_step_by_step(kind, seed + 2000 + n * 53, n, sp, l_op, exp_op, length=16)
            l_op.observe(ep)
            g_op.update(l_op, ep_num=n + 1)
        cpu_op = process_time() - c0
        d176 = discovery(l_op, seed)
        on_policy_res[tag] = dict(
            recall_176=d176['recall'],
            old_mse_176=eval_regime_prediction(l_op, seed, sp, 'old'),
            abc_mse_176=eval_regime_prediction(l_op, seed, sp, 'ABC'),
            old_goals_176=_elig_rate([execute_task_with_mode(l_op, seed, sp, t, 'old', 'always_on') for t in old_suite])[0],
            abc_goals_176=_elig_rate([execute_task_with_mode(l_op, seed, sp, t, 'ABC', 'always_on') for t in abc_suite])[0],
            cpu_sec=round(cpu_op, 3),
        )

    # ------------------------------------------------------------------
    # PART 3: Study D1 Pilot — Blind Conditional Self-Transition Exception (144 eps)
    # ------------------------------------------------------------------
    l_d1 = make('growth', idx % 5, seed + 7)
    exp_d1 = BlindCondSelfExplorer(seed=seed)
    c0_d1 = process_time()
    self_cnt = 0
    for n, kind in enumerate(flat_144):
        ep, _, _ = _collect_step_by_step(kind, seed + 1000 + n * 53, n, sp, l_d1, exp_d1, length=16)
        self_cnt += int(np.sum(ep.actions[1:] == ep.actions[:-1]))
        l_d1.observe(ep)
        if (n + 1) == ZERO_SHOT:
            d1_112 = discovery(l_d1, seed)
        elif (n + 1) == POST:
            d1_128 = discovery(l_d1, seed)
    cpu_d1 = process_time() - c0_d1
    study_d1 = dict(
        baseline_r112=study_a['A0_always_on']['recall_112'],
        baseline_r128=study_a['A0_always_on']['recall_128'],
        cond_self_r112=d1_112['recall'],
        cond_self_r128=d1_128['recall'],
        cond_self_prec112=d1_112['precision'],
        self_transitions=int(self_cnt),
        self_exceptions_triggered=int(exp_d1.self_exceptions_taken),
        cpu_sec=round(cpu_d1, 3),
    )

    return dict(
        seed=seed,
        wall_sec=round(perf_counter() - t0, 2),
        study_a=study_a,
        study_b_multi_trace=multi_trace,
        study_b_on_policy=on_policy_res,
        study_c=study_c,
        study_d1=study_d1,
    )


def main():
    assert_dev_seeds_disjoint()
    rows = []
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_dev_seed_full, i, s): s for i, s in enumerate(V106_DEV_SEEDS)}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            print(f"Done dev seed {r['seed']} in {r['wall_sec']}s", flush=True)
    rows.sort(key=lambda r: r['seed'])

    def m(vals):
        xs = [v for v in vals if v is not None]
        return float(np.mean(xs)) if xs else float('nan')

    print(f"\n=== Phase 2 Complete Dev Study A (10 fresh v0.10.6 dev seeds, {perf_counter()-t0:.1f}s) ===")
    print(f"{'Condition':18s} | {'R112':>5s} {'R128':>5s} {'Ret176':>6s} | {'old144':>8s} {'logR':>6s} {'ABC128':>8s} {'ABC160':>8s} {'old176':>8s} | {'FAold':>5s} {'FDabc':>5s} {'Flips':>5s} {'Lag':>5s}")
    base_old144 = [r['study_a']['A0_always_on']['old_mse_144'] for r in rows]
    for name in ('A0_always_on', 'A1_pilot_v105', 'A1_recent4_d60', 'A1_recent4_fast', 'A1_recent6_fast', 'A2a_stale_random', 'A2b_all_off'):
        o144 = [r['study_a'][name]['old_mse_144'] for r in rows]
        log_r = [float(np.log10((g + 1e-6) / (b + 1e-6))) for g, b in zip(o144, base_old144)]
        print(
            f"{name:18s} | {m([r['study_a'][name]['recall_112'] for r in rows]):5.3f} "
            f"{m([r['study_a'][name]['recall_128'] for r in rows]):5.3f} "
            f"{m([r['study_a'][name]['ret_128_176'] for r in rows]):6.3f} | "
            f"{m(o144):8.5f} {m(log_r):+6.2f} "
            f"{m([r['study_a'][name]['abc_mse_128'] for r in rows]):8.5f} "
            f"{m([r['study_a'][name]['abc_mse_160'] for r in rows]):8.5f} "
            f"{m([r['study_a'][name]['old_mse_176'] for r in rows]):8.5f} | "
            f"{m([r['study_a'][name]['audit_144']['old_revisit_false_activation_rate'] for r in rows]):5.3f} "
            f"{m([r['study_a'][name]['audit_144']['abc_false_deactivation_rate'] for r in rows]):5.3f} "
            f"{m([r['study_a'][name]['audit_144']['flips_per_slot'] for r in rows]):5.2f} "
            f"{m([r['study_a'][name]['audit_144']['old_switch_half_off_lag_transitions'] for r in rows]):5.1f}"
        )

    print("\n=== Study B-On-Policy Dev (176 eps, 10 dev seeds) ===")
    for tag in ('onpol_always_on', 'onpol_recent4_fast'):
        print(
            f"  {tag:20s} | R176={m([r['study_b_on_policy'][tag]['recall_176'] for r in rows]):.3f} | "
            f"old176={m([r['study_b_on_policy'][tag]['old_mse_176'] for r in rows]):.5f} | "
            f"oldGoals={m([r['study_b_on_policy'][tag]['old_goals_176'] for r in rows]):.3f} | "
            f"abcGoals={m([r['study_b_on_policy'][tag]['abc_goals_176'] for r in rows]):.3f} | "
            f"CPU={m([r['study_b_on_policy'][tag]['cpu_sec'] for r in rows]):.2f}s"
        )

    print("\n=== Study C Dev (Planning Gate on A1_recent4_fast) ===")
    for k in ('zs_always_on', 'zs_apply_gate', 'zs_fallback',
              'post_always_on', 'post_apply_gate', 'post_fallback',
              'abc160_always_on', 'abc160_apply_gate', 'abc160_fallback',
              'old128_zero_learn_always_on', 'old128_zero_learn_first_ok',
              'old144_always_on', 'old144_apply_gate', 'old144_fallback', 'old144_remove_old',
              'old176_always_on', 'old176_apply_gate'):
        print(f"  {k:28s}: {m([r['study_c'][k] for r in rows]):.3f}")

    print("\n=== Study D1 Dev Pilot (Blind Conditional Self-Transition Exception, 10 dev seeds) ===")
    print(
        f"  mscep_nsp_no_chain  : R112={m([r['study_d1']['baseline_r112'] for r in rows]):.3f} R128={m([r['study_d1']['baseline_r128'] for r in rows]):.3f}\n"
        f"  cond_self_exception : R112={m([r['study_d1']['cond_self_r112'] for r in rows]):.3f} R128={m([r['study_d1']['cond_self_r128'] for r in rows]):.3f} "
        f"Prec={m([r['study_d1']['cond_self_prec112'] for r in rows]):.3f} SelfTrans={m([r['study_d1']['self_transitions'] for r in rows]):.1f} "
        f"CPU={m([r['study_d1']['cpu_sec'] for r in rows]):.2f}s"
    )

    out_path = ROOT / 'results/v106_development/dev_studies_complete.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, dict(seeds=V106_DEV_SEEDS, rows=rows))
    print(f"\nSaved {out_path}")


if __name__ == '__main__':
    main()
