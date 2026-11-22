"""Phase 2 & 3: Development Mechanism Verification for ProtoMind Track B v0.10.8.

Evaluates all 6 competitive policies (P0..P5) across all 5 environment families
(G0 Preservation, G1 Ghost-Conflict, G2 Partial Overlap, G3 Rapid Context Switch,
G4 Identifiability Twins) plus H5 Memory-vs-Use causal separation and Goal-Leakage audit
on 10 fresh v0.10.8 development seeds (strictly disjoint from all 253 prior seeds).
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
from time import process_time
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v101.context_validity import (
    STATUS_CONFIRMED,
    STATUS_CONTRADICTED,
    STATUS_UNTESTED,
    RelationValidityTracker,
)
from track_b_v101.contextual_gate import BlindContextualGate
from track_b_v101.experiment import ROOT, discovery, make, suite
from track_b_v101.ghost_benchmark import (
    ExtendedBlindWorld,
    audit_goal_leakage,
    build_g1_ghost_conflict_suite,
    build_g2_partial_overlap_suite,
    build_g4_identifiability_twins,
    eval_open_loop_sequence_physics,
    make_probe_env_factory,
    truth_active_slots_ext,
    truth_dormant_slots_ext,
)
from track_b_v101.no_aux_sgd import NoAuxSGDLearner
from track_b_v101.pre_action_planner import (
    V108_PLANNER_POLICIES,
    execute_policy_v108,
)
from track_b_v101.targeted_verifier import TargetedContextVerifier, TargetedVerifierExplorer
from track_b_v101.worlds import BlindWorldSpec
from tools.v105_freeze import _all_excluded_seeds
from tools.v106_dev_studies import (
    V106_DEV_SEEDS,
    build_old_revisit_suite,
    eval_regime_prediction,
)
from tools.v107_dev_suite import V107_DEV_SEEDS, collect_step_by_step_ext
from tools.v107_experiment import _peak_rss_mb_64
from tools.v108_sgd_ablation import PHASE_A_SEEDS


V108_DEV_SEEDS = [2026112208100001 + i for i in range(10)]

# 168-episode schedule: Continual discovery + ABC + old + G3 Rapid Switch (6 eps each)
V108_SCHEDULE_168 = (
    ('old', 16),
    ('A', 32),
    ('B', 32),
    ('C', 32),
    ('ABC', 16),
    ('old', 16),
    ('AB', 6),
    ('BC', 6),
    ('old', 6),
    ('ABC', 6),
)
V108_TOTAL_EPS = sum(c for _, c in V108_SCHEDULE_168)  # 168


def all_prior_excluded_seeds_v108(include_dev=True):
    """Collect every single seed ever used in v0.10.1–v0.10.7 + Phase A (+ optionally v108 dev)."""
    s = set(_all_excluded_seeds())
    s |= set(V106_DEV_SEEDS)
    s |= set(V107_DEV_SEEDS)
    s |= set(PHASE_A_SEEDS)
    for rel in (
        'docs/v105_confirmation_seeds.json',
        'docs/v106_confirmation_seeds.json',
        'docs/v107_confirmation_seeds.json',
    ):
        p = ROOT / rel
        if p.exists():
            data = json.loads(p.read_text(encoding='utf-8'))
            s |= set(int(x) for x in data.get('seeds', []))
    if include_dev:
        s |= set(V108_DEV_SEEDS)
    return sorted(s)


def _eval_validity_accuracy(learner, tracker, sp, kind):
    """Evaluator-only audit of RelationValidityTracker against true active/dormant slots."""
    active_truth = truth_active_slots_ext(sp, kind)
    dormant_truth = truth_dormant_slots_ext(sp, kind)
    tracker.ensure_discovered(learner)
    n_disc = 0
    n_correct_strict = 0
    n_untested = 0
    n_false_active = 0
    n_false_contradicted = 0
    n_dormant_disc = 0
    n_active_disc = 0
    for s in sorted(learner.discovered):
        si = int(s)
        if si not in active_truth and si not in dormant_truth:
            continue
        n_disc += 1
        st = tracker.states[si]['status']
        if st == STATUS_UNTESTED:
            n_untested += 1
        if si in active_truth:
            n_active_disc += 1
            if st == STATUS_CONFIRMED:
                n_correct_strict += 1
            elif st == STATUS_CONTRADICTED:
                n_false_contradicted += 1
        else:
            n_dormant_disc += 1
            if st == STATUS_CONTRADICTED:
                n_correct_strict += 1
            elif st == STATUS_CONFIRMED:
                n_false_active += 1
    return dict(
        n_disc=n_disc,
        validity_strict_acc=round(n_correct_strict / max(n_disc, 1), 4),
        untested_rate=round(n_untested / max(n_disc, 1), 4),
        false_active_rate=round(n_false_active / max(n_dormant_disc, 1), 4) if n_dormant_disc else 0.0,
        false_contradicted_rate=round(n_false_contradicted / max(n_active_disc, 1), 4) if n_active_disc else 0.0,
    )


def _eval_task_with_policy(learner, tracker, sp, task, policy, fresh_context=False,
                           max_probe_steps=0, max_probe_resets=0, probe_seed=0,
                           allow_unreachable_fallback=True):
    world_kind = task['world_kind']
    env = ExtendedBlindWorld(world_kind, task['reset_seed'], spec=sp, disable=task.get('disabled', ()))
    env.reset()
    env.obs = np.array(task['start'][:6], dtype=np.float32, copy=True)

    pfac = None
    if max_probe_steps > 0:
        p_seed = task.get('probe_seed', int(task['reset_seed']) + 77777)
        pfac = make_probe_env_factory(world_kind, p_seed, sp)

    res = execute_policy_v108(
        learner, env, task['start'], task['horizon'], task['axis'], task['goal'],
        policy=policy, tracker=tracker, tolerance=task['tolerance'],
        fresh_context=fresh_context, probe_env_factory=pfac,
        max_probe_steps=max_probe_steps, max_probe_resets=max_probe_resets,
        probe_seed=probe_seed, allow_unreachable_fallback=allow_unreachable_fallback,
    )

    # Evaluator-only Pre-Action Open-Loop physics check on init_plan_seq (BEFORE step 0!)
    w_check = ExtendedBlindWorld(world_kind, task['reset_seed'], spec=sp, disable=task.get('disabled', ()))
    ol_err, _ = eval_open_loop_sequence_physics(w_check, task['start'], res['init_plan_seq'], task['axis'], task['goal'])
    ol_success = bool(ol_err <= task['tolerance'])

    # Check if init_plan_seq actually relied on any physically dormant ghost slot!
    dormant = truth_dormant_slots_ext(sp, world_kind)
    init_ghost_used = any(int(s) in dormant for s in res['init_firing_slots'])
    # Check if ANY executed step fired a dormant slot (according to learner model)
    closed_loop_rescued = bool((not ol_success) and res['success'] and res['slot_refutations'] > 0)
    false_refute_broke = bool(ol_success and (not res['success']) and res['slot_refutations'] > 0)

    res['pre_action_ol_err'] = round(float(ol_err), 6)
    res['pre_action_ol_success'] = ol_success
    res['pre_action_ghost_used'] = bool(init_ghost_used)
    res['closed_loop_rescued'] = closed_loop_rescued
    res['false_refutation_broke_plan'] = false_refute_broke
    res['tag'] = task.get('tag', world_kind)
    res['eligible'] = bool(task.get('eligible', True))
    res['world_kind'] = world_kind
    return res


def _run_h5_memory_vs_use(learner, tracker, sp, g1_old_tasks, abc_tasks):
    """H5: Separate Knowledge Existence (memory) from Context Validity (use in planning)."""
    elig_g1 = [t for t in g1_old_tasks if t['eligible']]
    elig_abc = [t for t in abc_tasks if t['eligible']]

    # 1. Intact memory + tracker validity on G1_old
    intact_g1 = [
        _eval_task_with_policy(learner, tracker, sp, t, 'P4_pre_action_validity', fresh_context=False)
        for t in elig_g1
    ]

    # 2. Flip validity ONLY (weights 100% intact! Invert CONFIRMED <-> CONTRADICTED)
    inv_tracker = deepcopy(tracker)
    inv_tracker.ensure_discovered(learner)
    for si, st in inv_tracker.states.items():
        if st['status'] == STATUS_CONFIRMED:
            st['status'] = STATUS_CONTRADICTED
            st['p_valid'] = 0.05
        elif st['status'] == STATUS_CONTRADICTED:
            st['status'] = STATUS_CONFIRMED
            st['p_valid'] = 0.95
    flipped_g1 = [
        _eval_task_with_policy(learner, inv_tracker, sp, t, 'P4_pre_action_validity', fresh_context=False)
        for t in elig_g1
    ]

    # 3. Remove stored memory on G0_ABC (zero out discovered blocks) & shuffle weights
    saved_blocks = {k: v.detach().clone() for k, v in learner.net.blocks.items()}
    try:
        # Intact ABC (P4)
        intact_abc = [
            _eval_task_with_policy(learner, tracker, sp, t, 'P4_pre_action_validity', fresh_context=False)
            for t in elig_abc
        ]
        # Remove all non-baseline relation weights
        with torch.no_grad():
            for k in learner.net.blocks:
                if int(k) >= 5:
                    learner.net.blocks[k].zero_()
        removed_abc = [
            _eval_task_with_policy(learner, tracker, sp, t, 'P4_pre_action_validity', fresh_context=False)
            for t in elig_abc
        ]
        # Shuffle relation weights across discovered slots
        disc_keys = sorted([k for k in saved_blocks if int(k) >= 5])
        with torch.no_grad():
            for idx_k, k in enumerate(disc_keys):
                src_k = disc_keys[(idx_k + 1) % len(disc_keys)]
                learner.net.blocks[k].copy_(saved_blocks[src_k])
        shuffled_abc = [
            _eval_task_with_policy(learner, tracker, sp, t, 'P4_pre_action_validity', fresh_context=False)
            for t in elig_abc
        ]
    finally:
        with torch.no_grad():
            for k, v in saved_blocks.items():
                learner.net.blocks[k].copy_(v)

    def _rate(lst, key='success'):
        return round(float(np.mean([x[key] for x in lst])), 4) if lst else None

    return dict(
        n_g1=len(elig_g1),
        n_abc=len(elig_abc),
        g1_intact_validity_success=_rate(intact_g1),
        g1_intact_pre_action_ol=_rate(intact_g1, 'pre_action_ol_success'),
        g1_intact_ghost_use=_rate(intact_g1, 'pre_action_ghost_used'),
        g1_flipped_validity_only_success=_rate(flipped_g1),
        g1_flipped_validity_only_pre_action_ol=_rate(flipped_g1, 'pre_action_ol_success'),
        g1_flipped_validity_only_ghost_use=_rate(flipped_g1, 'pre_action_ghost_used'),
        abc_intact_success=_rate(intact_abc),
        abc_memory_removed_success=_rate(removed_abc),
        abc_memory_shuffled_success=_rate(shuffled_abc),
    )


def run_world_v108(seed, body_idx, probe_steps_budget=8, probe_resets_budget=2):
    """Run complete 168-episode v0.10.8 benchmark for one world seed."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0 = process_time()

    sp = BlindWorldSpec(seed)
    ref = make('growth', body_idx, seed + 7)
    learner = NoAuxSGDLearner(ref.base.model, ref.cells, ref.base.edges, seed + 7)
    gate = BlindContextualGate(
        mode='blind_recent_fit', recent_n=4, decay=0.40,
        act_thresh=0.05, min_energy=0.003,
        on_alpha=0.55, off_alpha=0.25, on_ratio=0.55, off_ratio=1.15,
        cadence=1, seed=seed,
    )
    verifier = TargetedContextVerifier(
        gate=gate,
        stale_fit_eps_off=7, stale_fit_eps_on=9,
        act_thresh=0.05, min_active_margin=0.06,
        max_ep_targets=2,
        window_eps=16, max_probes_per_window=5,
        shift_cooldown_eps=4,
        seed=seed,
    )
    explorer = TargetedVerifierExplorer(
        verifier=verifier, mode='targeted', seed=seed,
        target_bonus=18.0, max_steered_steps_per_ep=4,
    )
    tracker = RelationValidityTracker()

    # Build evaluator-only benchmark suites strictly from physics (ZERO learner calls!)
    abc_suite = suite(seed)
    for t in abc_suite:
        t['world_kind'] = 'ABC'
    old_suite = build_old_revisit_suite(seed, sp)
    for t in old_suite:
        t['world_kind'] = 'old'
    g1_old_suite = build_g1_ghost_conflict_suite(seed, sp, kind='old', n_tasks=4)
    g2_ab_suite = build_g2_partial_overlap_suite(seed, sp, kind='AB')
    g2_bc_suite = build_g2_partial_overlap_suite(seed, sp, kind='BC')
    g3_old_suite = build_g1_ghost_conflict_suite(seed + 19000, sp, kind='old', n_tasks=3)
    g4_twins = build_g4_identifiability_twins(seed, sp, n_pairs=4, max_probe_resets=probe_resets_budget)
    leak_audit = audit_goal_leakage(g1_old_suite, g4_twins)

    # Helper to evaluate a list of tasks across policies cleanly (yoking P5 budget to P4 exact budget!)
    def _eval_policies_on_suite(tasks, fresh_context=False, with_probe=False, include_p4_zero=False):
        out = {}
        elig = [t for t in tasks if t.get('eligible', True)]
        pols = [p for p in V108_PLANNER_POLICIES if p != 'P5_matched_budget_probe'] + ['P5_matched_budget_probe']
        if include_p4_zero:
            pols.append('P4_zero_probe')
        for pol in pols:
            actual_pol = 'P4_pre_action_validity' if pol == 'P4_zero_probe' else pol
            recs = []
            for idx_t, t in enumerate(elig):
                if pol == 'P5_matched_budget_probe' and with_probe:
                    p4_rec = out['P4_pre_action_validity'][idx_t]
                    ps = int(p4_rec['probe_steps'])
                    pr = int(p4_rec['probe_resets'])
                elif pol == 'P4_pre_action_validity' and with_probe:
                    ps = probe_steps_budget
                    pr = probe_resets_budget
                else:
                    ps = 0
                    pr = 0
                recs.append(_eval_task_with_policy(
                    learner, tracker, sp, t, actual_pol,
                    fresh_context=fresh_context,
                    max_probe_steps=ps, max_probe_resets=pr,
                    probe_seed=seed + 3001 + idx_t * 17,
                ))
            out[pol] = recs
        return out

    flat = [k for k, cnt in V108_SCHEDULE_168 for _ in range(cnt)]
    milestones = {}
    eval_cpu = 0.0

    for ep_idx, kind in enumerate(flat):
        ep, _, _ = collect_step_by_step_ext(kind, seed + ep_idx * 997, ep_idx, sp, learner, explorer, length=16)
        learner.observe(ep)
        gate.update(learner, ep_num=ep_idx + 1)
        verifier.observe_after_update(learner, ep_num=ep_idx + 1)
        tracker.update(learner, ep_num=ep_idx + 1)
        ep_num = ep_idx + 1

        te0 = process_time()
        if ep_num == 112:
            milestones['ep112_discovery'] = discovery(learner, seed)
            milestones['G0_zs_abc_112_noprobe'] = _eval_policies_on_suite(abc_suite, fresh_context=False, with_probe=False)
            milestones['G0_zs_abc_112_probe'] = {
                pol: [
                    _eval_task_with_policy(
                        learner, tracker, sp, t, pol,
                        fresh_context=True,
                        max_probe_steps=probe_steps_budget, max_probe_resets=probe_resets_budget,
                        probe_seed=seed + 11200 + idx_t * 17,
                    )
                    for idx_t, t in enumerate([x for x in abc_suite if x.get('eligible')])
                ]
                for pol in ('P4_pre_action_validity', 'P5_matched_budget_probe')
            }
        elif ep_num == 128:
            milestones['ep128_discovery'] = discovery(learner, seed)
            milestones['ep128_mse_abc'] = float(eval_regime_prediction(learner, seed, sp, 'ABC'))
            milestones['ep128_validity_abc'] = _eval_validity_accuracy(learner, tracker, sp, 'ABC')
            milestones['G0_post_abc_128'] = _eval_policies_on_suite(abc_suite, fresh_context=False, with_probe=False)
            milestones['G0_zero_learn_old_128'] = _eval_policies_on_suite(old_suite, fresh_context=False, with_probe=False)

            # G4 Identifiability Twins (fresh_context=True, exact yoked P5 budget + full-budget P5!)
            g4_results = {}
            elig_pairs = [p for p in g4_twins if p['eligible']]
            for pol_label, actual_pol, mode_budget in (
                ('P0_always_on', 'P0_always_on', 'zero'),
                ('P3_exec_feedback', 'P3_exec_feedback', 'zero'),
                ('P4_zero_probe', 'P4_pre_action_validity', 'zero'),
                ('P4_probe_assisted', 'P4_pre_action_validity', 'full'),
                ('P5_matched_budget_probe', 'P5_matched_budget_probe', 'yoked_p4'),
                ('P5_full_budget_probe', 'P5_matched_budget_probe', 'full'),
            ):
                pair_recs = []
                flat_idx = 0
                for idx_p, pair in enumerate(elig_pairs):
                    for side, w_kind in (('A', pair['kind_a']), ('B', pair['kind_b'])):
                        if mode_budget == 'zero':
                            ps, pr = 0, 0
                        elif mode_budget == 'yoked_p4':
                            p4_ref = g4_results['P4_probe_assisted'][flat_idx]
                            ps, pr = int(p4_ref['probe_steps']), int(p4_ref['probe_resets'])
                        else:
                            ps, pr = probe_steps_budget, probe_resets_budget
                        task_side = dict(
                            tag=f"{pair['tag']}_{side}",
                            world_kind=w_kind,
                            reset_seed=pair['reset_seed'],
                            probe_seed=pair['probe_seed'],
                            start=pair['start'],
                            horizon=pair['horizon'],
                            axis=pair['axis'],
                            goal=pair['goal'],
                            tolerance=pair['tolerance'],
                            eligible=True,
                        )
                        rec = _eval_task_with_policy(
                            learner, tracker, sp, task_side, actual_pol,
                            fresh_context=True,
                            max_probe_steps=ps, max_probe_resets=pr,
                            probe_seed=seed + 12800 + idx_p * 31 + (0 if side == 'A' else 1),
                        )
                        rec['pair_idx'] = idx_p
                        rec['side'] = side
                        rec['oracle_identifiable_with_probe'] = bool(pair['oracle_identifiable_with_probe'])
                        pair_recs.append(rec)
                        flat_idx += 1
                g4_results[pol_label] = pair_recs
            milestones['G4_identifiability_twins'] = g4_results

        elif ep_num == 144:
            milestones['ep144_mse_old'] = float(eval_regime_prediction(learner, seed, sp, 'old'))
            milestones['ep144_validity_old'] = _eval_validity_accuracy(learner, tracker, sp, 'old')
            milestones['G0_revisit_old_144'] = _eval_policies_on_suite(old_suite, fresh_context=False, with_probe=False)
            milestones['G1_post_ctx_old_144'] = _eval_policies_on_suite(
                g1_old_suite, fresh_context=False, with_probe=True, include_p4_zero=True,
            )
            milestones['G1_imm_switch_old_144'] = _eval_policies_on_suite(
                g1_old_suite, fresh_context=True, with_probe=True, include_p4_zero=True,
            )
            milestones['H5_memory_vs_use'] = _run_h5_memory_vs_use(learner, tracker, sp, g1_old_suite, abc_suite)

        elif ep_num == 150:
            milestones['ep150_mse_ab'] = float(eval_regime_prediction(learner, seed, sp, 'AB'))
            milestones['ep150_validity_ab'] = _eval_validity_accuracy(learner, tracker, sp, 'AB')
            milestones['G2_ab_150'] = _eval_policies_on_suite(g2_ab_suite, fresh_context=False, with_probe=True, include_p4_zero=True)

        elif ep_num == 156:
            milestones['ep156_mse_bc'] = float(eval_regime_prediction(learner, seed, sp, 'BC'))
            milestones['ep156_validity_bc'] = _eval_validity_accuracy(learner, tracker, sp, 'BC')
            milestones['G2_bc_156'] = _eval_policies_on_suite(g2_bc_suite, fresh_context=False, with_probe=True, include_p4_zero=True)

        elif ep_num == 162:
            milestones['ep162_mse_old'] = float(eval_regime_prediction(learner, seed, sp, 'old'))
            milestones['ep162_validity_old'] = _eval_validity_accuracy(learner, tracker, sp, 'old')
            milestones['G3_rapid_old_162'] = _eval_policies_on_suite(g3_old_suite, fresh_context=False, with_probe=True, include_p4_zero=True)

        elif ep_num == 168:
            milestones['ep168_discovery'] = discovery(learner, seed)
            milestones['ep168_mse_abc'] = float(eval_regime_prediction(learner, seed, sp, 'ABC'))
            milestones['ep168_validity_abc'] = _eval_validity_accuracy(learner, tracker, sp, 'ABC')
            milestones['G3_rapid_abc_168'] = _eval_policies_on_suite(abc_suite, fresh_context=False, with_probe=True, include_p4_zero=True)
        eval_cpu += process_time() - te0

    total_cpu = float(process_time() - t0)
    b = learner.budget()
    return dict(
        seed=int(seed),
        body_idx=int(body_idx),
        total_cpu=round(total_cpu, 4),
        eval_cpu=round(eval_cpu, 4),
        online_cpu=round(total_cpu - eval_cpu, 4),
        peak_rss_mb=round(_peak_rss_mb_64(), 2),
        learner_budget=b,
        epoch_shifts=len(tracker.epoch_shift_events),
        leak_audit=leak_audit,
        n_eligible=dict(
            abc=sum(1 for t in abc_suite if t.get('eligible')),
            old=sum(1 for t in old_suite if t.get('eligible')),
            g1_old=sum(1 for t in g1_old_suite if t.get('eligible')),
            g2_ab_ghost=sum(1 for t in g2_ab_suite if t['benchmark'] == 'G2_partial_overlap_ghost' and t.get('eligible')),
            g2_ab_comp=sum(1 for t in g2_ab_suite if t['benchmark'] == 'G2_partial_overlap_comp' and t.get('eligible')),
            g2_bc_ghost=sum(1 for t in g2_bc_suite if t['benchmark'] == 'G2_partial_overlap_ghost' and t.get('eligible')),
            g2_bc_comp=sum(1 for t in g2_bc_suite if t['benchmark'] == 'G2_partial_overlap_comp' and t.get('eligible')),
            g3_old=sum(1 for t in g3_old_suite if t.get('eligible')),
            g4_pairs=sum(1 for p in g4_twins if p.get('eligible')),
        ),
        milestones=milestones,
    )


def summarize_dev_runs(runs):
    def _agg_suite(mkey, pol, field='success', tag_prefix=None):
        vals = []
        for r in runs:
            recs = r['milestones'].get(mkey, {}).get(pol, [])
            if tag_prefix is not None:
                recs = [x for x in recs if x.get('tag', '').startswith(tag_prefix)]
            for x in recs:
                if field in x and x[field] is not None:
                    vals.append(float(x[field]))
        return round(float(np.mean(vals)), 4) if vals else None, len(vals)

    summary = dict(
        n_worlds=len(runs),
        mean_online_cpu=round(float(np.mean([r['online_cpu'] for r in runs])), 3),
        mean_eval_cpu=round(float(np.mean([r['eval_cpu'] for r in runs])), 3),
        mean_peak_rss_mb=round(float(np.mean([r['peak_rss_mb'] for r in runs])), 2),
        eligible_totals={
            k: int(sum(r['n_eligible'][k] for r in runs))
            for k in runs[0]['n_eligible']
        },
        discovery_r112=round(float(np.mean([r['milestones']['ep112_discovery']['recall'] for r in runs])), 4),
        discovery_r128=round(float(np.mean([r['milestones']['ep128_discovery']['recall'] for r in runs])), 4),
        discovery_r168=round(float(np.mean([r['milestones']['ep168_discovery']['recall'] for r in runs])), 4),
        mse_abc_128=round(float(np.mean([r['milestones']['ep128_mse_abc'] for r in runs])), 6),
        mse_old_144=round(float(np.mean([r['milestones']['ep144_mse_old'] for r in runs])), 6),
        mse_ab_150=round(float(np.mean([r['milestones']['ep150_mse_ab'] for r in runs])), 6),
        mse_bc_156=round(float(np.mean([r['milestones']['ep156_mse_bc'] for r in runs])), 6),
        mse_old_162=round(float(np.mean([r['milestones']['ep162_mse_old'] for r in runs])), 6),
        mse_abc_168=round(float(np.mean([r['milestones']['ep168_mse_abc'] for r in runs])), 6),
        validity_acc=dict(
            abc128=round(float(np.mean([r['milestones']['ep128_validity_abc']['validity_strict_acc'] for r in runs])), 4),
            old144=round(float(np.mean([r['milestones']['ep144_validity_old']['validity_strict_acc'] for r in runs])), 4),
            ab150=round(float(np.mean([r['milestones']['ep150_validity_ab']['validity_strict_acc'] for r in runs])), 4),
            bc156=round(float(np.mean([r['milestones']['ep156_validity_bc']['validity_strict_acc'] for r in runs])), 4),
            old162=round(float(np.mean([r['milestones']['ep162_validity_old']['validity_strict_acc'] for r in runs])), 4),
            abc168=round(float(np.mean([r['milestones']['ep168_validity_abc']['validity_strict_acc'] for r in runs])), 4),
        ),
    )

    for mkey in (
        'G0_zs_abc_112_noprobe', 'G0_post_abc_128', 'G0_zero_learn_old_128', 'G0_revisit_old_144',
        'G1_post_ctx_old_144', 'G1_imm_switch_old_144',
        'G2_ab_150', 'G2_bc_156', 'G3_rapid_old_162', 'G3_rapid_abc_168',
        'G4_identifiability_twins',
    ):
        pols = list(runs[0]['milestones'][mkey].keys())
        block = {}
        for pol in pols:
            succ, n = _agg_suite(mkey, pol, 'success')
            ol, _ = _agg_suite(mkey, pol, 'pre_action_ol_success')
            ghost, _ = _agg_suite(mkey, pol, 'pre_action_ghost_used')
            psteps, _ = _agg_suite(mkey, pol, 'probe_steps')
            presets, _ = _agg_suite(mkey, pol, 'probe_resets')
            resc, _ = _agg_suite(mkey, pol, 'closed_loop_rescued')
            fref, _ = _agg_suite(mkey, pol, 'false_refutation_broke_plan')
            block[pol] = dict(
                n=n, success=succ, pre_action_ol=ol, ghost_use=ghost,
                probe_steps=psteps, probe_resets=presets,
                rescued=resc, false_refute_broke=fref,
            )
        summary[mkey] = block

    # Phase 3 three-way classification on G4 twins (P4_probe_assisted)
    id_solved = 0
    id_failed = 0
    unid = 0
    for r in runs:
        for rec in r['milestones']['G4_identifiability_twins']['P4_probe_assisted']:
            if not rec['oracle_identifiable_with_probe']:
                unid += 1
            elif rec['success']:
                id_solved += 1
            else:
                id_failed += 1
    summary['G4_phase3_classification'] = dict(
        identifiable_and_p4_solved=id_solved,
        identifiable_and_p4_failed=id_failed,
        unidentifiable_within_budget=unid,
    )
    summary['H5_memory_vs_use'] = {
        k: round(float(np.mean([r['milestones']['H5_memory_vs_use'][k] for r in runs if r['milestones']['H5_memory_vs_use'][k] is not None])), 4)
        for k in (
            'g1_intact_validity_success', 'g1_intact_pre_action_ol', 'g1_intact_ghost_use',
            'g1_flipped_validity_only_success', 'g1_flipped_validity_only_pre_action_ol', 'g1_flipped_validity_only_ghost_use',
            'abc_intact_success', 'abc_memory_removed_success', 'abc_memory_shuffled_success',
        )
    }
    return summary


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()
    prior = set(all_prior_excluded_seeds_v108(include_dev=False))
    assert set(V108_DEV_SEEDS).isdisjoint(prior), 'V108_DEV_SEEDS overlaps prior seeds!'
    print(f"Verified V108_DEV_SEEDS ({len(V108_DEV_SEEDS)}) strictly disjoint from {len(prior)} prior seeds.", flush=True)

    runs = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 2))) as ex:
        futs = {ex.submit(run_world_v108, s, idx % 5): s for idx, s in enumerate(V108_DEV_SEEDS)}
        for fut in as_completed(futs):
            r = fut.result()
            runs.append(r)
            g1_p0 = np.mean([x['success'] for x in r['milestones']['G1_post_ctx_old_144']['P0_always_on']]) if r['milestones']['G1_post_ctx_old_144']['P0_always_on'] else -1
            g1_p4 = np.mean([x['success'] for x in r['milestones']['G1_post_ctx_old_144']['P4_pre_action_validity']]) if r['milestones']['G1_post_ctx_old_144']['P4_pre_action_validity'] else -1
            g4_p4 = np.mean([x['success'] for x in r['milestones']['G4_identifiability_twins']['P4_probe_assisted']]) if r['milestones']['G4_identifiability_twins']['P4_probe_assisted'] else -1
            g4_p5 = np.mean([x['success'] for x in r['milestones']['G4_identifiability_twins']['P5_matched_budget_probe']]) if r['milestones']['G4_identifiability_twins']['P5_matched_budget_probe'] else -1
            print(
                f"[Dev {len(runs):2d}/10] seed={r['seed']} cpu={r['online_cpu']:.1f}+{r['eval_cpu']:.1f}s "
                f"elig(g1={r['n_eligible']['g1_old']},g4={r['n_eligible']['g4_pairs']}) "
                f"G1(P0={g1_p0:.2f},P4={g1_p4:.2f}) G4(P4={g4_p4:.2f},P5={g4_p5:.2f})",
                flush=True,
            )

    runs.sort(key=lambda x: x['seed'])
    summary = summarize_dev_runs(runs)
    out_dir = Path('results/v108_development')
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / 'v108_dev_benchmark_v2.json', dict(summary=summary, runs=runs))
    print("\n=== V108 DEV SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
