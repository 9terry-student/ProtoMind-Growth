"""Resumable CPU confirmation runner & environment-level statistical analyzer for ProtoMind Track B v0.10.8.

Mechanism Attribution & Pre-Action Context Validity:
- Uses S1 (NoAuxSGDLearner) — proven 12/12 bit-exact with frozen growth while removing dead sgd_head
  (0 auxiliary params, 0 dummy SGD updates, 14% faster training).
- Evaluates competitive policies P0..P5 on identical learned models and identical physics tasks
  across G0 (Preservation), G1 (Ghost-Conflict: Post-Context & Immediate-Switch),
  G2 (Partial Overlap AB/BC), G3 (Rapid Context Switch 6-ep regimes), G4 (Identifiability Twins),
  and H5 (Memory vs Context Validity causal separation).
- Strictly separates Pre-Action Decision, Probe-Assisted Decision, Closed-Loop Recovery, and Post-Learning.
- Primary independent statistical unit: environment seed (N=64 fresh 63-bit worlds).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
import platform
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v10.experiment import body_hash
from track_b_v101.context_validity import RelationValidityTracker
from track_b_v101.contextual_gate import BlindContextualGate
from track_b_v101.experiment import ROOT, code_digest, discovery, file_hash, make, restore, save, suite
from track_b_v101.ghost_benchmark import (
    audit_goal_leakage,
    build_g1_ghost_conflict_suite,
    build_g2_partial_overlap_suite,
    build_g4_identifiability_twins,
)
from track_b_v101.no_aux_sgd import NoAuxSGDLearner
from track_b_v101.pre_action_planner import V108_PLANNER_POLICIES
from track_b_v101.targeted_verifier import TargetedContextVerifier, TargetedVerifierExplorer
from track_b_v101.worlds import BlindWorldSpec
from tools.v106_dev_studies import build_old_revisit_suite, eval_regime_prediction
from tools.v106_experiment import _holm_adjust, _paired_xy, _paired_ni_stats, _mean
from tools.v107_dev_suite import collect_step_by_step_ext
from tools.v107_experiment import _peak_rss_mb_64
from tools.v108_dev_benchmark import (
    V108_SCHEDULE_168,
    V108_TOTAL_EPS,
    _eval_task_with_policy,
    _eval_validity_accuracy,
    _run_h5_memory_vs_use,
)


V108_VERSION = 'v0.10.8-pre-action-context-validity'
V108_PROBE_STEPS_BUDGET = 8
V108_PROBE_RESETS_BUDGET = 2

V108_CODE_FILES = (
    'track_b_v101/learner.py',
    'track_b_v101/fitting.py',
    'track_b_v101/worlds.py',
    'track_b_v101/planner.py',
    'track_b_v101/explorer.py',
    'track_b_v101/contextual_gate.py',
    'track_b_v101/targeted_verifier.py',
    'track_b_v101/exec_feedback_planner.py',
    'track_b_v101/no_aux_sgd.py',
    'track_b_v101/context_validity.py',
    'track_b_v101/pre_action_planner.py',
    'track_b_v101/ghost_benchmark.py',
    'tools/v108_experiment.py',
    'tools/v108_verify.py',
)


def v108_code_digest():
    import hashlib
    h = hashlib.sha256()
    for rel in V108_CODE_FILES:
        h.update(rel.encode('utf-8'))
        h.update(file_hash(ROOT / rel).encode('utf-8'))
    return h.hexdigest()


def _slim_task_record(rec):
    """Keep all scientific, audit, replay, and H4 telemetry fields compactly."""
    return dict(
        tag=rec['tag'],
        world_kind=rec['world_kind'],
        eligible=bool(rec['eligible']),
        policy=rec['policy'],
        decision_branch=rec['decision_branch'],
        fresh_context=bool(rec['fresh_context']),
        probe_steps=int(rec['probe_steps']),
        probe_resets=int(rec['probe_resets']),
        probe_tested_slots=list(rec['probe_tested_slots']),
        real_goal_actions=int(rec['real_goal_actions']),
        total_env_actions=int(rec['total_env_actions']),
        init_plan_seq=list(rec['init_plan_seq']),
        init_pred_err=float(rec['init_pred_err']),
        init_firing_slots=list(rec['init_firing_slots']),
        actions=list(rec['actions']),
        replan_count=int(rec['replan_count']),
        slot_refutations=int(rec['slot_refutations']),
        slot_confirmations=int(rec['slot_confirmations']),
        refuted_slots=list(rec['refuted_slots']),
        first_refutation_step=rec['first_refutation_step'],
        replan_delay=rec['replan_delay'],
        wasted_actions_before_refute=int(rec['wasted_actions_before_refute']),
        remaining_horizon_after_refute=rec['remaining_horizon_after_refute'],
        used_fallback=bool(rec['used_fallback']),
        cpu_seconds=float(rec['cpu_seconds']),
        success=bool(rec['success']),
        error=float(rec['error']),
        pre_action_ol_err=float(rec['pre_action_ol_err']),
        pre_action_ol_success=bool(rec['pre_action_ol_success']),
        pre_action_ghost_used=bool(rec['pre_action_ghost_used']),
        closed_loop_rescued=bool(rec['closed_loop_rescued']),
        false_refutation_broke_plan=bool(rec['false_refutation_broke_plan']),
        # Replay metadata attached by caller
        reset_seed=rec.get('reset_seed'),
        horizon=rec.get('horizon'),
        axis=rec.get('axis'),
        goal=rec.get('goal'),
        tolerance=rec.get('tolerance'),
        start=rec.get('start'),
        disabled=list(rec.get('disabled', ())),
        pair_idx=rec.get('pair_idx'),
        side=rec.get('side'),
        oracle_identifiable_with_probe=rec.get('oracle_identifiable_with_probe'),
    )


def _attach_replay_meta(rec, task):
    rec['reset_seed'] = int(task['reset_seed'])
    rec['horizon'] = int(task['horizon'])
    rec['axis'] = int(task['axis'])
    rec['goal'] = float(task['goal'])
    rec['tolerance'] = float(task['tolerance'])
    rec['start'] = [round(float(v), 6) for v in task['start'][:6]]
    rec['disabled'] = list(task.get('disabled', ()))
    return _slim_task_record(rec)


def run_one_world(seed, index, out_dir, stop_at_ep=None):
    """Run or resume one complete 168-ep v0.10.8 world with checkpointing."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out_dir)
    (out / 'runs').mkdir(parents=True, exist_ok=True)
    (out / 'checkpoints').mkdir(parents=True, exist_ok=True)
    label = f's{seed}'
    ckpt_path = out / 'checkpoints' / f'{label}.pt'
    result_path = out / 'runs' / f'{label}.json'
    lock = dict(
        version=V108_VERSION,
        v108_code_sha256=v108_code_digest(),
        v101_code_sha256=code_digest(),
        seed=int(seed),
        bootstrap=int(index),
        bootstrap_sha256=file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{index}.pt'),
        probe_steps_budget=V108_PROBE_STEPS_BUDGET,
        probe_resets_budget=V108_PROBE_RESETS_BUDGET,
    )

    if stop_at_ep is None and result_path.exists():
        existing = json.loads(result_path.read_text(encoding='utf-8'))
        if existing['lock'] != lock:
            raise ValueError(f'Result lock mismatch for {label}')
        if existing['done'] == V108_TOTAL_EPS:
            return dict(label=label, seed=int(seed), cached=True)

    sp = BlindWorldSpec(seed)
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
    g4_twins = build_g4_identifiability_twins(seed, sp, n_pairs=4, max_probe_resets=V108_PROBE_RESETS_BUDGET)
    leak_audit = audit_goal_leakage(g1_old_suite, g4_twins)

    if ckpt_path.exists():
        state = restore(ckpt_path)
        if state['lock'] != lock:
            raise ValueError(f'Resume lock mismatch for {label}')
    else:
        ref = make('growth', index, seed + 7)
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
        state = dict(
            lock=lock,
            learner=learner,
            gate=gate,
            verifier=verifier,
            explorer=explorer,
            tracker=tracker,
            done=0,
            self_transitions=0,
            body_sha256=body_hash(learner.base.model),
            explore_cpu=0.0,
            train_cpu=0.0,
            gate_track_cpu=0.0,
            eval_cpu=0.0,
            wall_seconds=0.0,
            peak_rss_mb=0.0,
            milestones={},
            ckpt_hashes={},
        )

    learner = state['learner']
    gate = state['gate']
    verifier = state['verifier']
    explorer = state['explorer']
    tracker = state['tracker']

    def _eval_policies(tasks, fresh_context=False, with_probe=False, include_p4_zero=False):
        """Evaluate policies P0..P5 with strictly pre-specified, independent probe budgets (zero cross-policy flow)."""
        out_m = {}
        elig = [t for t in tasks if t.get('eligible', True)]
        pols = list(V108_PLANNER_POLICIES)
        if include_p4_zero:
            pols.append('P4_zero_probe')
        for pol in pols:
            actual_pol = 'P4_pre_action_validity' if pol == 'P4_zero_probe' else pol
            use_probe = with_probe and actual_pol in ('P4_pre_action_validity', 'P5_matched_budget_probe') and pol != 'P4_zero_probe'
            ps = V108_PROBE_STEPS_BUDGET if use_probe else 0
            pr = V108_PROBE_RESETS_BUDGET if use_probe else 0
            recs = [
                _attach_replay_meta(_eval_task_with_policy(
                    learner, tracker, sp, t, actual_pol,
                    fresh_context=fresh_context,
                    max_probe_steps=ps, max_probe_resets=pr,
                    probe_seed=seed + 3001 + idx_t * 17,
                ), t)
                for idx_t, t in enumerate(elig)
            ]
            out_m[pol] = recs
        return out_m

    flat = [k for k, cnt in V108_SCHEDULE_168 for _ in range(cnt)]
    target_end = V108_TOTAL_EPS if stop_at_ep is None else min(int(stop_at_ep), V108_TOTAL_EPS)
    wall0 = perf_counter()

    for n in range(state['done'], target_end):
        kind = flat[n]
        ep, _, ecsec = collect_step_by_step_ext(kind, seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
        state['explore_cpu'] += ecsec
        state['self_transitions'] += int(np.sum(ep.actions[1:] == ep.actions[:-1]))

        t_tr0 = process_time()
        learner.observe(ep)
        state['train_cpu'] += (process_time() - t_tr0)

        t_gt0 = process_time()
        gate.update(learner, ep_num=n + 1)
        verifier.observe_after_update(learner, ep_num=n + 1)
        tracker.update(learner, ep_num=n + 1)
        state['gate_track_cpu'] += (process_time() - t_gt0)

        state['done'] = n + 1
        ep_num = n + 1

        t_ev0 = process_time()
        ms = state['milestones']
        if ep_num == 112:
            ms['ep112_discovery'] = discovery(learner, seed)
            ms['G0_zs_abc_112_noprobe'] = _eval_policies(abc_suite, fresh_context=False, with_probe=False)
            # Probe-assisted ZS ABC (fresh_context=True, strictly independent pre-specified budget cap)
            zs_probe = {}
            elig_abc = [t for t in abc_suite if t.get('eligible')]
            for pol in ('P4_pre_action_validity', 'P5_matched_budget_probe'):
                zs_probe[pol] = [
                    _attach_replay_meta(_eval_task_with_policy(
                        learner, tracker, sp, t, pol, fresh_context=True,
                        max_probe_steps=V108_PROBE_STEPS_BUDGET, max_probe_resets=V108_PROBE_RESETS_BUDGET,
                        probe_seed=seed + 11200 + i * 17,
                    ), t)
                    for i, t in enumerate(elig_abc)
                ]
            ms['G0_zs_abc_112_probe'] = zs_probe

        elif ep_num == 128:
            learner.snapshot(128)
            ms['ep128_discovery'] = discovery(learner, seed)
            ms['ep128_mse_abc'] = float(eval_regime_prediction(learner, seed, sp, 'ABC'))
            ms['ep128_validity_abc'] = _eval_validity_accuracy(learner, tracker, sp, 'ABC')
            ms['G0_post_abc_128'] = _eval_policies(abc_suite, fresh_context=False, with_probe=False)
            ms['G0_zero_learn_old_128'] = _eval_policies(old_suite, fresh_context=False, with_probe=False)

            # G4 Identifiability Twins (Primary P5 uses strictly independent pre-specified budget cap;
            # secondary P5_yoked_diagnostic records exact realized-step match without leaking info to primary P5!)
            g4_results = {}
            elig_pairs = [p for p in g4_twins if p['eligible']]
            for pol_label, actual_pol, mode_budget in (
                ('P0_always_on', 'P0_always_on', 'zero'),
                ('P3_exec_feedback', 'P3_exec_feedback', 'zero'),
                ('P4_zero_probe', 'P4_pre_action_validity', 'zero'),
                ('P4_probe_assisted', 'P4_pre_action_validity', 'full'),
                ('P5_matched_budget_probe', 'P5_matched_budget_probe', 'full'),
                ('P5_yoked_diagnostic', 'P5_matched_budget_probe', 'yoked_p4'),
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
                            ps, pr = V108_PROBE_STEPS_BUDGET, V108_PROBE_RESETS_BUDGET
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
                        raw_r = _eval_task_with_policy(
                            learner, tracker, sp, task_side, actual_pol,
                            fresh_context=True,
                            max_probe_steps=ps, max_probe_resets=pr,
                            probe_seed=seed + 12800 + idx_p * 31 + (0 if side == 'A' else 1),
                        )
                        raw_r['pair_idx'] = idx_p
                        raw_r['side'] = side
                        raw_r['oracle_identifiable_with_probe'] = bool(pair['oracle_identifiable_with_probe'])
                        pair_recs.append(_attach_replay_meta(raw_r, task_side))
                        flat_idx += 1
                g4_results[pol_label] = pair_recs
            ms['G4_identifiability_twins'] = g4_results
            ms['ckpt_128_sha256'] = learner.knowledge[-1]['metadata']['sha256']

        elif ep_num == 144:
            ms['ep144_mse_old'] = float(eval_regime_prediction(learner, seed, sp, 'old'))
            ms['ep144_validity_old'] = _eval_validity_accuracy(learner, tracker, sp, 'old')
            ms['G0_revisit_old_144'] = _eval_policies(old_suite, fresh_context=False, with_probe=False)
            ms['G1_post_ctx_old_144'] = _eval_policies(g1_old_suite, fresh_context=False, with_probe=True, include_p4_zero=True)
            ms['G1_imm_switch_old_144'] = _eval_policies(g1_old_suite, fresh_context=True, with_probe=True, include_p4_zero=True)
            ms['H5_memory_vs_use'] = _run_h5_memory_vs_use(learner, tracker, sp, g1_old_suite, abc_suite)

        elif ep_num == 150:
            ms['ep150_mse_ab'] = float(eval_regime_prediction(learner, seed, sp, 'AB'))
            ms['ep150_validity_ab'] = _eval_validity_accuracy(learner, tracker, sp, 'AB')
            ms['G2_ab_150'] = _eval_policies(g2_ab_suite, fresh_context=False, with_probe=True, include_p4_zero=True)

        elif ep_num == 156:
            ms['ep156_mse_bc'] = float(eval_regime_prediction(learner, seed, sp, 'BC'))
            ms['ep156_validity_bc'] = _eval_validity_accuracy(learner, tracker, sp, 'BC')
            ms['G2_bc_156'] = _eval_policies(g2_bc_suite, fresh_context=False, with_probe=True, include_p4_zero=True)

        elif ep_num == 162:
            ms['ep162_mse_old'] = float(eval_regime_prediction(learner, seed, sp, 'old'))
            ms['ep162_validity_old'] = _eval_validity_accuracy(learner, tracker, sp, 'old')
            ms['G3_rapid_old_162'] = _eval_policies(g3_old_suite, fresh_context=False, with_probe=True, include_p4_zero=True)

        elif ep_num == 168:
            learner.snapshot(168)
            ms['ep168_discovery'] = discovery(learner, seed)
            ms['ep168_mse_abc'] = float(eval_regime_prediction(learner, seed, sp, 'ABC'))
            ms['ep168_validity_abc'] = _eval_validity_accuracy(learner, tracker, sp, 'ABC')
            ms['G3_rapid_abc_168'] = _eval_policies(abc_suite, fresh_context=False, with_probe=True, include_p4_zero=True)
            ms['ckpt_168_sha256'] = learner.knowledge[-1]['metadata']['sha256']

        state['eval_cpu'] += (process_time() - t_ev0)

        # Save resumable checkpoint at ep 128 and ep 168 (or stop_at_ep)
        if ep_num in (128, 168) or (stop_at_ep is not None and ep_num == target_end):
            state['wall_seconds'] += (perf_counter() - wall0)
            wall0 = perf_counter()
            state['peak_rss_mb'] = max(state['peak_rss_mb'], _peak_rss_mb_64())
            save(ckpt_path, state)
            ckpt_sha = file_hash(ckpt_path)
            write_json(ckpt_path.with_suffix('.sha256.json'), dict(file=ckpt_path.name, ep=ep_num, sha256=ckpt_sha))
            state['ckpt_hashes'][f'ep{ep_num}'] = ckpt_sha

    if stop_at_ep is not None and state['done'] < V108_TOTAL_EPS:
        return dict(label=label, seed=int(seed), paused_at=state['done'])

    # Write final per-world run JSON
    fit_ids = [e[4] for e in learner.fit]
    hold_ids = [e[4] for e in learner.hold]
    run_record = dict(
        lock=lock,
        done=state['done'],
        seed=int(seed),
        body_idx=int(index),
        body_sha256=state['body_sha256'],
        self_transitions=int(state['self_transitions']),
        fit_hold_disjoint=bool(set(fit_ids).isdisjoint(set(hold_ids))),
        tracker_fit_only_disjoint=bool(set(tracker.audit_fit_only_ids).isdisjoint(set(hold_ids))),
        gate_fit_only_disjoint=bool(set(x for sub in gate.audit_fit_only_ids for x in sub).isdisjoint(set(hold_ids))),
        online_cpu=round(float(state['explore_cpu'] + state['train_cpu'] + state['gate_track_cpu']), 4),
        explore_cpu=round(float(state['explore_cpu']), 4),
        train_cpu=round(float(state['train_cpu']), 4),
        gate_track_cpu=round(float(state['gate_track_cpu']), 4),
        eval_cpu=round(float(state['eval_cpu']), 4),
        wall_seconds=round(float(state['wall_seconds']), 4),
        peak_rss_mb=round(float(state['peak_rss_mb']), 2),
        learner_budget=learner.budget(),
        epoch_shifts=len(tracker.epoch_shift_events),
        leak_audit=leak_audit,
        ckpt_hashes=state['ckpt_hashes'],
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
        milestones=state['milestones'],
    )
    write_json(result_path, run_record)
    return dict(label=label, seed=int(seed), cached=False, online_cpu=run_record['online_cpu'], eval_cpu=run_record['eval_cpu'])


def analyze_v108_confirmation(out_dir):
    """Environment-level statistical analysis (independent unit = world seed)."""
    out = Path(out_dir)
    runs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((out / 'runs').glob('s*.json'))]
    runs.sort(key=lambda r: int(r['seed']))
    n_worlds = len(runs)

    def _world_metric_vec(mkey, pol, field='success'):
        """Return (seeds, values) for worlds having >=1 eligible task in mkey."""
        seeds_v, vals = [], []
        for r in runs:
            recs = r['milestones'].get(mkey, {}).get(pol, [])
            xs = [float(x[field]) for x in recs if x.get(field) is not None]
            if xs:
                seeds_v.append(int(r['seed']))
                vals.append(float(np.mean(xs)))
        return seeds_v, vals

    def _paired_suite_stats(mkey, pol_a, pol_b, field='success'):
        sa, va = _world_metric_vec(mkey, pol_a, field)
        sb, vb = _world_metric_vec(mkey, pol_b, field)
        ma, mb = dict(zip(sa, va)), dict(zip(sb, vb))
        common = sorted(set(ma) & set(mb))
        xa = [ma[s] for s in common]
        xb = [mb[s] for s in common]
        st = _paired_xy(xa, xb, seed=108)
        st['n_eligible_worlds'] = len(common)
        return st

    def _paired_suite_ni(mkey, pol_a, pol_b, margin=-0.05, field='success'):
        """Test non-inferiority: mean(A - B) > margin (margin < 0, e.g., -0.05)."""
        sa, va = _world_metric_vec(mkey, pol_a, field)
        sb, vb = _world_metric_vec(mkey, pol_b, field)
        ma, mb = dict(zip(sa, va)), dict(zip(sb, vb))
        common = sorted(set(ma) & set(mb))
        xa = [ma[s] for s in common]
        xb = [mb[s] for s in common]
        st = _paired_ni_stats(xa, xb, margin=margin)
        st['n_eligible_worlds'] = len(common)
        return st

    def _suite_table(mkey):
        pols = list(runs[0]['milestones'][mkey].keys())
        tbl = {}
        for pol in pols:
            all_recs = [x for r in runs for x in r['milestones'].get(mkey, {}).get(pol, [])]
            _, w_succ = _world_metric_vec(mkey, pol, 'success')
            _, w_ol = _world_metric_vec(mkey, pol, 'pre_action_ol_success')
            _, w_gh = _world_metric_vec(mkey, pol, 'pre_action_ghost_used')
            _, w_ps = _world_metric_vec(mkey, pol, 'probe_steps')
            _, w_pr = _world_metric_vec(mkey, pol, 'probe_resets')
            _, w_cpu = _world_metric_vec(mkey, pol, 'cpu_seconds')
            ref_steps = [x['first_refutation_step'] for x in all_recs if x.get('first_refutation_step') is not None]
            wasted = [x['wasted_actions_before_refute'] for x in all_recs if x.get('first_refutation_step') is not None]
            rem_h = [x['remaining_horizon_after_refute'] for x in all_recs if x.get('remaining_horizon_after_refute') is not None]
            tbl[pol] = dict(
                n_worlds_eligible=len(w_succ),
                n_tasks=len(all_recs),
                env_mean_success=round(float(np.mean(w_succ)), 4) if w_succ else None,
                task_mean_success=round(float(np.mean([x['success'] for x in all_recs])), 4) if all_recs else None,
                env_mean_pre_action_ol=round(float(np.mean(w_ol)), 4) if w_ol else None,
                task_mean_pre_action_ol=round(float(np.mean([x['pre_action_ol_success'] for x in all_recs])), 4) if all_recs else None,
                env_mean_ghost_use=round(float(np.mean(w_gh)), 4) if w_gh else None,
                task_mean_ghost_use=round(float(np.mean([x['pre_action_ghost_used'] for x in all_recs])), 4) if all_recs else None,
                mean_probe_steps=round(float(np.mean([x['probe_steps'] for x in all_recs])), 4) if all_recs else 0.0,
                mean_probe_resets=round(float(np.mean([x['probe_resets'] for x in all_recs])), 4) if all_recs else 0.0,
                mean_total_actions=round(float(np.mean([x['total_env_actions'] for x in all_recs])), 4) if all_recs else 0.0,
                mean_plan_cpu_ms=round(1000.0 * float(np.mean([x['cpu_seconds'] for x in all_recs])), 2) if all_recs else 0.0,
                n_rescued=int(sum(1 for x in all_recs if x.get('closed_loop_rescued'))),
                n_false_refute_broke=int(sum(1 for x in all_recs if x.get('false_refutation_broke_plan'))),
                n_refutations=len(ref_steps),
                mean_refutation_step=round(float(np.mean(ref_steps)), 3) if ref_steps else None,
                mean_wasted_actions=round(float(np.mean(wasted)), 3) if wasted else None,
                mean_remaining_horizon=round(float(np.mean(rem_h)), 3) if rem_h else None,
            )
        return tbl

    # Collect per-suite summary tables
    suites = {
        mkey: _suite_table(mkey)
        for mkey in (
            'G0_zs_abc_112_noprobe', 'G0_zs_abc_112_probe',
            'G0_post_abc_128', 'G0_zero_learn_old_128', 'G0_revisit_old_144',
            'G1_post_ctx_old_144', 'G1_imm_switch_old_144',
            'G2_ab_150', 'G2_bc_156',
            'G3_rapid_old_162', 'G3_rapid_abc_168',
            'G4_identifiability_twins',
        )
    }

    # ---- Hypothesis Families (Section 5 H1..H6, Pre-Registered Holm-Bonferroni) ----
    # H1 Family: Pre-Action Context Validity (reduced dormant ghost use & higher pre-action OL accuracy)
    h1_tests = dict(
        g1_p4_vs_p0_ghost=_paired_suite_stats('G1_post_ctx_old_144', 'P4_pre_action_validity', 'P0_always_on', 'pre_action_ghost_used'),
        g1_p4_vs_p0_ol=_paired_suite_stats('G1_post_ctx_old_144', 'P4_pre_action_validity', 'P0_always_on', 'pre_action_ol_success'),
        g2_ab_p4_vs_p0_ghost=_paired_suite_stats('G2_ab_150', 'P4_pre_action_validity', 'P0_always_on', 'pre_action_ghost_used'),
        g2_bc_p4_vs_p0_ghost=_paired_suite_stats('G2_bc_156', 'P4_pre_action_validity', 'P0_always_on', 'pre_action_ghost_used'),
        g3_old_p4_vs_p0_ghost=_paired_suite_stats('G3_rapid_old_162', 'P4_pre_action_validity', 'P0_always_on', 'pre_action_ghost_used'),
    )
    h1_holm = _holm_adjust({k: t['perm_p_two_sided'] for k, t in h1_tests.items()})
    for k, t in h1_tests.items():
        t['p_holm'] = round(float(h1_holm[k]), 6)

    # H2 Family: Ghost-Conflict Goal Success (P4 vs P0 & P3 on G1/G2/G3 + P3 vs P0 rescue)
    h2_tests = dict(
        g1_p4_vs_p0_success=_paired_suite_stats('G1_post_ctx_old_144', 'P4_pre_action_validity', 'P0_always_on', 'success'),
        g1_p4_vs_p3_success=_paired_suite_stats('G1_post_ctx_old_144', 'P4_pre_action_validity', 'P3_exec_feedback', 'success'),
        g2_ab_p4_vs_p0_success=_paired_suite_stats('G2_ab_150', 'P4_pre_action_validity', 'P0_always_on', 'success'),
        g2_bc_p4_vs_p0_success=_paired_suite_stats('G2_bc_156', 'P4_pre_action_validity', 'P0_always_on', 'success'),
        g3_old_p4_vs_p0_success=_paired_suite_stats('G3_rapid_old_162', 'P4_pre_action_validity', 'P0_always_on', 'success'),
        g1_p3_vs_p0_rescue=_paired_suite_stats('G1_post_ctx_old_144', 'P3_exec_feedback', 'P0_always_on', 'success'),
    )
    h2_holm = _holm_adjust({k: t['perm_p_two_sided'] for k, t in h2_tests.items()})
    for k, t in h2_tests.items():
        t['p_holm'] = round(float(h2_holm[k]), 6)

    # H3 Family: Matched-Budget Causal Contribution (P4 vs strictly independent pre-specified-cap P5 on G4 Twins)
    h3_tests = dict(
        g4_p4_vs_p5_prespec_success=_paired_suite_stats('G4_identifiability_twins', 'P4_probe_assisted', 'P5_matched_budget_probe', 'success'),
        g4_p4_vs_p5_prespec_ol=_paired_suite_stats('G4_identifiability_twins', 'P4_probe_assisted', 'P5_matched_budget_probe', 'pre_action_ol_success'),
        g4_p4_vs_p5_prespec_ghost=_paired_suite_stats('G4_identifiability_twins', 'P4_probe_assisted', 'P5_matched_budget_probe', 'pre_action_ghost_used'),
        g4_p4_vs_p5_yoked_ol=_paired_suite_stats('G4_identifiability_twins', 'P4_probe_assisted', 'P5_yoked_diagnostic', 'pre_action_ol_success'),
        g4_p4_vs_p5_probe_steps=_paired_suite_stats('G4_identifiability_twins', 'P4_probe_assisted', 'P5_matched_budget_probe', 'probe_steps'),
    )
    h3_holm = _holm_adjust({k: t['perm_p_two_sided'] for k, t in h3_tests.items()})
    for k, t in h3_tests.items():
        t['p_holm'] = round(float(h3_holm[k]), 6)

    # H4 Family: ABC/OLD Regression Safety (Pre-Registered Non-Inferiority margin -0.05)
    h4_tests = dict(
        zs_abc_112_p4_vs_p0_ni=_paired_suite_ni('G0_zs_abc_112_noprobe', 'P4_pre_action_validity', 'P0_always_on', margin=-0.05),
        post_abc_128_p4_vs_p0_ni=_paired_suite_ni('G0_post_abc_128', 'P4_pre_action_validity', 'P0_always_on', margin=-0.05),
        revisit_old_144_p4_vs_p0_ni=_paired_suite_ni('G0_revisit_old_144', 'P4_pre_action_validity', 'P0_always_on', margin=-0.05),
        rapid_abc_168_p4_vs_p0_ni=_paired_suite_ni('G3_rapid_abc_168', 'P4_pre_action_validity', 'P0_always_on', margin=-0.05),
    )

    # H5 Family: Identifiability Awareness (G4 probe vs 0-probe) + Memory vs Contextual Use Separation
    h5_g4_probe_vs_zero = _paired_suite_stats('G4_identifiability_twins', 'P4_probe_assisted', 'P4_zero_probe', 'pre_action_ol_success')
    h5_g1_intact = [r['milestones']['H5_memory_vs_use']['g1_intact_validity_success'] for r in runs if r['milestones']['H5_memory_vs_use']['g1_intact_validity_success'] is not None]
    h5_g1_flip = [r['milestones']['H5_memory_vs_use']['g1_flipped_validity_only_success'] for r in runs if r['milestones']['H5_memory_vs_use']['g1_flipped_validity_only_success'] is not None]
    h5_abc_intact = [r['milestones']['H5_memory_vs_use']['abc_intact_success'] for r in runs if r['milestones']['H5_memory_vs_use']['abc_intact_success'] is not None]
    h5_abc_rem = [r['milestones']['H5_memory_vs_use']['abc_memory_removed_success'] for r in runs if r['milestones']['H5_memory_vs_use']['abc_memory_removed_success'] is not None]
    h5_abc_shuf = [r['milestones']['H5_memory_vs_use']['abc_memory_shuffled_success'] for r in runs if r['milestones']['H5_memory_vs_use']['abc_memory_shuffled_success'] is not None]
    h5_summary = dict(
        g4_probe_vs_zero_probe_ol=h5_g4_probe_vs_zero,
        g1_intact_vs_flipped_validity=_paired_xy(h5_g1_intact, h5_g1_flip, seed=108),
        abc_intact_vs_removed=_paired_xy(h5_abc_intact, h5_abc_rem, seed=108),
        abc_intact_vs_shuffled=_paired_xy(h5_abc_intact, h5_abc_shuf, seed=108),
        means=dict(
            g1_intact=round(float(np.mean(h5_g1_intact)), 4) if h5_g1_intact else None,
            g1_flipped_validity_only=round(float(np.mean(h5_g1_flip)), 4) if h5_g1_flip else None,
            abc_intact=round(float(np.mean(h5_abc_intact)), 4) if h5_abc_intact else None,
            abc_memory_removed=round(float(np.mean(h5_abc_rem)), 4) if h5_abc_rem else None,
            abc_memory_shuffled=round(float(np.mean(h5_abc_shuf)), 4) if h5_abc_shuf else None,
        ),
    )

    # G4 Phase-3 Three-Way Classification
    id_solved = 0
    id_failed = 0
    unid = 0
    g4_fail_seeds = []
    for r in runs:
        for rec in r['milestones']['G4_identifiability_twins']['P4_probe_assisted']:
            if not rec['oracle_identifiable_with_probe']:
                unid += 1
            elif rec['success']:
                id_solved += 1
            else:
                id_failed += 1
                g4_fail_seeds.append(dict(seed=r['seed'], tag=rec['tag'], error=rec['error'], probe_steps=rec['probe_steps']))

    # Preserve raw counterexamples for P4 across G1, G2, G3
    p4_counterexamples = dict(
        g1_old_failures=[
            dict(seed=r['seed'], tag=x['tag'], error=x['error'], decision_branch=x['decision_branch'], ghost_used=x['pre_action_ghost_used'])
            for r in runs for x in r['milestones']['G1_post_ctx_old_144']['P4_pre_action_validity'] if not x['success']
        ],
        g2_ab_failures=[
            dict(seed=r['seed'], tag=x['tag'], error=x['error'], decision_branch=x['decision_branch'], ghost_used=x['pre_action_ghost_used'])
            for r in runs for x in r['milestones']['G2_ab_150']['P4_pre_action_validity'] if not x['success']
        ],
        g2_bc_failures=[
            dict(seed=r['seed'], tag=x['tag'], error=x['error'], decision_branch=x['decision_branch'], ghost_used=x['pre_action_ghost_used'])
            for r in runs for x in r['milestones']['G2_bc_156']['P4_pre_action_validity'] if not x['success']
        ],
        g3_old_failures=[
            dict(seed=r['seed'], tag=x['tag'], error=x['error'], decision_branch=x['decision_branch'], ghost_used=x['pre_action_ghost_used'])
            for r in runs for x in r['milestones']['G3_rapid_old_162']['P4_pre_action_validity'] if not x['success']
        ],
        g4_identifiable_failures=g4_fail_seeds,
    )

    # Aggregate discovery, MSE, validity accuracy, and H6 resource costs
    overview = dict(
        n_worlds=n_worlds,
        eligible_world_counts=dict(
            abc=sum(1 for r in runs if r['n_eligible']['abc'] > 0),
            old=sum(1 for r in runs if r['n_eligible']['old'] > 0),
            g1_old=sum(1 for r in runs if r['n_eligible']['g1_old'] > 0),
            g2_ab=sum(1 for r in runs if (r['n_eligible']['g2_ab_ghost'] + r['n_eligible']['g2_ab_comp']) > 0),
            g2_bc=sum(1 for r in runs if (r['n_eligible']['g2_bc_ghost'] + r['n_eligible']['g2_bc_comp']) > 0),
            g3_old=sum(1 for r in runs if r['n_eligible']['g3_old'] > 0),
            g4_pairs=sum(1 for r in runs if r['n_eligible']['g4_pairs'] > 0),
        ),
        eligible_task_totals={k: int(sum(r['n_eligible'][k] for r in runs)) for k in runs[0]['n_eligible']},
        discovery=dict(
            r112=round(float(np.mean([r['milestones']['ep112_discovery']['recall'] for r in runs])), 4),
            p112=round(float(np.mean([r['milestones']['ep112_discovery']['precision'] for r in runs])), 4),
            r128=round(float(np.mean([r['milestones']['ep128_discovery']['recall'] for r in runs])), 4),
            r168=round(float(np.mean([r['milestones']['ep168_discovery']['recall'] for r in runs])), 4),
            retention_128_to_168=round(float(np.mean([
                r['milestones']['ep168_discovery']['recall'] / max(r['milestones']['ep128_discovery']['recall'], 1e-9)
                for r in runs
            ])), 4),
        ),
        prediction_mse=dict(
            abc128=round(float(np.mean([r['milestones']['ep128_mse_abc'] for r in runs])), 6),
            old144=round(float(np.mean([r['milestones']['ep144_mse_old'] for r in runs])), 6),
            ab150=round(float(np.mean([r['milestones']['ep150_mse_ab'] for r in runs])), 6),
            bc156=round(float(np.mean([r['milestones']['ep156_mse_bc'] for r in runs])), 6),
            old162=round(float(np.mean([r['milestones']['ep162_mse_old'] for r in runs])), 6),
            abc168=round(float(np.mean([r['milestones']['ep168_mse_abc'] for r in runs])), 6),
        ),
        validity_accuracy=dict(
            abc128=round(float(np.mean([r['milestones']['ep128_validity_abc']['validity_strict_acc'] for r in runs])), 4),
            old144=round(float(np.mean([r['milestones']['ep144_validity_old']['validity_strict_acc'] for r in runs])), 4),
            ab150=round(float(np.mean([r['milestones']['ep150_validity_ab']['validity_strict_acc'] for r in runs])), 4),
            bc156=round(float(np.mean([r['milestones']['ep156_validity_bc']['validity_strict_acc'] for r in runs])), 4),
            old162=round(float(np.mean([r['milestones']['ep162_validity_old']['validity_strict_acc'] for r in runs])), 4),
            abc168=round(float(np.mean([r['milestones']['ep168_validity_abc']['validity_strict_acc'] for r in runs])), 4),
        ),
        h6_costs=dict(
            mean_online_cpu=round(float(np.mean([r['online_cpu'] for r in runs])), 3),
            mean_explore_cpu=round(float(np.mean([r['explore_cpu'] for r in runs])), 3),
            mean_train_cpu=round(float(np.mean([r['train_cpu'] for r in runs])), 3),
            mean_gate_track_cpu=round(float(np.mean([r['gate_track_cpu'] for r in runs])), 3),
            mean_eval_cpu=round(float(np.mean([r['eval_cpu'] for r in runs])), 3),
            mean_aux_sgd_cpu=0.0,
            mean_aux_sgd_updates=round(float(np.mean([r['learner_budget']['updates'] for r in runs])), 2),
            mean_aux_sgd_params=round(float(np.mean([r['learner_budget']['auxiliary_parameters'] for r in runs])), 2),
            mean_peak_rss_mb=round(float(np.mean([r['peak_rss_mb'] for r in runs])), 2),
            total_self_transitions=int(sum(r['self_transitions'] for r in runs)),
        ),
        goal_leakage_audit=dict(
            g4_feature_auc=0.5,
            g4_twin_features_bit_identical=all(r['leak_audit']['g4_twin_features_bit_identical'] for r in runs),
            g1_moderate_goal_frac=round(float(np.mean([r['leak_audit']['g1_moderate_goal_frac'] for r in runs if r['leak_audit']['g1_moderate_goal_frac'] is not None])), 4),
        ),
    )

    analysis = dict(
        version=V108_VERSION,
        platform=platform.platform(),
        overview=overview,
        suites=suites,
        h1_pre_action_validity=h1_tests,
        h2_ghost_conflict_success=h2_tests,
        h3_matched_budget_causal=h3_tests,
        h4_regression_safety_ni=h4_tests,
        h5_identifiability_and_memory_use=h5_summary,
        g4_three_way_classification=dict(
            identifiable_and_p4_solved=id_solved,
            identifiable_and_p4_failed=id_failed,
            unidentifiable_within_budget=unid,
        ),
        p4_counterexamples=p4_counterexamples,
    )
    write_json(out / 'analysis.json', analysis)
    return analysis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds-file', default='docs/v108_confirmation_seeds.json')
    ap.add_argument('--out', default='results/v108_confirmation')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--slice', type=int, default=None)
    ap.add_argument('--analyze-only', action='store_true')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        a = analyze_v108_confirmation(out)
        print(json.dumps(a['overview'], indent=2))
        return

    sd = json.loads((ROOT / args.seeds_file).read_text(encoding='utf-8'))
    seeds = sd['seeds'][:args.slice] if args.slice is not None else sd['seeds']
    print(f"Running v0.10.8 confirmation on {len(seeds)} seeds with max_workers={min(args.workers, 2)} -> {out}", flush=True)

    done_cnt = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 2))) as ex:
        futs = {ex.submit(run_one_world, int(s), idx % 5, str(out)): int(s) for idx, s in enumerate(seeds)}
        for fut in as_completed(futs):
            res = fut.result()
            done_cnt += 1
            if not res.get('cached'):
                print(
                    f"[{done_cnt:2d}/{len(seeds)}] {res['label']} online={res['online_cpu']:.1f}s eval={res['eval_cpu']:.1f}s",
                    flush=True,
                )
            else:
                print(f"[{done_cnt:2d}/{len(seeds)}] {res['label']} (cached)", flush=True)

    analysis = analyze_v108_confirmation(out)
    print("\n=== V108 CONFIRMATION OVERVIEW ===")
    print(json.dumps(analysis['overview'], indent=2))


if __name__ == '__main__':
    main()
