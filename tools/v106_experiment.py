"""Resumable CPU confirmation runner and environment-level statistical analyzer for ProtoMind v0.10.6.

Supports three frozen independent confirmation studies:
1. --study a_ctrl (N=36, 176 eps): Study A (identical-stream contextual gating confirmation
   at ep 144) + Study B-Controlled (multi-switch OLD->...->ABC->OLD->ABC@160->OLD@176) +
   Study C (planning-stage relation activation: always_on vs apply_nonplan_gate vs fallback).
2. --study b_onpolicy (seeds[:18], 176 eps): Closed-loop on-policy multi-switch confirmation
   comparing B_onpol_always_on, B_onpol_gated, and B_onpol_gated_probe (blind surprise/flip probe).
3. --study d2 (N=48, 75% vs 100%): High-power same-seed sample-efficiency confirmation of
   mscep_nsp_no_chain@75% (1,728 trans) vs balanced_pair_explore@100% (2,304 trans).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import ctypes
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_origin.representation import advance, initial
from track_b_v05.environment import Episode
from track_b_v10.experiment import body_hash
from track_b_v101.contextual_gate import (
    BlindContextualGate,
    ContextProbeExplorer,
    choose_with_gate,
    predict_single_step_gated,
)
from track_b_v101.experiment import (
    ROOT, SCHEDULE, ZERO_SHOT, POST,
    code_digest, file_hash, make, suite, execute, prediction, discovery, save, restore,
)
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind, sequences
from tools.v104_experiment import (
    _experience_hash, _collect_step_by_step, _spec_estimation_errors, _run_causal_controls, _paired_env_stats,
)
from tools.v105_experiment import BUDGET_CONFIGS, _eval_old_slot_only_mse
from tools.v106_dev_studies import (
    truth_active_slots,
    eval_regime_prediction,
    build_old_revisit_suite,
    execute_task_with_mode,
    compute_gate_audit,
)


V106_VERSION = 'v0.10.6-contextual-gate'

STUDY_A_CONDITIONS = (
    'A0_always_on',
    'A1_blind_recent_fit',
    'A2a_stale_random_fit',
    'A2b_all_off_nonplan',
)

STUDY_B_ONPOL_CONDITIONS = (
    'B_onpol_always_on',
    'B_onpol_gated',
    'B_onpol_gated_probe',
)

STUDY_D2_CONDITIONS = (
    'mscep_nsp_no_chain_75pct',
    'balanced_pair_explore_100pct',
)

MULTI_SWITCH_SCHEDULE = (
    ('old', 16), ('A', 32), ('B', 32), ('C', 32), ('ABC', 16),
    ('old', 16), ('ABC', 16), ('old', 16),
)
MULTI_SWITCH_TOTAL = 176
MULTI_SWITCH_MILESTONES = (16, 48, 80, 112, 128, 144, 160, 176)
MULTI_SWITCH_TRACE_EPS = (128, 130, 132, 136, 144, 146, 148, 152, 160, 162, 164, 168, 176)


def _peak_rss_kb():
    """Zero-overhead process peak working set (RSS) in KB (Windows/POSIX safe)."""
    try:
        if os.name == 'nt':
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ('cb', ctypes.c_ulong),
                    ('PageFaultCount', ctypes.c_ulong),
                    ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t),
                ]
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / 1024.0
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return 0.0


def _make_gate(condition, seed):
    if condition in ('A0_always_on', 'B_onpol_always_on'):
        return BlindContextualGate(mode='always_on', seed=seed)
    if condition in ('A1_blind_recent_fit', 'B_onpol_gated', 'B_onpol_gated_probe'):
        return BlindContextualGate(
            mode='blind_recent_fit',
            recent_n=4,
            decay=0.40,
            act_thresh=0.05,
            min_energy=0.003,
            on_alpha=0.55,
            off_alpha=0.25,
            on_ratio=0.55,
            off_ratio=1.15,
            cadence=1,
            seed=seed,
        )
    if condition == 'A2a_stale_random_fit':
        return BlindContextualGate(
            mode='stale_random_fit',
            recent_n=4,
            act_thresh=0.05,
            min_energy=0.003,
            on_alpha=0.55,
            off_alpha=0.25,
            on_ratio=0.55,
            off_ratio=1.15,
            cadence=1,
            seed=seed + 31,
        )
    if condition == 'A2b_all_off_nonplan':
        return BlindContextualGate(mode='all_off_nonplan', seed=seed)
    raise ValueError(f'Unknown gate condition: {condition}')


def _eval_false_deactivation_loss(learner, seed, sp, kind):
    """Evaluator-only diagnostic: MSE difference between current gate and oracle-active-only gate on `kind`."""
    mse_cur = eval_regime_prediction(learner, seed, sp, kind)
    active = truth_active_slots(sp, kind)
    orig_gate = dict(learner.slot_gate)
    try:
        for s in learner.discovered:
            learner.slot_gate[s] = 1.0 if s in active else 0.0
        mse_oracle_gate = eval_regime_prediction(learner, seed, sp, kind)
    finally:
        learner.slot_gate = orig_gate
    return dict(mse_current=mse_cur, mse_oracle_gate=mse_oracle_gate, excess_mse=mse_cur - mse_oracle_gate)


def _execute_old_suite_full(learner, seed, sp, old_suite, planning_gate_mode='always_on'):
    """Execute OLD revisit suite and record full trajectories for physical replay verification."""
    out = []
    gate_map = {int(s): float(learner.slot_gate.get(s, 1.0)) for s in learner.discovered}
    for task in old_suite:
        env = BlindWorld('old', task['reset_seed'], sp)
        env.reset()
        env.obs = np.array(task['start'][:6], copy=True)
        history = np.array(task['start'], copy=True)
        source, actions, actuals, preds = -1, [], [], []
        used_fb = False
        for remaining in range(task['horizon'], 0, -1):
            action, fb = choose_with_gate(
                learner, history, remaining, task['axis'], task['goal'],
                source=source, planning_gate_mode=planning_gate_mode,
            )
            used_fb = used_fb or fb
            step_override = None if (planning_gate_mode == 'always_on' or fb) else gate_map
            pred, target = predict_single_step_gated(
                learner, history[None], np.array([action]), np.array([source]), gate_override=step_override,
            )
            actual = env.step(action)
            actions.append(int(action))
            preds.append(pred[0].tolist())
            actuals.append(actual.tolist())
            history = advance(history, action, actual)
            source = int(target[0])
        err = float(abs(actual[task['axis']] - task['goal']))
        out.append(dict(
            tag=task['tag'],
            instance=int(task['instance']),
            world_kind='old',
            horizon=int(task['horizon']),
            axis=int(task['axis']),
            goal=float(task['goal']),
            tolerance=float(task['tolerance']),
            reset_seed=int(task['reset_seed']),
            start=task['start'].tolist(),
            oracle_best=float(task['oracle_best']),
            cf_no_old_best=float(task['cf_no_old_best']),
            eligible=bool(task['eligible']),
            opt_first_action=int(task['opt_first_action']),
            first_action_match=bool(actions[0] == task['opt_first_action']),
            planning_gate_mode=planning_gate_mode,
            used_fallback=bool(used_fb),
            success=bool(err <= task['tolerance']),
            error=err,
            regret=max(0.0, err - float(task['oracle_best'])),
            actions=actions,
            outcomes=actuals,
            predictions=preds,
        ))
    return out


def _execute_abc_suite_mode(learner, seed, sp, abc_suite, planning_gate_mode='always_on'):
    """Execute ABC suite with full trajectory logging for physical replay verification."""
    if planning_gate_mode == 'always_on':
        return [execute(learner, seed, t) for t in abc_suite]
    out = []
    gate_map = {int(s): float(learner.slot_gate.get(s, 1.0)) for s in learner.discovered}
    for task in abc_suite:
        env = BlindWorld('ABC', task['reset_seed'], sp, disable=task['disabled'])
        env.reset()
        env.obs = np.array(task['start'][:6], copy=True)
        history = np.array(task['start'], copy=True)
        source, actions, actuals, preds = -1, [], [], []
        used_fb = False
        for remaining in range(task['horizon'], 0, -1):
            action, fb = choose_with_gate(
                learner, history, remaining, task['axis'], task['goal'],
                source=source, planning_gate_mode=planning_gate_mode,
            )
            used_fb = used_fb or fb
            step_override = None if fb else gate_map
            pred, target = predict_single_step_gated(
                learner, history[None], np.array([action]), np.array([source]), gate_override=step_override,
            )
            actual = env.step(action)
            actions.append(int(action))
            preds.append(pred[0].tolist())
            actuals.append(actual.tolist())
            history = advance(history, action, actual)
            source = int(target[0])
        err = float(abs(actual[task['axis']] - task['goal']))
        out.append(dict(
            **{k: v for k, v in task.items() if k != 'start'},
            start=task['start'].tolist(),
            planning_gate_mode=planning_gate_mode,
            used_fallback=bool(used_fb),
            success=bool(err <= task['tolerance']),
            error=err,
            regret=max(0.0, err - float(task['oracle_best'])),
            actions=actions,
            outcomes=actuals,
            predictions=preds,
        ))
    return out


def _ensure_shared_stream(seed, index, out_dir):
    """Generate (or load & hash-verify) the exact shared 176-ep mscep_nsp_no_chain stream for Study A Controlled."""
    stream_dir = Path(out_dir) / 'streams'
    stream_dir.mkdir(parents=True, exist_ok=True)
    npz_path = stream_dir / f'stream_s{seed}.npz'
    sha_path = stream_dir / f'stream_s{seed}.sha256.json'
    if npz_path.exists() and sha_path.exists():
        meta = json.loads(sha_path.read_text())
        assert file_hash(npz_path) == meta['file_sha256'], f'stream file hash mismatch for {seed}'
        with np.load(npz_path) as d:
            eps = [
                Episode(f'e/{i}', d['history'][i], d['actions'][i], d['outcomes'][i])
                for i in range(len(d['actions']))
            ]
        assert _experience_hash(eps) == meta['experience_sha256']
        return eps, meta

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    learner = make('growth', index, seed + 7)
    explorer = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)
    flat = [kind for kind, cnt in MULTI_SWITCH_SCHEDULE for _ in range(cnt)]
    eps = []
    self_cnt = 0
    explore_cpu = 0.0
    for n, kind in enumerate(flat):
        ep, _, ecsec = _collect_step_by_step(kind, seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
        explore_cpu += ecsec
        self_cnt += int(np.sum(ep.actions[1:] == ep.actions[:-1]))
        learner.observe(ep)
        eps.append(ep)
    exp_sha = _experience_hash(eps)
    tmp = stream_dir / f'stream_s{seed}.tmp.npz'
    np.savez_compressed(
        tmp,
        history=np.stack([e.history for e in eps]),
        actions=np.stack([e.actions for e in eps]),
        outcomes=np.stack([e.outcomes for e in eps]),
    )
    tmp.replace(npz_path)
    meta = dict(
        seed=int(seed),
        episodes=len(eps),
        self_transitions=int(self_cnt),
        explore_cpu_seconds=round(float(explore_cpu), 4),
        experience_sha256=exp_sha,
        file_sha256=file_hash(npz_path),
    )
    write_json(sha_path, meta)
    return eps, meta


def run_study_a_ctrl_one(condition, seed, index, out):
    """Run one condition on the exact shared 176-ep stream for Study A + Study B-Controlled + Study C."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out)
    label = f's{seed}_{condition}'
    ckpt = out / 'checkpoints' / f'{label}.pt'
    result_path = out / 'runs' / f'{label}.json'
    lock = dict(
        version=V106_VERSION,
        study='a_ctrl',
        code_sha256=code_digest(),
        seed=int(seed),
        bootstrap=int(index),
        condition=condition,
        bootstrap_sha256=file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{index}.pt'),
        protocol=json.loads((ROOT / 'track_b_v101/protocol.json').read_text()),
    )
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if existing['lock'] != lock:
            raise ValueError(f'result lock mismatch for {label}')
        if existing['done'] == MULTI_SWITCH_TOTAL:
            return dict(label=label, study='a_ctrl', cached=True)

    shared_eps, stream_meta = _ensure_shared_stream(seed, index, out)
    sp = BlindWorldSpec(seed)
    old_suite = build_old_revisit_suite(seed, sp)
    abc_suite = suite(seed)
    flat = [kind for kind, cnt in MULTI_SWITCH_SCHEDULE for _ in range(cnt)]

    if ckpt.exists():
        state = restore(ckpt)
        if state['lock'] != lock:
            raise ValueError(f'resume lock mismatch for {label}')
    else:
        learner = make('growth', index, seed + 7)
        gate = _make_gate(condition, seed)
        state = dict(
            lock=lock,
            learner=learner,
            gate=gate,
            done=0,
            evaluations=[],
            switch_trace=[],
            body_sha256=body_hash(learner.base.model),
            gate_cpu_seconds=0.0,
            wall_seconds=0.0,
            total_cpu_seconds=0.0,
            peak_mem_kb=0.0,
        )
        state['evaluations'].append(dict(at=0, prediction=prediction(learner, seed), discovery=discovery(learner, seed)))

    learner = state['learner']
    gate = state['gate']
    began = perf_counter()
    began_cpu = process_time()

    for n in range(state['done'], MULTI_SWITCH_TOTAL):
        ep = shared_eps[n]
        learner.observe(ep)
        tg0 = process_time()
        gate.update(learner, ep_num=n + 1)
        state['gate_cpu_seconds'] += (process_time() - tg0)
        state['done'] = n + 1
        ep_num = n + 1

        if ep_num in MULTI_SWITCH_TRACE_EPS:
            state['switch_trace'].append(dict(
                ep=ep_num,
                regime=flat[n],
                old_mse=eval_regime_prediction(learner, seed, sp, 'old'),
                abc_mse=eval_regime_prediction(learner, seed, sp, 'ABC'),
                active_gates={str(k): float(v) for k, v in learner.slot_gate.items()},
            ))

        if ep_num in MULTI_SWITCH_MILESTONES:
            disc = discovery(learner, seed)
            ev = dict(
                at=ep_num,
                regime=flat[n],
                prediction=prediction(learner, seed),
                discovery=disc,
                spec_errors=_spec_estimation_errors(disc),
                active_gates={str(k): float(v) for k, v in learner.slot_gate.items()},
            )
            if ep_num in (16, 144, 176):
                ev['old_mse_decomp'] = _eval_old_slot_only_mse(learner, seed, sp)
            if ep_num in (128, 144, 160, 176):
                ev['oracle_gate_gap'] = _eval_false_deactivation_loss(learner, seed, sp, flat[n])
            if ep_num in (ZERO_SHOT, POST, 160):
                ev['plans'] = _execute_abc_suite_mode(learner, seed, sp, abc_suite, 'always_on')
                if condition in ('A0_always_on', 'A1_blind_recent_fit') and ep_num in (ZERO_SHOT, POST):
                    ev['negative_controls'] = _run_causal_controls(learner, seed)
                if condition == 'A1_blind_recent_fit':
                    ev['study_c_plans'] = dict(
                        apply_nonplan_gate=_execute_abc_suite_mode(learner, seed, sp, abc_suite, 'apply_nonplan_gate'),
                        reachability_fallback=_execute_abc_suite_mode(learner, seed, sp, abc_suite, 'gated_with_reachability_fallback'),
                    )
            if ep_num in (POST, 144, 176):
                ev['old_goals'] = _execute_old_suite_full(learner, seed, sp, old_suite, 'always_on')
                if condition in ('A0_always_on', 'A1_blind_recent_fit') and ep_num == 144:
                    ctrl = deepcopy(learner)
                    if str(sp.slot_old) in ctrl.net.blocks:
                        ctrl.net.blocks[str(sp.slot_old)].data.zero_()
                    ev['old_goals_remove_old'] = _execute_old_suite_full(ctrl, seed, sp, old_suite, 'always_on')
                if condition == 'A1_blind_recent_fit':
                    ev['study_c_old_goals'] = dict(
                        apply_nonplan_gate=_execute_old_suite_full(learner, seed, sp, old_suite, 'apply_nonplan_gate'),
                        reachability_fallback=_execute_old_suite_full(learner, seed, sp, old_suite, 'gated_with_reachability_fallback'),
                    )
            state['evaluations'].append(ev)
            if ep_num in (ZERO_SHOT, POST, 144, 176):
                save(out / 'checkpoints' / f'{label}_ep{ep_num}.pt', state)

        assert body_hash(learner.base.model) == state['body_sha256'], 'inherited backbone changed'
        if state['done'] % 16 == 0:
            save(ckpt, state)

    state['peak_mem_kb'] = max(float(state.get('peak_mem_kb', 0.0)), _peak_rss_kb())
    state['wall_seconds'] += perf_counter() - began
    state['total_cpu_seconds'] += (process_time() - began_cpu)
    save(ckpt, state)

    # Fit/hold audit for gate
    hold_ids = {e[4] for e in learner.hold}
    gate_fit_hold_disjoint = all(set(ids).isdisjoint(hold_ids) for ids in gate.audit_fit_only_ids)
    assert gate_fit_hold_disjoint, 'CRITICAL: gate accessed hold episodes!'

    audit_144 = compute_gate_audit(gate.history[:144], flat[:144], sp)
    audit_176 = compute_gate_audit(gate.history[:176], flat[:176], sp)

    budget = learner.budget()
    budget['real_transitions'] = MULTI_SWITCH_TOTAL * 16
    budget['stream_explore_cpu_seconds'] = stream_meta['explore_cpu_seconds']
    budget['gate_cpu_seconds'] = round(float(state['gate_cpu_seconds']), 4)
    budget['wall_seconds'] = round(float(state['wall_seconds']), 4)
    budget['total_cpu_seconds'] = round(float(state['total_cpu_seconds']), 4)
    budget['peak_mem_kb'] = round(float(state['peak_mem_kb']), 1)

    record = dict(
        lock=lock,
        done=state['done'],
        body_sha256=state['body_sha256'],
        experience_sha256=stream_meta['experience_sha256'],
        stream_self_transitions=stream_meta['self_transitions'],
        gate_fit_hold_disjoint=bool(gate_fit_hold_disjoint),
        host=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__),
        budget=budget,
        gate_audit_144=audit_144,
        gate_audit_176=audit_176,
        gate_history_compact=[
            dict(ep=h['ep'], fit_len=h['fit_len'], flips=h['flips'], gates=h['gates'])
            for h in gate.history
        ],
        switch_trace=state['switch_trace'],
        events=learner.events,
        evaluations=state['evaluations'],
        metadata=sp.metadata(),
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(result_path, record)
    return dict(label=label, study='a_ctrl', cached=False, total_cpu=budget['total_cpu_seconds'])


def run_study_b_onpol_one(condition, seed, index, out):
    """Run one closed-loop on-policy condition across 176-ep multi-switch schedule."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out)
    label = f's{seed}_{condition}'
    ckpt = out / 'checkpoints' / f'{label}.pt'
    result_path = out / 'runs' / f'{label}.json'
    lock = dict(
        version=V106_VERSION,
        study='b_onpolicy',
        code_sha256=code_digest(),
        seed=int(seed),
        bootstrap=int(index),
        condition=condition,
        bootstrap_sha256=file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{index}.pt'),
        protocol=json.loads((ROOT / 'track_b_v101/protocol.json').read_text()),
    )
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if existing['lock'] != lock:
            raise ValueError(f'result lock mismatch for {label}')
        if existing['done'] == MULTI_SWITCH_TOTAL:
            return dict(label=label, study='b_onpolicy', cached=True)

    sp = BlindWorldSpec(seed)
    old_suite = build_old_revisit_suite(seed, sp)
    abc_suite = suite(seed)
    flat = [kind for kind, cnt in MULTI_SWITCH_SCHEDULE for _ in range(cnt)]

    if ckpt.exists():
        state = restore(ckpt)
        if state['lock'] != lock:
            raise ValueError(f'resume lock mismatch for {label}')
    else:
        learner = make('growth', index, seed + 7)
        gate = _make_gate(condition, seed)
        if condition == 'B_onpol_gated_probe':
            explorer = ContextProbeExplorer(gate=gate, seed=seed, probe_boost=0.90, probe_horizon=6)
        else:
            explorer = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)
        state = dict(
            lock=lock,
            learner=learner,
            gate=gate,
            explorer=explorer,
            done=0,
            evaluations=[],
            switch_trace=[],
            raw=[],
            self_transitions=0,
            body_sha256=body_hash(learner.base.model),
            explore_cpu_seconds=0.0,
            gate_cpu_seconds=0.0,
            wall_seconds=0.0,
            total_cpu_seconds=0.0,
            peak_mem_kb=0.0,
        )
        state['evaluations'].append(dict(at=0, prediction=prediction(learner, seed), discovery=discovery(learner, seed)))

    learner = state['learner']
    gate = state['gate']
    explorer = state['explorer']
    if hasattr(explorer, 'gate'):
        explorer.gate = gate

    began = perf_counter()
    began_cpu = process_time()

    for n in range(state['done'], MULTI_SWITCH_TOTAL):
        ep, _, ecsec = _collect_step_by_step(flat[n], seed + 2000 + n * 53, n, sp, learner, explorer, length=16)
        state['explore_cpu_seconds'] += ecsec
        state['self_transitions'] += int(np.sum(ep.actions[1:] == ep.actions[:-1]))
        learner.observe(ep)
        tg0 = process_time()
        gate.update(learner, ep_num=n + 1)
        state['gate_cpu_seconds'] += (process_time() - tg0)
        state['raw'].append(ep)
        state['done'] = n + 1
        ep_num = n + 1

        if ep_num in MULTI_SWITCH_TRACE_EPS:
            state['switch_trace'].append(dict(
                ep=ep_num,
                regime=flat[n],
                old_mse=eval_regime_prediction(learner, seed, sp, 'old'),
                abc_mse=eval_regime_prediction(learner, seed, sp, 'ABC'),
                active_gates={str(k): float(v) for k, v in learner.slot_gate.items()},
            ))

        if ep_num in (16, ZERO_SHOT, POST, 144, 160, 176):
            disc = discovery(learner, seed)
            ev = dict(
                at=ep_num,
                regime=flat[n],
                prediction=prediction(learner, seed),
                discovery=disc,
                spec_errors=_spec_estimation_errors(disc),
                active_gates={str(k): float(v) for k, v in learner.slot_gate.items()},
            )
            if ep_num in (ZERO_SHOT, POST, 160):
                ev['plans'] = _execute_abc_suite_mode(learner, seed, sp, abc_suite, 'always_on')
            if ep_num in (POST, 144, 176):
                ev['old_goals'] = _execute_old_suite_full(learner, seed, sp, old_suite, 'always_on')
            if ep_num == 144:
                ctrl = deepcopy(learner)
                if str(sp.slot_old) in ctrl.net.blocks:
                    ctrl.net.blocks[str(sp.slot_old)].data.zero_()
                ev['old_goals_remove_old'] = _execute_old_suite_full(ctrl, seed, sp, old_suite, 'always_on')
            state['evaluations'].append(ev)
            if ep_num in (144, 176):
                save(out / 'checkpoints' / f'{label}_ep{ep_num}.pt', state)

        assert body_hash(learner.base.model) == state['body_sha256'], 'inherited backbone changed'
        if state['done'] % 16 == 0:
            save(ckpt, state)

    state['peak_mem_kb'] = max(float(state.get('peak_mem_kb', 0.0)), _peak_rss_kb())
    state['wall_seconds'] += perf_counter() - began
    state['total_cpu_seconds'] += (process_time() - began_cpu)
    save(ckpt, state)

    hold_ids = {e[4] for e in learner.hold}
    gate_fit_hold_disjoint = all(set(ids).isdisjoint(hold_ids) for ids in gate.audit_fit_only_ids)
    assert gate_fit_hold_disjoint, 'CRITICAL: gate accessed hold episodes!'
    assert state['self_transitions'] == 0, f'On-policy explorer emitted {state["self_transitions"]} self-transitions!'

    budget = learner.budget()
    budget['real_transitions'] = MULTI_SWITCH_TOTAL * 16
    budget['explore_cpu_seconds'] = round(float(state['explore_cpu_seconds']), 4)
    budget['gate_cpu_seconds'] = round(float(state['gate_cpu_seconds']), 4)
    budget['wall_seconds'] = round(float(state['wall_seconds']), 4)
    budget['total_cpu_seconds'] = round(float(state['total_cpu_seconds']), 4)
    budget['peak_mem_kb'] = round(float(state['peak_mem_kb']), 1)

    record = dict(
        lock=lock,
        done=state['done'],
        body_sha256=state['body_sha256'],
        experience_sha256=_experience_hash(state['raw']),
        self_transitions=int(state['self_transitions']),
        probe_triggers=int(getattr(explorer, 'probe_triggers', 0)),
        probe_episodes=int(getattr(explorer, 'probe_episodes', 0)),
        gate_fit_hold_disjoint=bool(gate_fit_hold_disjoint),
        host=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__),
        budget=budget,
        gate_audit_144=compute_gate_audit(gate.history[:144], flat[:144], sp),
        gate_audit_176=compute_gate_audit(gate.history[:176], flat[:176], sp),
        gate_history_compact=[
            dict(ep=h['ep'], fit_len=h['fit_len'], flips=h['flips'], gates=h['gates'])
            for h in gate.history
        ],
        switch_trace=state['switch_trace'],
        events=learner.events,
        evaluations=state['evaluations'],
        metadata=sp.metadata(),
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(result_path, record)
    return dict(label=label, study='b_onpolicy', cached=False, total_cpu=budget['total_cpu_seconds'])


def run_study_d2_one(condition, seed, index, out):
    """Run one condition for Study D2 same-seed 75% vs 100% sample efficiency confirmation."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if condition == 'mscep_nsp_no_chain_75pct':
        policy, budget_name = 'mscep_nsp_no_chain', '75pct_1728'
    elif condition == 'balanced_pair_explore_100pct':
        policy, budget_name = 'balanced_pair_explore', '100pct_2304'
    else:
        raise ValueError(condition)

    cfg = BUDGET_CONFIGS[budget_name]
    out = Path(out)
    label = f's{seed}_{condition}'
    ckpt = out / 'checkpoints' / f'{label}.pt'
    result_path = out / 'runs' / f'{label}.json'
    lock = dict(
        version=V106_VERSION,
        study='d2',
        budget_name=budget_name,
        code_sha256=code_digest(),
        seed=int(seed),
        bootstrap=int(index),
        condition=condition,
        bootstrap_sha256=file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{index}.pt'),
        protocol=json.loads((ROOT / 'track_b_v101/protocol.json').read_text()),
    )
    total_eps = cfg['total']
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if existing['lock'] != lock:
            raise ValueError(f'result lock mismatch for {label}')
        if existing['done'] == total_eps:
            return dict(label=label, study='d2', cached=True)

    sp = BlindWorldSpec(seed)
    flat = [kind for kind, cnt in cfg['schedule'] for _ in range(cnt)]
    zs_at, post_at = cfg['zero_shot'], cfg['post']

    if ckpt.exists():
        state = restore(ckpt)
        if state['lock'] != lock:
            raise ValueError(f'resume lock mismatch for {label}')
    else:
        learner = make('growth', index, seed + 7)
        explorer = CausalExcitationExplorer(policy=policy, seed=seed)
        state = dict(
            lock=lock,
            learner=learner,
            explorer=explorer,
            done=0,
            evaluations=[],
            raw=[],
            self_transitions=0,
            body_sha256=body_hash(learner.base.model),
            explore_cpu_seconds=0.0,
            wall_seconds=0.0,
            total_cpu_seconds=0.0,
            peak_mem_kb=0.0,
        )

    learner = state['learner']
    explorer = state['explorer']
    began = perf_counter()
    began_cpu = process_time()

    for n in range(state['done'], total_eps):
        ep, _, ecsec = _collect_step_by_step(flat[n], seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
        state['explore_cpu_seconds'] += ecsec
        state['self_transitions'] += int(np.sum(ep.actions[1:] == ep.actions[:-1]))
        learner.observe(ep)
        state['raw'].append(ep)
        state['done'] = n + 1
        ep_num = n + 1
        if ep_num in (zs_at, post_at, total_eps):
            disc = discovery(learner, seed)
            ev = dict(
                at=ep_num,
                prediction=prediction(learner, seed),
                discovery=disc,
                spec_errors=_spec_estimation_errors(disc),
            )
            if ep_num in (zs_at, post_at):
                ev['plans'] = [execute(learner, seed, t) for t in suite(seed)]
                save(out / 'checkpoints' / f'{label}_ep{ep_num}.pt', state)
            state['evaluations'].append(ev)
        assert body_hash(learner.base.model) == state['body_sha256'], 'inherited backbone changed'
        if state['done'] % 16 == 0:
            save(ckpt, state)

    state['peak_mem_kb'] = max(float(state.get('peak_mem_kb', 0.0)), _peak_rss_kb())
    state['wall_seconds'] += perf_counter() - began
    state['total_cpu_seconds'] += (process_time() - began_cpu)
    save(ckpt, state)

    budget = learner.budget()
    budget['real_transitions'] = total_eps * 16
    budget['explore_cpu_seconds'] = round(float(state['explore_cpu_seconds']), 4)
    budget['wall_seconds'] = round(float(state['wall_seconds']), 4)
    budget['total_cpu_seconds'] = round(float(state['total_cpu_seconds']), 4)
    budget['peak_mem_kb'] = round(float(state['peak_mem_kb']), 1)

    record = dict(
        lock=lock,
        done=state['done'],
        body_sha256=state['body_sha256'],
        experience_sha256=_experience_hash(state['raw']),
        self_transitions=int(state['self_transitions']),
        host=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__),
        budget=budget,
        events=learner.events,
        evaluations=state['evaluations'],
        metadata=sp.metadata(),
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(result_path, record)
    return dict(label=label, study='d2', cached=False, total_cpu=budget['total_cpu_seconds'])


# ------------------------------------------------------------------
# Environment-Level Statistical Analyzers (Holm-Bonferroni + NI + Effect Sizes)
# ------------------------------------------------------------------

def _holm_adjust(pvals_dict):
    items = sorted(pvals_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    prev = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, max(prev, (m - rank) * float(p)))
        adj[k] = round(val, 6)
        prev = val
    return adj


def _paired_xy(xs, ys, seed=106):
    diffs = [float(x) - float(y) for x, y in zip(xs, ys)]
    st = _paired_env_stats(diffs, seed=seed)
    sd = float(st.get('sd_diff', 0.0))
    st['cohen_d'] = round(float(st['mean_diff'] / sd), 4) if sd > 1e-12 else 0.0
    return st


def _paired_ni_stats(xs, ys, margin, seed=106, n_perm=50000):
    """Paired environment-level stats + one-sided non-inferiority test (H0: mean(x-y) <= margin)."""
    st = _paired_xy(xs, ys, seed=seed)
    diffs = np.asarray([float(x) - float(y) for x, y in zip(xs, ys)], dtype=np.float64)
    shifted = diffs - float(margin)
    obs = float(np.mean(shifted))
    rng = np.random.default_rng(seed + 77)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(shifted)))
    perm_means = (signs * shifted[None, :]).mean(axis=1)
    ni_p = float((np.sum(perm_means >= obs - 1e-12) + 1) / (n_perm + 1))
    st['margin'] = float(margin)
    st['ni_perm_p'] = round(ni_p, 6)
    st['ni_supported'] = bool(st['ci95_low'] > margin and ni_p < 0.025)
    return st


def _paired_upper_ni_stats(xs, ys, upper_margin, seed=106, n_perm=50000):
    """One-sided upper non-inferiority for lower-is-better errors (H0: mean(x-y) >= upper_margin)."""
    st = _paired_xy(xs, ys, seed=seed)
    diffs = np.asarray([float(x) - float(y) for x, y in zip(xs, ys)], dtype=np.float64)
    shifted = float(upper_margin) - diffs
    obs = float(np.mean(shifted))
    rng = np.random.default_rng(seed + 88)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(shifted)))
    perm_means = (signs * shifted[None, :]).mean(axis=1)
    ni_p = float((np.sum(perm_means >= obs - 1e-12) + 1) / (n_perm + 1))
    st['upper_margin'] = float(upper_margin)
    st['ni_perm_p'] = round(ni_p, 6)
    st['ni_supported'] = bool(st['ci95_high'] < upper_margin and ni_p < 0.025)
    return st


def _mean(vals):
    xs = [float(v) for v in vals if v is not None]
    return float(np.mean(xs)) if xs else None


def _elig_env_rate(plans):
    el = [p for p in plans if p.get('eligible')]
    return float(np.mean([int(p['success']) for p in el])) if el else None


def _elig_env_regret(plans):
    el = [p for p in plans if p.get('eligible')]
    return float(np.mean([float(p['regret']) for p in el])) if el else None


def analyze_study_a_ctrl(out_dir):
    out = Path(out_dir)
    rows = [json.loads(p.read_text()) for p in sorted((out / 'runs').glob('*.json'))]
    seeds = sorted({r['lock']['seed'] for r in rows})
    by_cond = {c: {} for c in STUDY_A_CONDITIONS}
    for r in rows:
        by_cond[r['lock']['condition']][r['lock']['seed']] = r

    def ev_at(r, ep):
        return next(e for e in r['evaluations'] if e['at'] == ep)

    def pred_kind(ev, kind):
        return next(p['mse'] for p in ev['prediction'] if p['kind'] == kind)

    summary = {}
    env_tables = {c: [] for c in STUDY_A_CONDITIONS}
    for c in STUDY_A_CONDITIONS:
        for s in seeds:
            r = by_cond[c][s]
            e16, e112, e128, e144, e160, e176 = (ev_at(r, k) for k in (16, 112, 128, 144, 160, 176))
            m128, m144, m176 = set(e128['discovery']['matched']), set(e144['discovery']['matched']), set(e176['discovery']['matched'])
            p112, p128, p160 = e112['plans'], e128['plans'], e160['plans']
            og128, og144, og176 = e128['old_goals'], e144['old_goals'], e176['old_goals']
            rec = dict(
                seed=s,
                r112=e112['discovery']['recall'],
                r128=e128['discovery']['recall'],
                prec112=e112['discovery']['precision'],
                fslot144=e144['discovery']['false_slot_approval_rate'],
                ret_128_144=(len(m128 & m144) / len(m128)) if m128 else None,
                ret_128_176=(len(m128 & m176) / len(m128)) if m128 else None,
                old16=pred_kind(e16, 'old'),
                old144=pred_kind(e144, 'old'),
                old144_slot_only=e144['old_mse_decomp']['mse_old_slot_only'],
                abc128=pred_kind(e128, 'ABC'),
                abc160=pred_kind(e160, 'ABC'),
                old176=pred_kind(e176, 'old'),
                zs_env=_elig_env_rate(p112),
                zs_regret=_elig_env_regret(p112),
                post_env=_elig_env_rate(p128),
                abc160_env=_elig_env_rate(p160),
                old128_env=_elig_env_rate(og128),
                old128_first=_mean([int(x['first_action_match']) for x in og128 if x['eligible']]),
                old144_env=_elig_env_rate(og144),
                old176_env=_elig_env_rate(og176),
                fa_old=r['gate_audit_144']['old_revisit_false_activation_rate'],
                fd_abc=r['gate_audit_144']['abc_false_deactivation_rate'],
                fa_all=r['gate_audit_144']['overall_false_activation_rate'],
                fd_all=r['gate_audit_144']['overall_false_deactivation_rate'],
                flips_slot=r['gate_audit_144']['flips_per_slot'],
                lag_old=r['gate_audit_144']['old_switch_half_off_lag_transitions'],
                lag_abc=r['gate_audit_144']['abc_switch_80pct_on_lag_transitions'],
                gate_cpu=r['budget']['gate_cpu_seconds'],
                tot_cpu=r['budget']['total_cpu_seconds'],
                peak_mem_kb=r['budget']['peak_mem_kb'],
            )
            env_tables[c].append(rec)

        tab = env_tables[c]
        # Aggregate task-level counts too
        el_abc_112 = [p for s in seeds for p in ev_at(by_cond[c][s], 112)['plans'] if p['eligible']]
        el_abc_128 = [p for s in seeds for p in ev_at(by_cond[c][s], 128)['plans'] if p['eligible']]
        el_old_144 = [p for s in seeds for p in ev_at(by_cond[c][s], 144)['old_goals'] if p['eligible']]
        unreach_112 = [p for s in seeds for p in ev_at(by_cond[c][s], 112)['plans'] if p['tag'] == 'unreachable']
        neg_ctrl = {}
        if c in ('A0_always_on', 'A1_blind_recent_fit'):
            for mode in ('remove', 'shuffle'):
                nc112 = [p for s in seeds for p in ev_at(by_cond[c][s], 112)['negative_controls'][mode] if p['eligible']]
                nc128 = [p for s in seeds for p in ev_at(by_cond[c][s], 128)['negative_controls'][mode] if p['eligible']]
                neg_ctrl[f'{mode}_112'] = float(np.mean([int(p['success']) for p in nc112])) if nc112 else None
                neg_ctrl[f'{mode}_128'] = float(np.mean([int(p['success']) for p in nc128])) if nc128 else None
            ro144 = [p for s in seeds for p in ev_at(by_cond[c][s], 144)['old_goals_remove_old'] if p['eligible']]
            neg_ctrl['old_remove_old_144'] = float(np.mean([int(p['success']) for p in ro144])) if ro144 else None

        summary[c] = dict(
            n_envs=len(seeds),
            recall_112=_mean([x['r112'] for x in tab]),
            recall_128=_mean([x['r128'] for x in tab]),
            precision_112=_mean([x['prec112'] for x in tab]),
            false_slot_144=_mean([x['fslot144'] for x in tab]),
            ret_128_144=_mean([x['ret_128_144'] for x in tab]),
            ret_128_176=_mean([x['ret_128_176'] for x in tab]),
            old_mse_16=_mean([x['old16'] for x in tab]),
            old_mse_144=_mean([x['old144'] for x in tab]),
            old_mse_144_median=float(np.median([x['old144'] for x in tab])),
            old_mse_144_slot_only=_mean([x['old144_slot_only'] for x in tab]),
            abc_mse_128=_mean([x['abc128'] for x in tab]),
            abc_mse_160=_mean([x['abc160'] for x in tab]),
            old_mse_176=_mean([x['old176'] for x in tab]),
            zs_env_success=_mean([x['zs_env'] for x in tab]),
            zs_task_success=float(np.mean([int(p['success']) for p in el_abc_112])) if el_abc_112 else None,
            zs_regret=_mean([x['zs_regret'] for x in tab]),
            post_env_success=_mean([x['post_env'] for x in tab]),
            post_task_success=float(np.mean([int(p['success']) for p in el_abc_128])) if el_abc_128 else None,
            abc160_env_success=_mean([x['abc160_env'] for x in tab]),
            old128_zero_learn_env=_mean([x['old128_env'] for x in tab]),
            old128_zero_learn_first=_mean([x['old128_first'] for x in tab]),
            old144_env_success=_mean([x['old144_env'] for x in tab]),
            old144_task_success=float(np.mean([int(p['success']) for p in el_old_144])) if el_old_144 else None,
            old176_env_success=_mean([x['old176_env'] for x in tab]),
            n_abc_elig_envs=sum(1 for x in tab if x['zs_env'] is not None),
            n_abc_elig_tasks=len(el_abc_112),
            n_old_elig_envs=sum(1 for x in tab if x['old144_env'] is not None),
            n_old_elig_tasks=len(el_old_144),
            unreachable_false_success=float(np.mean([int(p['success']) for p in unreach_112])) if unreach_112 else 0.0,
            negative_controls=neg_ctrl,
            fa_old=_mean([x['fa_old'] for x in tab]),
            fd_abc=_mean([x['fd_abc'] for x in tab]),
            fa_all=_mean([x['fa_all'] for x in tab]),
            fd_all=_mean([x['fd_all'] for x in tab]),
            flips_per_slot=_mean([x['flips_slot'] for x in tab]),
            lag_old_transitions=_mean([x['lag_old'] for x in tab]),
            lag_abc_transitions=_mean([x['lag_abc'] for x in tab]),
            gate_cpu_sec=_mean([x['gate_cpu'] for x in tab]),
            total_cpu_sec=_mean([x['tot_cpu'] for x in tab]),
            peak_mem_kb=_mean([x['peak_mem_kb'] for x in tab]),
        )

    # Paired comparisons for pre-registered Study A hypotheses
    t0 = env_tables['A0_always_on']
    t1 = env_tables['A1_blind_recent_fit']
    t2a = env_tables['A2a_stale_random_fit']
    t2b = env_tables['A2b_all_off_nonplan']

    def _log10_list(xs):
        return [float(np.log10(x + 1e-6)) for x in xs]

    p1_old144_diff = _paired_xy([x['old144'] for x in t1], [x['old144'] for x in t0], seed=1061)
    p1_old144_log10 = _paired_xy(_log10_list([x['old144'] for x in t1]), _log10_list([x['old144'] for x in t0]), seed=1062)
    p1_vs_a2a_log10 = _paired_xy(_log10_list([x['old144'] for x in t1]), _log10_list([x['old144'] for x in t2a]), seed=1063)
    p1_vs_a2b_log10 = _paired_xy(_log10_list([x['old144'] for x in t1]), _log10_list([x['old144'] for x in t2b]), seed=1064)
    p1_holm = _holm_adjust(dict(vs_A0_log10=p1_old144_log10['perm_p_two_sided'], vs_A2a_log10=p1_vs_a2a_log10['perm_p_two_sided']))

    p1_old176_diff = _paired_xy([x['old176'] for x in t1], [x['old176'] for x in t0], seed=1065)
    p1_old176_log10 = _paired_xy(_log10_list([x['old176'] for x in t1]), _log10_list([x['old176'] for x in t0]), seed=1066)

    p2_r112_ni = _paired_ni_stats([x['r112'] for x in t1], [x['r112'] for x in t0], margin=-0.03, seed=1067)
    p2_r128_ni = _paired_ni_stats([x['r128'] for x in t1], [x['r128'] for x in t0], margin=-0.03, seed=1068)
    p2_abc128_ni = _paired_upper_ni_stats([x['abc128'] for x in t1], [x['abc128'] for x in t0], upper_margin=0.0010, seed=1069)
    p2_abc128_vs_a2a = _paired_xy([x['abc128'] for x in t1], [x['abc128'] for x in t2a], seed=1070)
    p2_abc128_vs_a2b = _paired_xy([x['abc128'] for x in t1], [x['abc128'] for x in t2b], seed=1071)

    # Study C summary from A1_blind_recent_fit
    study_c = {}
    for ep_k, label_k in ((112, 'zs_112'), (128, 'post_128'), (160, 'abc_160')):
        study_c[label_k] = dict(
            always_on=_mean([_elig_env_rate(ev_at(by_cond['A1_blind_recent_fit'][s], ep_k)['plans']) for s in seeds]),
            apply_nonplan_gate=_mean([_elig_env_rate(ev_at(by_cond['A1_blind_recent_fit'][s], ep_k)['study_c_plans']['apply_nonplan_gate']) for s in seeds]),
            reachability_fallback=_mean([_elig_env_rate(ev_at(by_cond['A1_blind_recent_fit'][s], ep_k)['study_c_plans']['reachability_fallback']) for s in seeds]),
        )
    for ep_k, label_k in ((128, 'old_zero_learn_128'), (144, 'old_144'), (176, 'old_176')):
        study_c[label_k] = dict(
            always_on=_mean([_elig_env_rate(ev_at(by_cond['A1_blind_recent_fit'][s], ep_k)['old_goals']) for s in seeds]),
            apply_nonplan_gate=_mean([_elig_env_rate(ev_at(by_cond['A1_blind_recent_fit'][s], ep_k)['study_c_old_goals']['apply_nonplan_gate']) for s in seeds]),
            reachability_fallback=_mean([_elig_env_rate(ev_at(by_cond['A1_blind_recent_fit'][s], ep_k)['study_c_old_goals']['reachability_fallback']) for s in seeds]),
        )

    # Switch dynamics trace averaged across N seeds
    switch_curve = {}
    for ep_k in MULTI_SWITCH_TRACE_EPS:
        switch_curve[str(ep_k)] = {}
        for c in STUDY_A_CONDITIONS:
            pts = [next(x for x in by_cond[c][s]['switch_trace'] if x['ep'] == ep_k) for s in seeds]
            switch_curve[str(ep_k)][c] = dict(
                old_mse=_mean([p['old_mse'] for p in pts]),
                abc_mse=_mean([p['abc_mse'] for p in pts]),
            )

    analysis = dict(
        study='a_ctrl',
        n_envs=len(seeds),
        summary=summary,
        paired_comparisons=dict(
            P1_old144_diff_A1_vs_A0=p1_old144_diff,
            P1_old144_log10_A1_vs_A0=p1_old144_log10,
            P1_old144_log10_A1_vs_A2a=p1_vs_a2a_log10,
            P1_old144_log10_A1_vs_A2b=p1_vs_a2b_log10,
            P1_holm_adjusted=p1_holm,
            B_ctrl_old176_diff_A1_vs_A0=p1_old176_diff,
            B_ctrl_old176_log10_A1_vs_A0=p1_old176_log10,
            P2_r112_ni_A1_vs_A0=p2_r112_ni,
            P2_r128_ni_A1_vs_A0=p2_r128_ni,
            P2_abc128_upper_ni_A1_vs_A0=p2_abc128_ni,
            P2_abc128_A1_vs_A2a=p2_abc128_vs_a2a,
            P2_abc128_A1_vs_A2b=p2_abc128_vs_a2b,
        ),
        study_c_planning=study_c,
        switch_curve=switch_curve,
    )
    write_json(out / 'analysis.json', analysis)
    return analysis


def analyze_study_b_onpol(out_dir):
    out = Path(out_dir)
    rows = [json.loads(p.read_text()) for p in sorted((out / 'runs').glob('*.json'))]
    seeds = sorted({r['lock']['seed'] for r in rows})
    by_cond = {c: {} for c in STUDY_B_ONPOL_CONDITIONS}
    for r in rows:
        by_cond[r['lock']['condition']][r['lock']['seed']] = r

    def ev_at(r, ep):
        return next(e for e in r['evaluations'] if e['at'] == ep)

    def pred_kind(ev, kind):
        return next(p['mse'] for p in ev['prediction'] if p['kind'] == kind)

    summary = {}
    env_tab = {c: [] for c in STUDY_B_ONPOL_CONDITIONS}
    for c in STUDY_B_ONPOL_CONDITIONS:
        for s in seeds:
            r = by_cond[c][s]
            e112, e128, e144, e160, e176 = (ev_at(r, k) for k in (112, 128, 144, 160, 176))
            m128, m176 = set(e128['discovery']['matched']), set(e176['discovery']['matched'])
            env_tab[c].append(dict(
                seed=s,
                r112=e112['discovery']['recall'],
                r128=e128['discovery']['recall'],
                r176=e176['discovery']['recall'],
                ret_128_176=(len(m128 & m176) / len(m128)) if m128 else None,
                old144=pred_kind(e144, 'old'),
                abc128=pred_kind(e128, 'ABC'),
                abc160=pred_kind(e160, 'ABC'),
                old176=pred_kind(e176, 'old'),
                zs_env=_elig_env_rate(e112['plans']),
                post_env=_elig_env_rate(e128['plans']),
                abc160_env=_elig_env_rate(e160['plans']),
                old144_env=_elig_env_rate(e144['old_goals']),
                old176_env=_elig_env_rate(e176['old_goals']),
                old_rm=_elig_env_rate(e144['old_goals_remove_old']),
                fa_old=r['gate_audit_144']['old_revisit_false_activation_rate'],
                fd_abc=r['gate_audit_144']['abc_false_deactivation_rate'],
                flips=r['gate_audit_176']['flips_per_slot'],
                probe_eps=r['probe_episodes'],
                tot_cpu=r['budget']['total_cpu_seconds'],
            ))
        tab = env_tab[c]
        summary[c] = dict(
            n_envs=len(seeds),
            recall_112=_mean([x['r112'] for x in tab]),
            recall_128=_mean([x['r128'] for x in tab]),
            recall_176=_mean([x['r176'] for x in tab]),
            ret_128_176=_mean([x['ret_128_176'] for x in tab]),
            old_mse_144=_mean([x['old144'] for x in tab]),
            abc_mse_128=_mean([x['abc128'] for x in tab]),
            abc_mse_160=_mean([x['abc160'] for x in tab]),
            old_mse_176=_mean([x['old176'] for x in tab]),
            zs_env_success=_mean([x['zs_env'] for x in tab]),
            post_env_success=_mean([x['post_env'] for x in tab]),
            abc160_env_success=_mean([x['abc160_env'] for x in tab]),
            old144_env_success=_mean([x['old144_env'] for x in tab]),
            old176_env_success=_mean([x['old176_env'] for x in tab]),
            old144_remove_old=_mean([x['old_rm'] for x in tab]),
            fa_old=_mean([x['fa_old'] for x in tab]),
            fd_abc=_mean([x['fd_abc'] for x in tab]),
            flips_per_slot=_mean([x['flips'] for x in tab]),
            probe_episodes=_mean([x['probe_eps'] for x in tab]),
            total_cpu_sec=_mean([x['tot_cpu'] for x in tab]),
        )

    def _log10_list(xs):
        return [float(np.log10(x + 1e-6)) for x in xs]

    t_base = env_tab['B_onpol_always_on']
    t_gate = env_tab['B_onpol_gated']
    t_probe = env_tab['B_onpol_gated_probe']

    analysis = dict(
        study='b_onpolicy',
        n_envs=len(seeds),
        summary=summary,
        paired_comparisons=dict(
            gated_vs_base_old144_log10=_paired_xy(_log10_list([x['old144'] for x in t_gate]), _log10_list([x['old144'] for x in t_base]), seed=2061),
            gated_vs_base_old176_log10=_paired_xy(_log10_list([x['old176'] for x in t_gate]), _log10_list([x['old176'] for x in t_base]), seed=2062),
            probe_vs_base_old144_log10=_paired_xy(_log10_list([x['old144'] for x in t_probe]), _log10_list([x['old144'] for x in t_base]), seed=2063),
            probe_vs_base_old176_log10=_paired_xy(_log10_list([x['old176'] for x in t_probe]), _log10_list([x['old176'] for x in t_base]), seed=2064),
            probe_vs_gated_abc160_diff=_paired_xy([x['abc160'] for x in t_probe], [x['abc160'] for x in t_gate], seed=2065),
            probe_vs_gated_old176_diff=_paired_xy([x['old176'] for x in t_probe], [x['old176'] for x in t_gate], seed=2066),
            probe_vs_base_r112=_paired_xy([x['r112'] for x in t_probe], [x['r112'] for x in t_base], seed=2067),
        ),
    )
    write_json(out / 'analysis.json', analysis)
    return analysis


def analyze_study_d2(out_dir):
    out = Path(out_dir)
    rows = [json.loads(p.read_text()) for p in sorted((out / 'runs').glob('*.json'))]
    seeds = sorted({r['lock']['seed'] for r in rows})
    by_cond = {c: {} for c in STUDY_D2_CONDITIONS}
    for r in rows:
        by_cond[r['lock']['condition']][r['lock']['seed']] = r

    tab = {c: [] for c in STUDY_D2_CONDITIONS}
    for c, zs_ep, post_ep in (
        ('mscep_nsp_no_chain_75pct', 84, 96),
        ('balanced_pair_explore_100pct', 112, 128),
    ):
        for s in seeds:
            r = by_cond[c][s]
            ez = next(e for e in r['evaluations'] if e['at'] == zs_ep)
            ep = next(e for e in r['evaluations'] if e['at'] == post_ep)
            tab[c].append(dict(
                seed=s,
                r_zs=ez['discovery']['recall'],
                r_post=ep['discovery']['recall'],
                prec_zs=ez['discovery']['precision'],
                zs_env=_elig_env_rate(ez['plans']),
                post_env=_elig_env_rate(ep['plans']),
                tot_cpu=r['budget']['total_cpu_seconds'],
                peak_mem_kb=r['budget']['peak_mem_kb'],
            ))

    t75 = tab['mscep_nsp_no_chain_75pct']
    t100 = tab['balanced_pair_explore_100pct']
    summary = {}
    for c in STUDY_D2_CONDITIONS:
        summary[c] = dict(
            n_envs=len(seeds),
            r_zs=_mean([x['r_zs'] for x in tab[c]]),
            r_post=_mean([x['r_post'] for x in tab[c]]),
            prec_zs=_mean([x['prec_zs'] for x in tab[c]]),
            zs_env=_mean([x['zs_env'] for x in tab[c]]),
            post_env=_mean([x['post_env'] for x in tab[c]]),
            total_cpu_sec=_mean([x['tot_cpu'] for x in tab[c]]),
            peak_mem_kb=_mean([x['peak_mem_kb'] for x in tab[c]]),
        )
    analysis = dict(
        study='d2',
        n_envs=len(seeds),
        summary=summary,
        paired_comparisons=dict(
            r_zs_ni_margin_5p=_paired_ni_stats([x['r_zs'] for x in t75], [x['r_zs'] for x in t100], margin=-0.05, seed=3061),
            r_post_ni_margin_5p=_paired_ni_stats([x['r_post'] for x in t75], [x['r_post'] for x in t100], margin=-0.05, seed=3062),
            total_cpu_diff=_paired_xy([x['tot_cpu'] for x in t75], [x['tot_cpu'] for x in t100], seed=3063),
        ),
    )
    write_json(out / 'analysis.json', analysis)
    return analysis


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--study', choices=['a_ctrl', 'b_onpolicy', 'd2'], required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--seed-file')
    p.add_argument('--seed-slice', type=int, default=None)
    p.add_argument('--freeze-file', default='docs/v106_confirmation_freeze.json')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--analyze-only', action='store_true')
    args = p.parse_args()

    out = Path(args.out)
    if args.analyze_only:
        fn = {'a_ctrl': analyze_study_a_ctrl, 'b_onpolicy': analyze_study_b_onpol, 'd2': analyze_study_d2}[args.study]
        res = fn(out)
        print(json.dumps(res['summary'], indent=2))
        return

    seeds = args.seeds
    if args.seed_file:
        sd = json.loads(Path(args.seed_file).read_text())
        fp = ROOT / args.freeze_file
        fr = json.loads(fp.read_text())
        assert sd['frozen_code_sha256'] == fr['code_sha256'] == code_digest(), 'frozen code changed!'
        assert sd['freeze_sha256'] == file_hash(fp), 'freeze file hash mismatch!'
        seeds = sd['seeds'][:args.seed_slice] if args.seed_slice is not None else sd['seeds']
    if not seeds:
        p.error('provide --seeds or --seed-file')

    if args.study == 'a_ctrl':
        # Pre-generate shared streams cleanly (seed-by-seed on 2 workers) so conditions read identical .npz without race
        with ProcessPoolExecutor(max_workers=min(args.workers, 2)) as ex:
            sfuts = {ex.submit(_ensure_shared_stream, s, i % 5, str(out)): s for i, s in enumerate(seeds)}
            for fut in as_completed(sfuts):
                _, meta = fut.result()
                print(json.dumps(dict(stream_ready=meta['seed'], sha=meta['experience_sha256'][:12])), flush=True)
        jobs = [(c, s, i % 5, str(out)) for i, s in enumerate(seeds) for c in STUDY_A_CONDITIONS]
        worker_fn = run_study_a_ctrl_one
    elif args.study == 'b_onpolicy':
        jobs = [(c, s, i % 5, str(out)) for i, s in enumerate(seeds) for c in STUDY_B_ONPOL_CONDITIONS]
        worker_fn = run_study_b_onpol_one
    else:
        jobs = [(c, s, i % 5, str(out)) for i, s in enumerate(seeds) for c in STUDY_D2_CONDITIONS]
        worker_fn = run_study_d2_one

    with ProcessPoolExecutor(max_workers=min(args.workers, 2)) as ex:
        futs = [ex.submit(worker_fn, *job) for job in jobs]
        for fut in as_completed(futs):
            print(json.dumps(fut.result()), flush=True)

    fn = {'a_ctrl': analyze_study_a_ctrl, 'b_onpolicy': analyze_study_b_onpol, 'd2': analyze_study_d2}[args.study]
    res = fn(out)
    print(f"Analysis saved to {out / 'analysis.json'}", flush=True)


if __name__ == '__main__':
    main()
