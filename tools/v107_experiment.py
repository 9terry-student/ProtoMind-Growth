"""Resumable CPU confirmation runner and environment-level statistical analyzer for ProtoMind v0.10.7.

Runs unified frozen confirmation (N=48 fresh worlds, 208 eps, 5 conditions = 240 runs):
- A0_always_on        (mscep_nsp_no_chain + always_on gate; identical stream with A1)
- A1_recent_fit       (mscep_nsp_no_chain + BlindContextualGate; identical stream with A0)
- A2_broad_probe      (ContextProbeExplorer + BlindContextualGate; v0.10.6 broad probe baseline)
- A3_targeted         (TargetedVerifierExplorer + TargetedContextVerifier + BlindContextualGate)
- A4_matched_random   (TargetedVerifierExplorer[matched_budget_random] + BlindContextualGate)

Schedule (208 eps = 3,328 transitions):
  old(16) -> A(32) -> B(32) -> C(32) -> ABC(16) -> old(16) -> ABC(16) -> old(16) -> AB(10) -> BC(12) -> old(10)

Evaluates Studies A, B, C (ExecutionFeedbackPlanner: Open-loop ZS vs Always-on vs Apply-gate vs
Reachability-Fallback vs Execution-Feedback), and D1 (partial-overlap AB/BC + irregular lengths).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import ctypes
import json
import os
import platform
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v10.experiment import body_hash
from track_b_v101.contextual_gate import BlindContextualGate, ContextProbeExplorer
from track_b_v101.exec_feedback_planner import execute_with_feedback_planner
from track_b_v101.experiment import (
    ROOT, ZERO_SHOT, POST,
    code_digest, file_hash, make, suite, discovery, prediction, save, restore,
)
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.targeted_verifier import TargetedContextVerifier, TargetedVerifierExplorer
from track_b_v101.worlds import BlindWorld, BlindWorldSpec
from tools.v104_experiment import _experience_hash, _spec_estimation_errors, _run_causal_controls, _paired_env_stats
from tools.v105_experiment import _eval_old_slot_only_mse
from tools.v106_dev_studies import (
    PartialSwitchBlindWorld,
    eval_regime_prediction,
    build_old_revisit_suite,
    compute_gate_audit,
)
from tools.v106_experiment import _holm_adjust, _paired_xy, _paired_ni_stats, _paired_upper_ni_stats, _mean
from tools.v107_dev_suite import EXTENDED_SCHEDULE_208, EXTENDED_TOTAL, collect_step_by_step_ext


V107_VERSION = 'v0.10.7-targeted-exec-fb'

V107_CONDITIONS = (
    'A0_always_on',
    'A1_recent_fit',
    'A2_broad_probe',
    'A3_targeted',
    'A4_matched_random',
)

V107_MILESTONES = (16, 48, 80, 112, 128, 144, 160, 176, 186, 198, 208)
V107_TRACE_EPS = (128, 130, 132, 136, 144, 146, 148, 152, 160, 162, 164, 168, 176, 180, 186, 192, 198, 202, 208)
STUDY_C_MODES = (
    'C0_open_loop_zs',
    'C0_always_on',
    'C1_apply_nonplan_gate',
    'C2_reachability_fallback',
    'C3_exec_feedback',
)


def _peak_rss_mb_64():
    """Zero-overhead 64-bit Windows/POSIX process peak RSS in MB (fixes v0.10.6 restype bug)."""
    try:
        if os.name == 'nt':
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
                ]
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


def _build_components(condition, seed):
    if condition == 'A0_always_on':
        gate = BlindContextualGate(mode='always_on', seed=seed)
        return gate, None, CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)
    gate = BlindContextualGate(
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
    if condition == 'A1_recent_fit':
        return gate, None, CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)
    if condition == 'A2_broad_probe':
        return gate, None, ContextProbeExplorer(gate=gate, seed=seed, probe_boost=0.90, probe_horizon=6)
    verifier = TargetedContextVerifier(
        gate=gate,
        stale_fit_eps_off=7,
        stale_fit_eps_on=9,
        act_thresh=0.05,
        min_active_margin=0.06,
        max_ep_targets=2,
        window_eps=16,
        max_probes_per_window=5,
        shift_cooldown_eps=4,
        seed=seed,
    )
    mode = 'targeted' if condition == 'A3_targeted' else 'matched_budget_random'
    explorer = TargetedVerifierExplorer(
        verifier=verifier,
        mode=mode,
        seed=seed,
        target_bonus=18.0,
        max_steered_steps_per_ep=4,
    )
    return gate, verifier, explorer


def _exec_suite_logged(learner, sp, tasks, world_kind, mode):
    out = []
    for t in tasks:
        env = BlindWorld(world_kind, t['reset_seed'], sp, disable=t.get('disabled', ()))
        env.reset()
        env.obs = np.array(t['start'][:6], dtype=np.float32, copy=True)
        res = execute_with_feedback_planner(
            learner, env, t['start'], t['horizon'], t['axis'], t['goal'],
            tolerance=t['tolerance'], mode=mode,
        )
        rec = dict(
            tag=t['tag'],
            instance=int(t['instance']),
            world_kind=world_kind,
            horizon=int(t['horizon']),
            axis=int(t['axis']),
            goal=float(t['goal']),
            tolerance=float(t['tolerance']),
            reset_seed=int(t['reset_seed']),
            start=t['start'].tolist(),
            oracle_best=float(t['oracle_best']),
            eligible=bool(t['eligible']),
            disabled=list(t.get('disabled', ())),
        )
        if 'cf_best' in t:
            rec['cf_best'] = dict(t['cf_best'])
        if 'opt_first_action' in t:
            rec['opt_first_action'] = int(t['opt_first_action'])
            rec['first_action_match'] = bool(res['actions'][0] == t['opt_first_action'])
        rec.update(res)
        rec['regret'] = max(0.0, float(res['error']) - float(t['oracle_best']))
        out.append(rec)
    return out


def run_one(condition, seed, index, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out)
    label = f's{seed}_{condition}'
    ckpt = out / 'checkpoints' / f'{label}.pt'
    result_path = out / 'runs' / f'{label}.json'
    lock = dict(
        version=V107_VERSION,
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
        if existing['done'] == EXTENDED_TOTAL:
            return dict(label=label, cached=True)

    sp = BlindWorldSpec(seed)
    abc_suite = suite(seed)
    old_suite = build_old_revisit_suite(seed, sp)
    flat = [k for k, cnt in EXTENDED_SCHEDULE_208 for _ in range(cnt)]

    if ckpt.exists():
        state = restore(ckpt)
        if state['lock'] != lock:
            raise ValueError(f'resume lock mismatch for {label}')
    else:
        learner = make('growth', index, seed + 7)
        gate, verifier, explorer = _build_components(condition, seed)
        state = dict(
            lock=lock,
            learner=learner,
            gate=gate,
            verifier=verifier,
            explorer=explorer,
            done=0,
            evaluations=[],
            switch_trace=[],
            raw=[],
            self_transitions=0,
            body_sha256=body_hash(learner.base.model),
            explore_cpu_seconds=0.0,
            gate_verify_cpu_seconds=0.0,
            core_train_cpu_seconds=0.0,
            eval_cpu_seconds=0.0,
            wall_seconds=0.0,
            peak_rss_mb=0.0,
        )
        state['evaluations'].append(dict(at=0, prediction=prediction(learner, seed), discovery=discovery(learner, seed)))

    learner = state['learner']
    gate = state['gate']
    verifier = state['verifier']
    explorer = state['explorer']
    if hasattr(explorer, 'gate'):
        explorer.gate = gate
    if hasattr(explorer, 'verifier'):
        explorer.verifier = verifier
    if verifier is not None:
        verifier.gate = gate

    began_wall = perf_counter()

    for n in range(state['done'], EXTENDED_TOTAL):
        kind = flat[n]
        ep, _, ecsec = collect_step_by_step_ext(kind, seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
        state['explore_cpu_seconds'] += ecsec
        state['self_transitions'] += int(np.sum(ep.actions[1:] == ep.actions[:-1]))

        t_obs0 = process_time()
        learner.observe(ep)
        state['core_train_cpu_seconds'] += (process_time() - t_obs0)

        t_g0 = process_time()
        gate.update(learner, ep_num=n + 1)
        if verifier is not None:
            verifier.observe_after_update(learner, ep_num=n + 1)
        state['gate_verify_cpu_seconds'] += (process_time() - t_g0)

        state['raw'].append(ep)
        state['done'] = n + 1
        ep_num = n + 1

        t_ev0 = process_time()
        if ep_num in V107_TRACE_EPS:
            tr = dict(
                ep=ep_num,
                regime=kind,
                old_mse=eval_regime_prediction(learner, seed, sp, 'old'),
                abc_mse=eval_regime_prediction(learner, seed, sp, 'ABC'),
                active_gates={str(k): float(v) for k, v in learner.slot_gate.items()},
            )
            if kind in ('AB', 'BC'):
                tr['cur_regime_mse'] = eval_regime_prediction(learner, seed, sp, kind)
            state['switch_trace'].append(tr)

        if ep_num in V107_MILESTONES:
            disc = discovery(learner, seed)
            preds = prediction(learner, seed)
            if ep_num == 186:
                preds.append(dict(kind='AB', mse=eval_regime_prediction(learner, seed, sp, 'AB')))
            elif ep_num == 198:
                preds.append(dict(kind='BC', mse=eval_regime_prediction(learner, seed, sp, 'BC')))
            ev = dict(
                at=ep_num,
                regime=kind,
                prediction=preds,
                discovery=disc,
                spec_errors=_spec_estimation_errors(disc),
                active_gates={str(k): float(v) for k, v in learner.slot_gate.items()},
            )
            if ep_num in (16, 144, 176, 208):
                ev['old_mse_decomp'] = _eval_old_slot_only_mse(learner, seed, sp)
            if ep_num in (ZERO_SHOT, POST, 160):
                ev['plans'] = _exec_suite_logged(learner, sp, abc_suite, 'ABC', 'C0_always_on')
                if condition in ('A0_always_on', 'A3_targeted') and ep_num in (ZERO_SHOT, POST):
                    ev['negative_controls'] = _run_causal_controls(learner, seed)
                    ev['plans_exec_fb'] = _exec_suite_logged(learner, sp, abc_suite, 'ABC', 'C3_exec_feedback')
                    ev['plans_open_loop_zs'] = _exec_suite_logged(learner, sp, abc_suite, 'ABC', 'C0_open_loop_zs')
                if condition == 'A3_targeted':
                    ev['study_c_abc'] = dict(
                        C1_apply_nonplan_gate=_exec_suite_logged(learner, sp, abc_suite, 'ABC', 'C1_apply_nonplan_gate'),
                        C2_reachability_fallback=_exec_suite_logged(learner, sp, abc_suite, 'ABC', 'C2_reachability_fallback'),
                    )
                    if ep_num == 160:
                        ev['plans_exec_fb'] = _exec_suite_logged(learner, sp, abc_suite, 'ABC', 'C3_exec_feedback')
            if ep_num in (POST, 144, 176, 208):
                ev['old_goals'] = _exec_suite_logged(learner, sp, old_suite, 'old', 'C0_always_on')
                if condition in ('A0_always_on', 'A3_targeted') and ep_num in (POST, 144, 176):
                    ev['old_goals_exec_fb'] = _exec_suite_logged(learner, sp, old_suite, 'old', 'C3_exec_feedback')
                    ev['old_goals_open_loop'] = _exec_suite_logged(learner, sp, old_suite, 'old', 'C0_open_loop_zs')
                if condition in ('A0_always_on', 'A3_targeted') and ep_num == 144:
                    ctrl = deepcopy(learner)
                    if str(sp.slot_old) in ctrl.net.blocks:
                        ctrl.net.blocks[str(sp.slot_old)].data.zero_()
                    ev['old_goals_remove_old'] = _exec_suite_logged(ctrl, sp, old_suite, 'old', 'C0_always_on')
                if condition == 'A3_targeted' and ep_num in (144, 176):
                    ev['study_c_old'] = dict(
                        C1_apply_nonplan_gate=_exec_suite_logged(learner, sp, old_suite, 'old', 'C1_apply_nonplan_gate'),
                        C2_reachability_fallback=_exec_suite_logged(learner, sp, old_suite, 'old', 'C2_reachability_fallback'),
                    )
            state['evaluations'].append(ev)
            if ep_num in (POST, 144, EXTENDED_TOTAL):
                save(out / 'checkpoints' / f'{label}_ep{ep_num}.pt', state)
        state['eval_cpu_seconds'] += (process_time() - t_ev0)

        assert body_hash(learner.base.model) == state['body_sha256'], 'inherited backbone changed'
        if state['done'] % 16 == 0:
            save(ckpt, state)

    state['wall_seconds'] += perf_counter() - began_wall
    state['peak_rss_mb'] = max(float(state.get('peak_rss_mb', 0.0)), _peak_rss_mb_64())
    save(ckpt, state)

    hold_ids = {e[4] for e in learner.hold}
    gate_fit_hold_disjoint = all(set(ids).isdisjoint(hold_ids) for ids in gate.audit_fit_only_ids)
    assert gate_fit_hold_disjoint, 'CRITICAL: gate accessed hold episodes!'
    assert state['self_transitions'] == 0, f'{condition} emitted {state["self_transitions"]} self-transitions!'

    audit_144 = compute_gate_audit(gate.history[:144], flat[:144], sp)
    audit_208 = compute_gate_audit(gate.history[:208], flat[:208], sp)

    probe_eps = verifier.probe_episodes if verifier is not None else int(getattr(explorer, 'probe_episodes', 0))
    probe_stats = dict(
        probe_episodes=int(probe_eps),
        probe_frac=round(float(probe_eps / EXTENDED_TOTAL), 4),
        probe_actions_steered=int(verifier.probe_actions_steered) if verifier is not None else None,
        probe_verified_hits=int(verifier.probe_verified_hits) if verifier is not None else None,
        probe_target_assignments=int(verifier.probe_target_assignments) if verifier is not None else None,
        shift_triggers=int(verifier.shift_triggers) if verifier is not None else int(getattr(explorer, 'probe_triggers', 0)),
        stale_triggers=int(verifier.stale_triggers) if verifier is not None else 0,
        probe_log=list(verifier.probe_log) if verifier is not None else [],
    )

    budget = learner.budget()
    budget['real_transitions'] = EXTENDED_TOTAL * 16
    budget['explore_cpu_seconds'] = round(float(state['explore_cpu_seconds']), 4)
    budget['core_train_cpu_seconds'] = round(float(state['core_train_cpu_seconds']), 4)
    budget['gate_verify_cpu_seconds'] = round(float(state['gate_verify_cpu_seconds']), 4)
    budget['eval_cpu_seconds'] = round(float(state['eval_cpu_seconds']), 4)
    # Clean total online CPU (explore + observe/train + gate/verify; excludes extra Study C benchmark evals!)
    budget['online_cpu_seconds'] = round(
        float(state['explore_cpu_seconds'] + state['core_train_cpu_seconds'] + state['gate_verify_cpu_seconds']), 4
    )
    budget['wall_seconds'] = round(float(state['wall_seconds']), 4)
    budget['peak_rss_mb'] = round(float(state['peak_rss_mb']), 2)

    record = dict(
        lock=lock,
        done=state['done'],
        body_sha256=state['body_sha256'],
        experience_sha256=_experience_hash(state['raw']),
        self_transitions=int(state['self_transitions']),
        gate_fit_hold_disjoint=bool(gate_fit_hold_disjoint),
        host=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__),
        budget=budget,
        probe_stats=probe_stats,
        gate_audit_144=audit_144,
        gate_audit_208=audit_208,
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
    return dict(label=label, cached=False, online_cpu=budget['online_cpu_seconds'], probe_eps=probe_eps)


def _elig_rate(plans):
    el = [p for p in plans if p.get('eligible')]
    return float(np.mean([int(p['success']) for p in el])) if el else None


def analyze(out_dir):
    out = Path(out_dir)
    rows = [json.loads(p.read_text()) for p in sorted((out / 'runs').glob('*.json'))]
    seeds = sorted({r['lock']['seed'] for r in rows})
    by_cond = {c: {} for c in V107_CONDITIONS}
    for r in rows:
        by_cond[r['lock']['condition']][r['lock']['seed']] = r

    def ev_at(r, ep):
        return next(e for e in r['evaluations'] if e['at'] == ep)

    def pred_k(ev, kind):
        return next(p['mse'] for p in ev['prediction'] if p['kind'] == kind)

    summary = {}
    env_tab = {c: [] for c in V107_CONDITIONS}
    for c in V107_CONDITIONS:
        for s in seeds:
            r = by_cond[c][s]
            e16, e112, e128, e144, e160, e176, e186, e198, e208 = (
                ev_at(r, k) for k in (16, 112, 128, 144, 160, 176, 186, 198, 208)
            )
            m128, m176, m208 = (
                set(e128['discovery']['matched']),
                set(e176['discovery']['matched']),
                set(e208['discovery']['matched']),
            )
            env_tab[c].append(dict(
                seed=s,
                r112=e112['discovery']['recall'],
                r128=e128['discovery']['recall'],
                prec112=e112['discovery']['precision'],
                fslot144=e144['discovery']['false_slot_approval_rate'],
                ret_128_176=(len(m128 & m176) / len(m128)) if m128 else None,
                ret_128_208=(len(m128 & m208) / len(m128)) if m128 else None,
                old16=pred_k(e16, 'old'),
                abc128=pred_k(e128, 'ABC'),
                old144=pred_k(e144, 'old'),
                old144_slot_only=e144['old_mse_decomp']['mse_old_slot_only'],
                abc160=pred_k(e160, 'ABC'),
                old176=pred_k(e176, 'old'),
                ab186=pred_k(e186, 'AB'),
                bc198=pred_k(e198, 'BC'),
                old208=pred_k(e208, 'old'),
                zs_env=_elig_rate(e112['plans']),
                post_env=_elig_rate(e128['plans']),
                abc160_env=_elig_rate(e160['plans']),
                old128_env=_elig_rate(e128['old_goals']),
                old128_first=_mean([int(x['first_action_match']) for x in e128['old_goals'] if x['eligible']]),
                old144_env=_elig_rate(e144['old_goals']),
                old176_env=_elig_rate(e176['old_goals']),
                old208_env=_elig_rate(e208['old_goals']),
                fa_old=r['gate_audit_144']['old_revisit_false_activation_rate'],
                fd_abc=r['gate_audit_144']['abc_false_deactivation_rate'],
                fa_208=r['gate_audit_208']['overall_false_activation_rate'],
                fd_208=r['gate_audit_208']['overall_false_deactivation_rate'],
                flips=r['gate_audit_144']['flips_per_slot'],
                lag_old=r['gate_audit_144']['old_switch_half_off_lag_transitions'],
                lag_abc=r['gate_audit_144']['abc_switch_80pct_on_lag_transitions'],
                probe_eps=r['probe_stats']['probe_episodes'],
                probe_frac=r['probe_stats']['probe_frac'],
                steered=r['probe_stats']['probe_actions_steered'],
                hits=r['probe_stats']['probe_verified_hits'],
                online_cpu=r['budget']['online_cpu_seconds'],
                explore_cpu=r['budget']['explore_cpu_seconds'],
                gate_verify_cpu=r['budget']['gate_verify_cpu_seconds'],
                peak_rss_mb=r['budget']['peak_rss_mb'],
            ))

        tab = env_tab[c]
        a128 = [x['abc128'] for x in tab]
        a0_a128 = [x['abc128'] for x in env_tab['A0_always_on']]
        diffs_a128 = [x - y for x, y in zip(a128, a0_a128)]
        severe_fd_cnt = int(sum(1 for d in diffs_a128 if d > 0.005))
        unreach_112 = [p for s in seeds for p in ev_at(by_cond[c][s], 112)['plans'] if p['tag'] == 'unreachable']
        neg_ctrl = {}
        if c in ('A0_always_on', 'A3_targeted'):
            for mode in ('remove', 'shuffle'):
                nc112 = [p for s in seeds for p in ev_at(by_cond[c][s], 112)['negative_controls'][mode] if p['eligible']]
                nc128 = [p for s in seeds for p in ev_at(by_cond[c][s], 128)['negative_controls'][mode] if p['eligible']]
                neg_ctrl[f'{mode}_112'] = float(np.mean([int(p['success']) for p in nc112])) if nc112 else None
                neg_ctrl[f'{mode}_128'] = float(np.mean([int(p['success']) for p in nc128])) if nc128 else None
            ro144 = [p for s in seeds for p in ev_at(by_cond[c][s], 144)['old_goals_remove_old'] if p['eligible']]
            neg_ctrl['old_remove_old_144'] = float(np.mean([int(p['success']) for p in ro144])) if ro144 else None

        pe_mean = _mean([x['probe_eps'] for x in tab])
        fa_old_m = _mean([x['fa_old'] for x in tab])
        fd_abc_m = _mean([x['fd_abc'] for x in tab])
        fa_red_per_probe = ((1.0 - fa_old_m) / pe_mean) if (pe_mean and pe_mean > 0) else None

        summary[c] = dict(
            n_envs=len(seeds),
            recall_112=_mean([x['r112'] for x in tab]),
            recall_128=_mean([x['r128'] for x in tab]),
            precision_112=_mean([x['prec112'] for x in tab]),
            false_slot_144=_mean([x['fslot144'] for x in tab]),
            ret_128_176=_mean([x['ret_128_176'] for x in tab]),
            ret_128_208=_mean([x['ret_128_208'] for x in tab]),
            abc128_mean=float(np.mean(a128)),
            abc128_median=float(np.median(a128)),
            abc128_p90=float(np.quantile(a128, 0.90)),
            abc128_max=float(np.max(a128)),
            abc128_max_diff_vs_A0=float(np.max(diffs_a128)),
            abc128_p90_diff_vs_A0=float(np.quantile(diffs_a128, 0.90)),
            abc128_severe_fd_count_gt_005=severe_fd_cnt,
            old144_mean=_mean([x['old144'] for x in tab]),
            old144_median=float(np.median([x['old144'] for x in tab])),
            old144_slot_only=_mean([x['old144_slot_only'] for x in tab]),
            abc160_mean=_mean([x['abc160'] for x in tab]),
            old176_mean=_mean([x['old176'] for x in tab]),
            ab186_mean=_mean([x['ab186'] for x in tab]),
            bc198_mean=_mean([x['bc198'] for x in tab]),
            old208_mean=_mean([x['old208'] for x in tab]),
            zs_env=_mean([x['zs_env'] for x in tab]),
            post_env=_mean([x['post_env'] for x in tab]),
            abc160_env=_mean([x['abc160_env'] for x in tab]),
            old128_zero_learn=_mean([x['old128_env'] for x in tab]),
            old128_first=_mean([x['old128_first'] for x in tab]),
            old144_env=_mean([x['old144_env'] for x in tab]),
            old176_env=_mean([x['old176_env'] for x in tab]),
            old208_env=_mean([x['old208_env'] for x in tab]),
            n_abc_elig_envs=sum(1 for x in tab if x['zs_env'] is not None),
            n_old_elig_envs=sum(1 for x in tab if x['old144_env'] is not None),
            unreachable_false_success=float(np.mean([int(p['success']) for p in unreach_112])) if unreach_112 else 0.0,
            negative_controls=neg_ctrl,
            fa_old=fa_old_m,
            fd_abc=fd_abc_m,
            fa_208=_mean([x['fa_208'] for x in tab]),
            fd_208=_mean([x['fd_208'] for x in tab]),
            flips_per_slot=_mean([x['flips'] for x in tab]),
            lag_old_transitions=_mean([x['lag_old'] for x in tab]),
            lag_abc_transitions=_mean([x['lag_abc'] for x in tab]),
            probe_episodes=pe_mean,
            probe_frac=_mean([x['probe_frac'] for x in tab]),
            probe_actions_steered=_mean([x['steered'] for x in tab]),
            probe_verified_hits=_mean([x['hits'] for x in tab]),
            fa_reduction_per_probe_ep=round(fa_red_per_probe, 5) if fa_red_per_probe is not None else None,
            online_cpu_sec=_mean([x['online_cpu'] for x in tab]),
            explore_cpu_sec=_mean([x['explore_cpu'] for x in tab]),
            gate_verify_cpu_sec=_mean([x['gate_verify_cpu'] for x in tab]),
            peak_rss_mb=_mean([x['peak_rss_mb'] for x in tab]),
        )

    # Paired environment-level comparisons for pre-registered H1..H6
    t0, t1, t2, t3, t4 = (env_tab[c] for c in V107_CONDITIONS)
    lg = lambda xs: [float(np.log10(x + 1e-6)) for x in xs]

    h1_probe_vs_a2 = _paired_xy([x['probe_eps'] for x in t3], [x['probe_eps'] for x in t2], seed=1071)
    h1_old144_vs_a4 = _paired_xy(lg([x['old144'] for x in t3]), lg([x['old144'] for x in t4]), seed=1072)
    h1_old144_vs_a1 = _paired_xy(lg([x['old144'] for x in t3]), lg([x['old144'] for x in t1]), seed=1073)
    h1_fd_vs_a4 = _paired_xy([x['fd_abc'] for x in t3], [x['fd_abc'] for x in t4], seed=1074)
    h1_fa_vs_a4 = _paired_xy([x['fa_old'] for x in t3], [x['fa_old'] for x in t4], seed=1075)
    h1_old144_ni_vs_a2 = _paired_upper_ni_stats(lg([x['old144'] for x in t3]), lg([x['old144'] for x in t2]), upper_margin=0.30, seed=1076)
    h1_holm = _holm_adjust(dict(
        probe_eps_vs_A2=h1_probe_vs_a2['perm_p_two_sided'],
        old144_log10_vs_A4=h1_old144_vs_a4['perm_p_two_sided'],
        old144_log10_vs_A1=h1_old144_vs_a1['perm_p_two_sided'],
    ))

    h2_abc128_ni_a3_vs_a0 = _paired_upper_ni_stats([x['abc128'] for x in t3], [x['abc128'] for x in t0], upper_margin=0.0010, seed=1077)
    h2_abc128_ni_a1_vs_a0 = _paired_upper_ni_stats([x['abc128'] for x in t1], [x['abc128'] for x in t0], upper_margin=0.0010, seed=1078)
    h2_r112_ni_a3_vs_a0 = _paired_ni_stats([x['r112'] for x in t3], [x['r112'] for x in t0], margin=-0.03, seed=1079)
    h2_r128_ni_a3_vs_a0 = _paired_ni_stats([x['r128'] for x in t3], [x['r128'] for x in t0], margin=-0.03, seed=1080)

    h3_old144_log10_a3_vs_a0 = _paired_xy(lg([x['old144'] for x in t3]), lg([x['old144'] for x in t0]), seed=1081)
    h3_old144_diff_a3_vs_a0 = _paired_xy([x['old144'] for x in t3], [x['old144'] for x in t0], seed=1082)
    h3_old176_log10_a3_vs_a0 = _paired_xy(lg([x['old176'] for x in t3]), lg([x['old176'] for x in t0]), seed=1083)

    h5_ab186_log10 = _paired_xy(lg([x['ab186'] for x in t3]), lg([x['ab186'] for x in t0]), seed=1084)
    h5_bc198_log10 = _paired_xy(lg([x['bc198'] for x in t3]), lg([x['bc198'] for x in t0]), seed=1085)
    h5_old208_log10 = _paired_xy(lg([x['old208'] for x in t3]), lg([x['old208'] for x in t0]), seed=1086)
    h5_holm = _holm_adjust(dict(
        AB186_vs_A0=h5_ab186_log10['perm_p_two_sided'],
        BC198_vs_A0=h5_bc198_log10['perm_p_two_sided'],
        old208_vs_A0=h5_old208_log10['perm_p_two_sided'],
    ))

    h6_cpu_a3_vs_a2 = _paired_xy([x['online_cpu'] for x in t3], [x['online_cpu'] for x in t2], seed=1087)
    h6_cpu_a3_vs_a0 = _paired_xy([x['online_cpu'] for x in t3], [x['online_cpu'] for x in t0], seed=1088)

    # Study C Execution-Feedback Planner summary (on BOTH A0_always_on and A3_targeted)
    study_c = {}
    for cond_c in ('A0_always_on', 'A3_targeted'):
        sc = {}
        for ep_k, lbl in ((112, 'abc_112'), (128, 'abc_128')):
            evs = [ev_at(by_cond[cond_c][s], ep_k) for s in seeds]
            sc[lbl] = dict(
                C0_open_loop_zs=_mean([_elig_rate(e['plans_open_loop_zs']) for e in evs]),
                C0_always_on=_mean([_elig_rate(e['plans']) for e in evs]),
                C3_exec_feedback=_mean([_elig_rate(e['plans_exec_fb']) for e in evs]),
                C3_refutations_total=sum(x['slot_refutations'] for e in evs for x in e['plans_exec_fb'] if x['eligible']),
                C3_cpu_mean=_mean([x['cpu_seconds'] for e in evs for x in e['plans_exec_fb'] if x['eligible']]),
            )
            if cond_c == 'A3_targeted':
                sc[lbl]['C1_apply_nonplan_gate'] = _mean([_elig_rate(e['study_c_abc']['C1_apply_nonplan_gate']) for e in evs])
                sc[lbl]['C2_reachability_fallback'] = _mean([_elig_rate(e['study_c_abc']['C2_reachability_fallback']) for e in evs])
        for ep_k, lbl in ((128, 'old_zero_learn_128'), (144, 'old_144'), (176, 'old_176')):
            evs = [ev_at(by_cond[cond_c][s], ep_k) for s in seeds]
            sc[lbl] = dict(
                C0_open_loop=_mean([_elig_rate(e['old_goals_open_loop']) for e in evs]),
                C0_always_on=_mean([_elig_rate(e['old_goals']) for e in evs]),
                C3_exec_feedback=_mean([_elig_rate(e['old_goals_exec_fb']) for e in evs]),
                C3_refutations_total=sum(x['slot_refutations'] for e in evs for x in e['old_goals_exec_fb'] if x['eligible']),
            )
            if cond_c == 'A3_targeted' and ep_k in (144, 176):
                sc[lbl]['C1_apply_nonplan_gate'] = _mean([_elig_rate(e['study_c_old']['C1_apply_nonplan_gate']) for e in evs])
                sc[lbl]['C2_reachability_fallback'] = _mean([_elig_rate(e['study_c_old']['C2_reachability_fallback']) for e in evs])
        # Count exact phantom rescues & regressions on OLD@144 and ABC@112
        rescues_old, regs_old, rescues_zs, regs_zs = [], [], [], []
        for s in seeds:
            e144 = ev_at(by_cond[cond_c][s], 144)
            for a0p, c3p in zip(e144['old_goals'], e144['old_goals_exec_fb']):
                if a0p['eligible']:
                    if (not a0p['success']) and c3p['success']:
                        rescues_old.append(dict(seed=s, a0_err=a0p['error'], c3_err=c3p['error'], refuted=c3p['refuted_slots']))
                    elif a0p['success'] and (not c3p['success']):
                        regs_old.append(dict(seed=s, a0_err=a0p['error'], c3_err=c3p['error'], refuted=c3p['refuted_slots']))
            e112 = ev_at(by_cond[cond_c][s], 112)
            for a0p, c3p in zip(e112['plans'], e112['plans_exec_fb']):
                if a0p['eligible']:
                    if (not a0p['success']) and c3p['success']:
                        rescues_zs.append(dict(seed=s, tag=a0p['tag'], a0_err=a0p['error'], c3_err=c3p['error']))
                    elif a0p['success'] and (not c3p['success']):
                        regs_zs.append(dict(seed=s, tag=a0p['tag'], a0_err=a0p['error'], c3_err=c3p['error']))
        sc['exec_fb_events'] = dict(
            old144_rescues=rescues_old,
            old144_regressions=regs_old,
            zs112_rescues=rescues_zs,
            zs112_regressions=regs_zs,
        )
        study_c[cond_c] = sc

    analysis = dict(
        version=V107_VERSION,
        n_envs=len(seeds),
        summary=summary,
        paired_comparisons=dict(
            H1_probe_eps_A3_vs_A2=h1_probe_vs_a2,
            H1_old144_log10_A3_vs_A4=h1_old144_vs_a4,
            H1_old144_log10_A3_vs_A1=h1_old144_vs_a1,
            H1_old144_ni_A3_vs_A2=h1_old144_ni_vs_a2,
            H1_fd_abc_A3_vs_A4=h1_fd_vs_a4,
            H1_fa_old_A3_vs_A4=h1_fa_vs_a4,
            H1_holm_adjusted=h1_holm,
            H2_abc128_upper_ni_A3_vs_A0=h2_abc128_ni_a3_vs_a0,
            H2_abc128_upper_ni_A1_vs_A0=h2_abc128_ni_a1_vs_a0,
            H2_r112_ni_A3_vs_A0=h2_r112_ni_a3_vs_a0,
            H2_r128_ni_A3_vs_A0=h2_r128_ni_a3_vs_a0,
            H3_old144_log10_A3_vs_A0=h3_old144_log10_a3_vs_a0,
            H3_old144_diff_A3_vs_A0=h3_old144_diff_a3_vs_a0,
            H3_old176_log10_A3_vs_A0=h3_old176_log10_a3_vs_a0,
            H5_ab186_log10_A3_vs_A0=h5_ab186_log10,
            H5_bc198_log10_A3_vs_A0=h5_bc198_log10,
            H5_old208_log10_A3_vs_A0=h5_old208_log10,
            H5_holm_adjusted=h5_holm,
            H6_online_cpu_A3_vs_A2=h6_cpu_a3_vs_a2,
            H6_online_cpu_A3_vs_A0=h6_cpu_a3_vs_a0,
        ),
        study_c_planning=study_c,
    )
    write_json(out / 'analysis.json', analysis)
    return analysis


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--seed-file')
    p.add_argument('--seed-slice', type=int, default=None)
    p.add_argument('--freeze-file', default='docs/v107_confirmation_freeze.json')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--analyze-only', action='store_true')
    args = p.parse_args()

    out = Path(args.out)
    if args.analyze_only:
        res = analyze(out)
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

    jobs = [(c, s, i % 5, str(out)) for i, s in enumerate(seeds) for c in V107_CONDITIONS]
    with ProcessPoolExecutor(max_workers=min(args.workers, 2)) as ex:
        futs = [ex.submit(run_one, *job) for job in jobs]
        for fut in as_completed(futs):
            print(json.dumps(fut.result()), flush=True)

    analyze(out)
    print(f"Analysis saved to {out / 'analysis.json'}", flush=True)


if __name__ == '__main__':
    main()
