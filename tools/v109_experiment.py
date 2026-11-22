"""Resumable CPU confirmation runner & environment-level statistical analyzer for ProtoMind Track B v0.10.9.

Study A (E-A1 Single-Factor Driver Decay): E0 (1.00), E1 (0.97), E2 (0.85), E3 (0.70) + Null World.
Study B (Structural Generalization Models):
  - B0_frozen_v108                 (Frozen NoAuxSGDLearner + RelationValidityTracker + P4)
  - B1_generic_dynamics_only       (FlexibleDynamicsLearner, base dynamics ONLY, 0 relations)
  - B2_flexible_dynamics_relations (FlexibleDynamicsLearner, per-axis fit-CV dynamics + 1D Hinge + P4)
  - B3_general_neural              (Fair compute-matched N2 MLP with 6-axis RBF + route)
  - B4_oracle_dynamics_diag        (Evaluator-only upper-bound diagnostic; never exposed to B0..B3)
  - C5 ablations                   (B2_relations_only on E0/E2; B2 remove/shuffle on E0..E3)
Section 7 Generalization Regimes:
  - Within-Family Learning (E0..E3, identical paired stream per (seed, regime))
  - Out-of-Distribution Zero-Adaptation (E0 -> E1, E2, E3)
  - Budgeted Adaptation (E0 -> E2, 16 eps) & Old-Family Return (E0 -> E2(16) -> E0)
Exact 4-way retention decomposition (Pre-Audit A fix) + zero Python hash(str) (Pre-Audit B fix).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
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
from track_b_v101.experiment import ROOT, code_digest, file_hash, make, save
from track_b_v101.general_dynamics_learner import FlexibleDynamicsLearner, GeneralNeuralLearner
from track_b_v101.generalized_driver_world import (
    DRIVER_REGIMES,
    GeneralizedDriverSpec,
    GeneralizedDriverWorld,
    audit_driver_regime_physics,
    build_generalized_abc_suite,
    build_generalized_g1_ghost_suite,
    build_generalized_old_suite,
)
from track_b_v101.no_aux_sgd import NoAuxSGDLearner
from track_b_v101.pre_action_planner import execute_policy_v108
from tools.v106_experiment import _holm_adjust, _paired_ni_stats, _paired_upper_ni_stats, _paired_xy
from tools.v107_experiment import _peak_rss_mb_64
from tools.v108_dev_benchmark import _eval_validity_accuracy
from tools.v109_dev_study import (
    REGIME_ORDER,
    V109_SCHEDULE_144,
    _OracleDynamicsLearner,
    collect_shared_stream,
    eval_base_and_regime_mse,
    eval_discovery_generalized,
)


V109_VERSION = 'v0.10.9-invariant-driver-removal'
MAIN_MODELS = (
    'B0_frozen_v108',
    'B1_generic_dynamics_only',
    'B2_flexible_dynamics_relations',
    'B3_general_neural',
    'B4_oracle_dynamics_diag',
)

V109_CODE_FILES = (
    'track_b_v101/learner.py',
    'track_b_v101/fitting.py',
    'track_b_v101/worlds.py',
    'track_b_v101/planner.py',
    'track_b_v101/explorer.py',
    'track_b_v101/contextual_gate.py',
    'track_b_v101/targeted_verifier.py',
    'track_b_v101/no_aux_sgd.py',
    'track_b_v101/context_validity.py',
    'track_b_v101/pre_action_planner.py',
    'track_b_v101/generalized_driver_world.py',
    'track_b_v101/general_dynamics_learner.py',
    'tools/v109_dev_study.py',
    'tools/v109_experiment.py',
    'tools/v109_verify.py',
)


def v109_code_digest():
    h = hashlib.sha256()
    for rel in V109_CODE_FILES:
        h.update(rel.encode('utf-8'))
        h.update(file_hash(ROOT / rel).encode('utf-8'))
    return h.hexdigest()


def _make_v109_model(mname, body_idx, seed, sp):
    if mname == 'B3_general_neural':
        return GeneralNeuralLearner(seed=seed + 7, hidden=128, steps_per_ep=24, batch_size=64)
    ref = make('growth', body_idx, seed + 7)
    m, c, e = ref.base.model, ref.cells, ref.base.edges
    if mname == 'B0_frozen_v108':
        return NoAuxSGDLearner(m, c, e, seed + 7)
    if mname == 'B1_generic_dynamics_only':
        return FlexibleDynamicsLearner(m, c, e, seed + 7, enable_relations=False, dynamics_mode='per_axis_cv')
    if mname == 'B2_flexible_dynamics_relations':
        return FlexibleDynamicsLearner(m, c, e, seed + 7, enable_relations=True, dynamics_mode='per_axis_cv')
    if mname == 'B2_relations_only':
        return FlexibleDynamicsLearner(m, c, e, seed + 7, enable_relations=True, linear_base_only=True)
    if mname == 'B4_oracle_dynamics_diag':
        return _OracleDynamicsLearner(m, c, e, seed + 7, true_spec=sp)
    raise ValueError(mname)


def _eval_plan_logged(learner, tracker, sp, tasks, policy='P4_pre_action_validity', fresh_context=False):
    """Execute eligible tasks and store compact physical-replay records."""
    elig = [t for t in tasks if t.get('eligible')]
    recs = []
    for t in elig:
        env = GeneralizedDriverWorld(t['world_kind'], t['reset_seed'], spec=sp, disable=t.get('disabled', ()))
        env.reset()
        env.obs = np.array(t['start'][:6], dtype=np.float32, copy=True)
        if isinstance(learner, GeneralNeuralLearner):
            res = learner.plan_execute(env, t['start'], t['horizon'], t['axis'], t['goal'], tolerance=t['tolerance'])
            ghost_used = False
        else:
            res = execute_policy_v108(
                learner, env, t['start'], t['horizon'], t['axis'], t['goal'],
                policy=policy, tracker=tracker, tolerance=t['tolerance'], fresh_context=fresh_context,
            )
            ghost_used = False
            from track_b_v101.ghost_benchmark import truth_dormant_slots_ext
            dorm = truth_dormant_slots_ext(sp, t['world_kind'])
            ghost_used = any(int(s) in dorm for s in res.get('init_firing_slots', []))
        recs.append(dict(
            tag=t['tag'],
            world_kind=t['world_kind'],
            disabled=[int(x) for x in t.get('disabled', ())],
            regime=sp.regime,
            reset_seed=int(t['reset_seed']),
            horizon=int(t['horizon']),
            axis=int(t['axis']),
            goal=float(t['goal']),
            tolerance=float(t['tolerance']),
            start=[float(v) for v in t['start'][:6]],
            actions=[int(a) for a in res['actions']],
            success=bool(res['success']),
            error=round(float(res['error']), 7),
            ghost_used=bool(ghost_used),
        ))
    return dict(
        n=len(recs),
        success=round(float(np.mean([r['success'] for r in recs])), 4) if recs else None,
        error=round(float(np.mean([r['error'] for r in recs])), 5) if recs else None,
        ghost_used=round(float(np.mean([r['ghost_used'] for r in recs])), 4) if recs else None,
        records=recs,
    )


def _exact_4way_retention(specs_before, specs_after):
    """Exact 4-way retention decomposition (Pre-Audit A fix: mathematically bounded in [0, 1])."""
    s0 = set(int(k) for k in specs_before.keys())
    s1 = set(int(k) for k in specs_after.keys())
    if not s0:
        return dict(exact_set_retention=1.0, dropped=0, newly_discovered=len(s1), spec_change_rate=0.0)
    inter = s0 & s1
    changed = 0
    for s in inter:
        a, b = specs_before[s], specs_after[s]
        if (a['k'] != b['k'] or a['d'] != b['d'] or a['s_dir'] != b['s_dir']
                or abs(a['th'] - b['th']) > 1e-4 or abs(a['c'] - b['c']) > 1e-4):
            changed += 1
    return dict(
        exact_set_retention=round(len(inter) / len(s0), 6),
        dropped=int(len(s0 - s1)),
        newly_discovered=int(len(s1 - s0)),
        spec_change_rate=round(changed / max(len(inter), 1), 6),
    )


def run_one_world(seed, body_idx, out_dir):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out_dir)
    (out / 'runs').mkdir(parents=True, exist_ok=True)
    (out / 'checkpoints').mkdir(parents=True, exist_ok=True)
    label = f's{seed}'
    result_path = out / 'runs' / f'{label}.json'
    lock = dict(
        version=V109_VERSION,
        v109_code_sha256=v109_code_digest(),
        v101_code_sha256=code_digest(),
        seed=int(seed),
        bootstrap=int(body_idx),
        bootstrap_sha256=file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{body_idx}.pt'),
        driver_regimes=DRIVER_REGIMES,
    )
    if result_path.exists():
        existing = json.loads(result_path.read_text(encoding='utf-8'))
        if existing['lock'] != lock:
            raise ValueError(f'Lock mismatch for {label}')
        return dict(label=label, seed=int(seed), cached=True)

    wall0 = perf_counter()
    physics_audit = {}
    regimes_out = {}
    null_fpr_out = {}
    ckpt_hashes = {}
    e0_trained = {}
    e0_trackers = {}
    fit_hold_ok = True
    zero_aux_sgd_ok = True
    self_transitions_total = 0

    for reg in REGIME_ORDER:
        sp = GeneralizedDriverSpec(seed, regime=reg)
        physics_audit[reg] = audit_driver_regime_physics(seed, regime=reg)
        episodes = collect_shared_stream(seed, sp, body_idx)
        for _, ep in episodes:
            self_transitions_total += int(np.sum(ep.actions[1:] == ep.actions[:-1]))
        abc_suite = build_generalized_abc_suite(seed, sp)
        old_suite = build_generalized_old_suite(seed, sp)
        g1_suite = build_generalized_g1_ghost_suite(seed, sp, kind='old', n_tasks=4)

        run_models = list(MAIN_MODELS) + (['B2_relations_only'] if reg in ('E0', 'E2') else [])
        reg_res = {}

        for mname in run_models:
            t0 = process_time()
            learner = _make_v109_model(mname, body_idx, seed, sp)
            is_neural = isinstance(learner, GeneralNeuralLearner)
            gate = None if is_neural else BlindContextualGate(
                mode='blind_recent_fit', recent_n=4, decay=0.40, act_thresh=0.05, min_energy=0.003, cadence=1, seed=seed,
            )
            tracker = None if is_neural else RelationValidityTracker()

            disc_112 = disc_128 = None
            zs_abc = post_abc = old_plan_144 = g1_p4_144 = g1_p0_144 = None
            base_mse_128 = abc_mse_128 = old_mse_144 = None
            val_abc_128 = val_old_144 = None
            c5_remove = c5_shuffle = None
            specs_128 = {}

            for idx, (kind, ep) in enumerate(episodes):
                learner.observe(ep)
                if gate is not None:
                    gate.update(learner, ep_num=idx + 1)
                    tracker.update(learner, ep_num=idx + 1)
                ep_num = idx + 1
                if ep_num == 112:
                    disc_112 = eval_discovery_generalized(learner, sp)
                    zs_abc = _eval_plan_logged(learner, tracker, sp, abc_suite, policy='P4_pre_action_validity')
                elif ep_num == 128:
                    disc_128 = eval_discovery_generalized(learner, sp)
                    if not is_neural:
                        specs_128 = deepcopy(learner.discovered_specs)
                    base_mse_128 = eval_base_and_regime_mse(learner, seed, sp, kind='ABC', null_world=True)
                    abc_mse_128 = eval_base_and_regime_mse(learner, seed, sp, kind='ABC', null_world=False)
                    post_abc = _eval_plan_logged(learner, tracker, sp, abc_suite, policy='P4_pre_action_validity')
                    if tracker is not None:
                        val_abc_128 = _eval_validity_accuracy(learner, tracker, sp, 'ABC')
                    # C5 causal remove/shuffle on B2 across ALL regimes E0..E3
                    if mname == 'B2_flexible_dynamics_relations':
                        saved = {k: v.detach().clone() for k, v in learner.net.blocks.items()}
                        try:
                            with torch.no_grad():
                                for k in learner.net.blocks:
                                    if int(k) >= 5:
                                        learner.net.blocks[k].zero_()
                            c5_remove = _eval_plan_logged(learner, tracker, sp, abc_suite, policy='P4_pre_action_validity')
                            dkeys = sorted([k for k in saved if int(k) >= 5])
                            with torch.no_grad():
                                for ik, k in enumerate(dkeys):
                                    learner.net.blocks[k].copy_(saved[dkeys[(ik + 1) % len(dkeys)]])
                            c5_shuffle = _eval_plan_logged(learner, tracker, sp, abc_suite, policy='P4_pre_action_validity')
                        finally:
                            with torch.no_grad():
                                for k, v in saved.items():
                                    learner.net.blocks[k].copy_(v)
                elif ep_num == 144:
                    old_mse_144 = eval_base_and_regime_mse(learner, seed, sp, kind='old', null_world=False)
                    old_plan_144 = _eval_plan_logged(learner, tracker, sp, old_suite, policy='P4_pre_action_validity')
                    g1_p4_144 = _eval_plan_logged(learner, tracker, sp, g1_suite, policy='P4_pre_action_validity')
                    g1_p0_144 = _eval_plan_logged(learner, tracker, sp, g1_suite, policy='P0_always_on')
                    if tracker is not None:
                        val_old_144 = _eval_validity_accuracy(learner, tracker, sp, 'old')

            cpu_s = round(float(process_time() - t0), 3)
            drv = sp.axes[0]
            gamma_err_all = gamma_err_drv = dyn_diag = ret_128_144 = None
            if not is_neural:
                gamma_err_all = round(float(np.mean(np.abs(learner.gamma - sp.gamma))), 5)
                gamma_err_drv = round(float(abs(float(learner.gamma[drv]) - float(sp.gamma[drv]))), 5)
                ret_128_144 = _exact_4way_retention(specs_128, learner.discovered_specs)
                fit_ids = {e[4] for e in learner.fit}
                hold_ids = {e[4] for e in learner.hold}
                fit_hold_ok &= fit_ids.isdisjoint(hold_ids)
                fit_hold_ok &= set(tracker.audit_fit_only_ids).isdisjoint(hold_ids)
                zero_aux_sgd_ok &= (learner.updates == 0 and learner.budget()['auxiliary_parameters'] == 0)
                if hasattr(learner, 'dynamics_diagnostics'):
                    dyn_diag = learner.dynamics_diagnostics()
                # Save B2 checkpoints on E0 and E2 for cryptographic & replay audit
                if mname == 'B2_flexible_dynamics_relations' and reg in ('E0', 'E2'):
                    learner.snapshot(144)
                    ckpt_p = out / 'checkpoints' / f'{label}_B2_{reg}.pt'
                    save(ckpt_p, dict(lock=lock, regime=reg, learner=learner, tracker=tracker))
                    sha = file_hash(ckpt_p)
                    write_json(ckpt_p.with_suffix('.sha256.json'), dict(file=ckpt_p.name, sha256=sha))
                    ckpt_hashes[f'B2_{reg}'] = sha

            reg_res[mname] = dict(
                cpu_seconds=cpu_s,
                gamma_err_all=gamma_err_all,
                gamma_err_drv=gamma_err_drv,
                dynamics_diag=dyn_diag,
                base_mse_128=base_mse_128,
                abc_mse_128=abc_mse_128,
                old_mse_144=old_mse_144,
                disc_112=disc_112,
                disc_128=disc_128,
                retention_128_to_144=ret_128_144,
                zs_abc_112=zs_abc,
                post_abc_128=post_abc,
                old_plan_144=old_plan_144,
                g1_p4_144=g1_p4_144,
                g1_p0_144=g1_p0_144,
                val_abc_128=val_abc_128,
                val_old_144=val_old_144,
                c5_remove=c5_remove,
                c5_shuffle=c5_shuffle,
                budget=learner.budget(),
            )
            if reg == 'E0' and mname in ('B0_frozen_v108', 'B1_generic_dynamics_only', 'B2_flexible_dynamics_relations', 'B3_general_neural'):
                e0_trained[mname] = learner
                e0_trackers[mname] = tracker

        regimes_out[reg] = reg_res

        # Null-World FPR check on E0, E2, E3 (48 eps pure base dynamics, 0 relations!)
        if reg in ('E0', 'E2', 'E3'):
            null_eps = collect_shared_stream(seed, sp, body_idx, schedule=(('ABC', 48),), null_world=True, seed_offset=90000)
            nr = {}
            for mname in ('B0_frozen_v108', 'B2_flexible_dynamics_relations'):
                nl = _make_v109_model(mname, body_idx, seed + 333, sp)
                for _, ep in null_eps:
                    nl.observe(ep)
                nr[mname] = dict(n_false_approved=len(nl.discovered), false_approval_rate=round(len(nl.discovered) / 20.0, 4))
            null_fpr_out[reg] = nr

    # Section 7: OOD Zero-Adaptation (E0 -> E1/E2/E3), Budgeted Adaptation (E0 -> E2 16 eps), Old-Family Return (E0)
    sp_e0 = GeneralizedDriverSpec(seed, regime='E0')
    sp_e2 = GeneralizedDriverSpec(seed, regime='E2')
    adapt_eps = collect_shared_stream(seed, sp_e2, body_idx, schedule=(('ABC', 16),), seed_offset=50000)
    abc_e0 = build_generalized_abc_suite(seed, sp_e0)
    abc_e2 = build_generalized_abc_suite(seed, sp_e2)
    ood_out = {}

    for mname, lrn in e0_trained.items():
        tr = e0_trackers[mname]
        ood_zero = {}
        for target_reg in ('E1', 'E2', 'E3'):
            sp_t = GeneralizedDriverSpec(seed, regime=target_reg)
            ood_zero[target_reg] = dict(
                base_mse=eval_base_and_regime_mse(lrn, seed, sp_t, kind='ABC', null_world=True)['mse'],
                abc_mse=eval_base_and_regime_mse(lrn, seed, sp_t, kind='ABC', null_world=False)['mse'],
            )
        lrn_ad = deepcopy(lrn)
        tr_ad = deepcopy(tr) if tr is not None else None
        specs_before = deepcopy(lrn_ad.discovered_specs) if not isinstance(lrn_ad, GeneralNeuralLearner) else {}
        for idx_a, (_, ep_a) in enumerate(adapt_eps):
            lrn_ad.observe(ep_a)
            if tr_ad is not None:
                tr_ad.update(lrn_ad, ep_num=144 + idx_a + 1)
        ret_info = _exact_4way_retention(specs_before, lrn_ad.discovered_specs) if not isinstance(lrn_ad, GeneralNeuralLearner) else None
        ood_out[mname] = dict(
            ood_zero_adapt=ood_zero,
            e2_after_16ep_base_mse=eval_base_and_regime_mse(lrn_ad, seed, sp_e2, kind='ABC', null_world=True)['mse'],
            e2_after_16ep_abc_mse=eval_base_and_regime_mse(lrn_ad, seed, sp_e2, kind='ABC', null_world=False)['mse'],
            e2_after_16ep_abc_plan=_eval_plan_logged(lrn_ad, tr_ad, sp_e2, abc_e2, policy='P4_pre_action_validity')['success'],
            e0_return_retention=ret_info,
            e0_return_abc_plan=_eval_plan_logged(lrn_ad, tr_ad, sp_e0, abc_e0, policy='P4_pre_action_validity')['success'],
        )

    rec = dict(
        lock=lock,
        seed=int(seed),
        body_idx=int(body_idx),
        wall_seconds=round(float(perf_counter() - wall0), 3),
        peak_rss_mb=round(float(_peak_rss_mb_64()), 2),
        self_transitions=int(self_transitions_total),
        fit_hold_disjoint=bool(fit_hold_ok),
        zero_aux_sgd_verified=bool(zero_aux_sgd_ok),
        ckpt_hashes=ckpt_hashes,
        physics=physics_audit,
        regimes=regimes_out,
        null_fpr=null_fpr_out,
        ood_adapt=ood_out,
    )
    write_json(result_path, rec)
    return dict(label=label, seed=int(seed), cached=False, wall_seconds=rec['wall_seconds'])


def analyze_v109_confirmation(out_dir):
    out = Path(out_dir)
    runs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((out / 'runs').glob('s*.json'))]
    runs.sort(key=lambda r: int(r['seed']))
    n = len(runs)

    def _vec(fn):
        xs = []
        seeds = []
        for r in runs:
            v = fn(r)
            if v is not None:
                seeds.append(int(r['seed']))
                xs.append(float(v))
        return seeds, xs

    def _paired(fn_a, fn_b):
        sa, va = _vec(fn_a)
        sb, vb = _vec(fn_b)
        ma, mb = dict(zip(sa, va)), dict(zip(sb, vb))
        common = sorted(set(ma) & set(mb))
        st = _paired_xy([ma[s] for s in common], [mb[s] for s in common], seed=109)
        st['n_eligible_worlds'] = len(common)
        return st

    def _avg(fn):
        _, xs = _vec(fn)
        return round(float(np.mean(xs)), 6) if xs else None

    # Overview tables per regime & model
    physics_summary = {}
    regime_tables = {}
    null_fpr_summary = {}
    for reg in REGIME_ORDER:
        physics_summary[reg] = dict(
            gamma_drv=DRIVER_REGIMES[reg],
            driver_rms=_avg(lambda r, rg=reg: r['physics'][rg]['driver_rms']),
            mean_fire_rate=_avg(lambda r, rg=reg: r['physics'][rg]['mean_relation_fire_rate']),
            abc_eligible_worlds=sum(1 for r in runs if r['physics'][reg]['abc_eligible'] > 0),
            abc_eligible_tasks=sum(r['physics'][reg]['abc_eligible'] for r in runs),
            old_eligible_worlds=sum(1 for r in runs if r['physics'][reg]['old_eligible'] > 0),
            g1_eligible_worlds=sum(1 for r in runs if r['physics'][reg]['g1_eligible'] > 0),
        )
        if reg in ('E0', 'E2', 'E3'):
            null_fpr_summary[reg] = {
                m: dict(
                    mean_fpr=_avg(lambda r, rg=reg, mn=m: r['null_fpr'][rg][mn]['false_approval_rate']),
                    total_false_slots=int(sum(r['null_fpr'][reg][m]['n_false_approved'] for r in runs)),
                    worlds_with_any_fp=int(sum(1 for r in runs if r['null_fpr'][reg][m]['n_false_approved'] > 0)),
                )
                for m in ('B0_frozen_v108', 'B2_flexible_dynamics_relations')
            }
        regime_tables[reg] = {}
        models_here = list(runs[0]['regimes'][reg].keys())
        for m in models_here:
            regime_tables[reg][m] = dict(
                base_mse=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['base_mse_128']['mse']),
                drv_mse=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['base_mse_128']['driver_axis_mse']),
                gamma_err_drv=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['gamma_err_drv']),
                gamma_err_all=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['gamma_err_all']),
                abc_mse=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['abc_mse_128']['mse']),
                old_mse=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['old_mse_144']['mse']),
                r112=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['disc_112']['recall']),
                r128=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['disc_128']['recall']),
                prec128=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['disc_128']['precision']),
                far128=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['disc_128']['false_approval_rate']),
                spec_th_err=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['disc_128']['spec_th_err']),
                spec_c_err=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['disc_128']['spec_c_err']),
                exact_set_ret=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['retention_128_to_144']['exact_set_retention'] if r['regimes'][rg][mn]['retention_128_to_144'] else None),
                zs_abc=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['zs_abc_112']['success']),
                post_abc=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['post_abc_128']['success']),
                old_plan=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['old_plan_144']['success']),
                g1_p4=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['g1_p4_144']['success']),
                g1_p0=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['g1_p0_144']['success']),
                g1_p4_ghost=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['g1_p4_144']['ghost_used']),
                val_abc=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['val_abc_128']['validity_strict_acc'] if r['regimes'][rg][mn]['val_abc_128'] else None),
                val_old=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['val_old_144']['validity_strict_acc'] if r['regimes'][rg][mn]['val_old_144'] else None),
                c5_remove=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['c5_remove']['success'] if r['regimes'][rg][mn]['c5_remove'] else None),
                c5_shuffle=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['c5_shuffle']['success'] if r['regimes'][rg][mn]['c5_shuffle'] else None),
                cpu=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['cpu_seconds']),
                params=_avg(lambda r, rg=reg, mn=m: r['regimes'][rg][mn]['budget']['parameters']),
            )

    # ---- Pre-Registered Hypothesis Families (H1..H6, Holm-Bonferroni) ----
    # H1: Structural dependency of B0 (E3 vs E0 on R@128, abc_mse, base_mse, and physical ABC eligibility)
    h1_tests = dict(
        b0_e3_vs_e0_r128=_paired(lambda r: r['regimes']['E3']['B0_frozen_v108']['disc_128']['recall'],
                                 lambda r: r['regimes']['E0']['B0_frozen_v108']['disc_128']['recall']),
        b0_e2_vs_e0_r128=_paired(lambda r: r['regimes']['E2']['B0_frozen_v108']['disc_128']['recall'],
                                 lambda r: r['regimes']['E0']['B0_frozen_v108']['disc_128']['recall']),
        b0_e3_vs_e0_abc_mse=_paired(lambda r: r['regimes']['E3']['B0_frozen_v108']['abc_mse_128']['mse'],
                                    lambda r: r['regimes']['E0']['B0_frozen_v108']['abc_mse_128']['mse']),
        phys_e3_vs_e0_abc_elig=_paired(lambda r: r['physics']['E3']['abc_eligible'],
                                       lambda r: r['physics']['E0']['abc_eligible']),
    )
    h1_h = _holm_adjust({k: t['perm_p_two_sided'] for k, t in h1_tests.items()})
    for k, t in h1_tests.items():
        t['p_holm'] = round(float(h1_h[k]), 6)

    # H2: Base dynamics generalization (B1 vs B0, B1 vs B3 neural, B1 vs B2_rel_only on base_mse across E0..E3)
    h2_tests = dict(
        e0_b1_vs_b0_base=_paired(lambda r: r['regimes']['E0']['B1_generic_dynamics_only']['base_mse_128']['mse'],
                                 lambda r: r['regimes']['E0']['B0_frozen_v108']['base_mse_128']['mse']),
        e1_b1_vs_b0_base=_paired(lambda r: r['regimes']['E1']['B1_generic_dynamics_only']['base_mse_128']['mse'],
                                 lambda r: r['regimes']['E1']['B0_frozen_v108']['base_mse_128']['mse']),
        e2_b1_vs_b0_base=_paired(lambda r: r['regimes']['E2']['B1_generic_dynamics_only']['base_mse_128']['mse'],
                                 lambda r: r['regimes']['E2']['B0_frozen_v108']['base_mse_128']['mse']),
        e3_b1_vs_b0_base=_paired(lambda r: r['regimes']['E3']['B1_generic_dynamics_only']['base_mse_128']['mse'],
                                 lambda r: r['regimes']['E3']['B0_frozen_v108']['base_mse_128']['mse']),
        e2_b1_vs_b3_base=_paired(lambda r: r['regimes']['E2']['B1_generic_dynamics_only']['base_mse_128']['mse'],
                                 lambda r: r['regimes']['E2']['B3_general_neural']['base_mse_128']['mse']),
        e3_b1_vs_b3_base=_paired(lambda r: r['regimes']['E3']['B1_generic_dynamics_only']['base_mse_128']['mse'],
                                 lambda r: r['regimes']['E3']['B3_general_neural']['base_mse_128']['mse']),
    )
    h2_h = _holm_adjust({k: t['perm_p_two_sided'] for k, t in h2_tests.items()})
    for k, t in h2_tests.items():
        t['p_holm'] = round(float(h2_h[k]), 6)

    # H3: Relation discovery restoration (B2 vs B1 on R@128 & abc_mse across E1..E3; B2 vs B2_rel_only on FAR)
    h3_tests = dict(
        e1_b2_vs_b1_abc_mse=_paired(lambda r: r['regimes']['E1']['B2_flexible_dynamics_relations']['abc_mse_128']['mse'],
                                    lambda r: r['regimes']['E1']['B1_generic_dynamics_only']['abc_mse_128']['mse']),
        e2_b2_vs_b1_abc_mse=_paired(lambda r: r['regimes']['E2']['B2_flexible_dynamics_relations']['abc_mse_128']['mse'],
                                    lambda r: r['regimes']['E2']['B1_generic_dynamics_only']['abc_mse_128']['mse']),
        e3_b2_vs_b1_abc_mse=_paired(lambda r: r['regimes']['E3']['B2_flexible_dynamics_relations']['abc_mse_128']['mse'],
                                    lambda r: r['regimes']['E3']['B1_generic_dynamics_only']['abc_mse_128']['mse']),
        e2_b2_vs_relonly_far=_paired(lambda r: r['regimes']['E2']['B2_flexible_dynamics_relations']['disc_128']['false_approval_rate'],
                                     lambda r: r['regimes']['E2']['B2_relations_only']['disc_128']['false_approval_rate']),
        e2_b2_vs_b0_r128=_paired(lambda r: r['regimes']['E2']['B2_flexible_dynamics_relations']['disc_128']['recall'],
                                 lambda r: r['regimes']['E2']['B0_frozen_v108']['disc_128']['recall']),
        e3_b2_vs_b0_r128=_paired(lambda r: r['regimes']['E3']['B2_flexible_dynamics_relations']['disc_128']['recall'],
                                 lambda r: r['regimes']['E3']['B0_frozen_v108']['disc_128']['recall']),
    )
    h3_h = _holm_adjust({k: t['perm_p_two_sided'] for k, t in h3_tests.items()})
    for k, t in h3_tests.items():
        t['p_holm'] = round(float(h3_h[k]), 6)

    # H4: Compositional reasoning restoration (B2 vs B1, B2 vs B3, B2 vs remove/shuffle across E1..E3)
    h4_tests = dict(
        e1_b2_vs_b1_post_abc=_paired(lambda r: r['regimes']['E1']['B2_flexible_dynamics_relations']['post_abc_128']['success'],
                                     lambda r: r['regimes']['E1']['B1_generic_dynamics_only']['post_abc_128']['success']),
        e2_b2_vs_b1_post_abc=_paired(lambda r: r['regimes']['E2']['B2_flexible_dynamics_relations']['post_abc_128']['success'],
                                     lambda r: r['regimes']['E2']['B1_generic_dynamics_only']['post_abc_128']['success']),
        e3_b2_vs_b1_post_abc=_paired(lambda r: r['regimes']['E3']['B2_flexible_dynamics_relations']['post_abc_128']['success'],
                                     lambda r: r['regimes']['E3']['B1_generic_dynamics_only']['post_abc_128']['success']),
        e2_b2_vs_b3_post_abc=_paired(lambda r: r['regimes']['E2']['B2_flexible_dynamics_relations']['post_abc_128']['success'],
                                     lambda r: r['regimes']['E2']['B3_general_neural']['post_abc_128']['success']),
        e2_b2_vs_remove=_paired(lambda r: r['regimes']['E2']['B2_flexible_dynamics_relations']['post_abc_128']['success'],
                                lambda r: r['regimes']['E2']['B2_flexible_dynamics_relations']['c5_remove']['success']),
        e2_b2_vs_shuffle=_paired(lambda r: r['regimes']['E2']['B2_flexible_dynamics_relations']['post_abc_128']['success'],
                                 lambda r: r['regimes']['E2']['B2_flexible_dynamics_relations']['c5_shuffle']['success']),
    )
    h4_h = _holm_adjust({k: t['perm_p_two_sided'] for k, t in h4_tests.items()})
    for k, t in h4_tests.items():
        t['p_holm'] = round(float(h4_h[k]), 6)

    # H5: E0 Non-Inferiority of B2 vs B0 (R@128 >= -0.05, Post ABC >= -0.05, OLD >= -0.05, ABC MSE <= +0.0010)
    def _ni_pair(fn_a, fn_b, margin, upper=False):
        sa, va = _vec(fn_a)
        sb, vb = _vec(fn_b)
        ma, mb = dict(zip(sa, va)), dict(zip(sb, vb))
        common = sorted(set(ma) & set(mb))
        xa, xb = [ma[s] for s in common], [mb[s] for s in common]
        st = _paired_upper_ni_stats(xa, xb, upper_margin=margin, seed=109) if upper else _paired_ni_stats(xa, xb, margin=margin, seed=109)
        st['n_eligible_worlds'] = len(common)
        return st

    h5_tests = dict(
        e0_r128_ni=_ni_pair(lambda r: r['regimes']['E0']['B2_flexible_dynamics_relations']['disc_128']['recall'],
                            lambda r: r['regimes']['E0']['B0_frozen_v108']['disc_128']['recall'], margin=-0.05),
        e0_post_abc_ni=_ni_pair(lambda r: r['regimes']['E0']['B2_flexible_dynamics_relations']['post_abc_128']['success'],
                                lambda r: r['regimes']['E0']['B0_frozen_v108']['post_abc_128']['success'], margin=-0.05),
        e0_old_plan_ni=_ni_pair(lambda r: r['regimes']['E0']['B2_flexible_dynamics_relations']['old_plan_144']['success'],
                                lambda r: r['regimes']['E0']['B0_frozen_v108']['old_plan_144']['success'], margin=-0.05),
        e0_abc_mse_upper_ni=_ni_pair(lambda r: r['regimes']['E0']['B2_flexible_dynamics_relations']['abc_mse_128']['mse'],
                                     lambda r: r['regimes']['E0']['B0_frozen_v108']['abc_mse_128']['mse'], margin=0.0010, upper=True),
    )

    # OOD & Adaptation summary
    ood_summary = {}
    for m in ('B0_frozen_v108', 'B1_generic_dynamics_only', 'B2_flexible_dynamics_relations', 'B3_general_neural'):
        ood_summary[m] = dict(
            ood_e1_base=_avg(lambda r, mn=m: r['ood_adapt'][mn]['ood_zero_adapt']['E1']['base_mse']),
            ood_e2_base=_avg(lambda r, mn=m: r['ood_adapt'][mn]['ood_zero_adapt']['E2']['base_mse']),
            ood_e3_base=_avg(lambda r, mn=m: r['ood_adapt'][mn]['ood_zero_adapt']['E3']['base_mse']),
            e2_adapt16_base=_avg(lambda r, mn=m: r['ood_adapt'][mn]['e2_after_16ep_base_mse']),
            e2_adapt16_abc=_avg(lambda r, mn=m: r['ood_adapt'][mn]['e2_after_16ep_abc_mse']),
            e2_adapt16_plan=_avg(lambda r, mn=m: r['ood_adapt'][mn]['e2_after_16ep_abc_plan']),
            e0_return_exact_ret=_avg(lambda r, mn=m: r['ood_adapt'][mn]['e0_return_retention']['exact_set_retention'] if r['ood_adapt'][mn]['e0_return_retention'] else None),
            e0_return_plan=_avg(lambda r, mn=m: r['ood_adapt'][mn]['e0_return_abc_plan']),
        )

    # H6 Resource summary
    h6_costs = dict(
        mean_peak_rss_mb=_avg(lambda r: r['peak_rss_mb']),
        total_self_transitions=int(sum(r['self_transitions'] for r in runs)),
        per_model_e2_cpu={m: regime_tables['E2'][m]['cpu'] for m in MAIN_MODELS},
        per_model_e0_cpu={m: regime_tables['E0'][m]['cpu'] for m in MAIN_MODELS},
        b2_vs_b0_e2_cpu=_paired(lambda r: r['regimes']['E2']['B2_flexible_dynamics_relations']['cpu_seconds'],
                                lambda r: r['regimes']['E2']['B0_frozen_v108']['cpu_seconds']),
    )

    # Preserve raw counterexamples (worlds where B2 had Null FP or E2/E3 Post-ABC failure)
    counterexamples = dict(
        b2_null_fp_worlds={
            reg: [dict(seed=r['seed'], n_fp=r['null_fpr'][reg]['B2_flexible_dynamics_relations']['n_false_approved'])
                  for r in runs if r['null_fpr'][reg]['B2_flexible_dynamics_relations']['n_false_approved'] > 0]
            for reg in ('E0', 'E2', 'E3')
        },
        b2_e2_post_abc_failures=[
            dict(seed=r['seed'], b2_post=r['regimes']['E2']['B2_flexible_dynamics_relations']['post_abc_128']['success'],
                 b0_post=r['regimes']['E2']['B0_frozen_v108']['post_abc_128']['success'],
                 b4_post=r['regimes']['E2']['B4_oracle_dynamics_diag']['post_abc_128']['success'])
            for r in runs
            if r['regimes']['E2']['B2_flexible_dynamics_relations']['post_abc_128']['success'] is not None
            and r['regimes']['E2']['B2_flexible_dynamics_relations']['post_abc_128']['success'] < 1.0
        ],
    )

    analysis = dict(
        version=V109_VERSION,
        platform=platform.platform(),
        n_worlds=n,
        physics=physics_summary,
        regimes=regime_tables,
        null_fpr=null_fpr_summary,
        ood_adapt=ood_summary,
        h1_structural_dependency=h1_tests,
        h2_base_dynamics_generalization=h2_tests,
        h3_relation_discovery_restoration=h3_tests,
        h4_compositional_restoration=h4_tests,
        h5_e0_preservation_ni=h5_tests,
        h6_resource_efficiency=h6_costs,
        counterexamples=counterexamples,
    )
    write_json(out / 'analysis.json', analysis)
    return analysis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds-file', default='docs/v109_confirmation_seeds.json')
    ap.add_argument('--out', default='results/v109_confirmation')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--slice', type=int, default=None)
    ap.add_argument('--analyze-only', action='store_true')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        a = analyze_v109_confirmation(out)
        print(json.dumps(dict(n_worlds=a['n_worlds'], physics=a['physics'], null_fpr=a['null_fpr']), indent=2))
        return

    sd = json.loads((ROOT / args.seeds_file).read_text(encoding='utf-8'))
    seeds = sd['seeds'][:args.slice] if args.slice is not None else sd['seeds']
    print(f"Running v0.10.9 confirmation on {len(seeds)} seeds with max_workers={min(args.workers, 2)} -> {out}", flush=True)

    done = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 2))) as ex:
        futs = {ex.submit(run_one_world, int(s), idx % 5, str(out)): int(s) for idx, s in enumerate(seeds)}
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res.get('cached'):
                print(f"[{done:2d}/{len(seeds)}] {res['label']} (cached)", flush=True)
            else:
                print(f"[{done:2d}/{len(seeds)}] {res['label']} wall={res['wall_seconds']:.1f}s", flush=True)

    a = analyze_v109_confirmation(out)
    print("\n=== V109 CONFIRMATION SUMMARY ===")
    print(json.dumps(dict(n_worlds=a['n_worlds'], physics=a['physics'], null_fpr=a['null_fpr'], ood_adapt=a['ood_adapt']), indent=2))


if __name__ == '__main__':
    main()
