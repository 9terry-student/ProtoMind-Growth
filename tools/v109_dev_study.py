"""Phase 3: Initial Mechanism Study for ProtoMind Track B v0.10.9 (E-A1: Invariant Driver Removal).

Evaluates B0 (Frozen v0.10.8), B1 (Generic Dynamics Only), B2 (Flexible Dynamics + Relations),
B2_dense_ridge (dev alternative), B2_relations_only (C5 ablation), B3 (General Neural N2),
and B4 (Evaluator-only Oracle Dynamics upper bound) across E0 (1.00), E1 (0.97), E2 (0.85), E3 (0.70)
on 8 fresh v0.10.9 dev seeds (strictly disjoint from all 327 prior seeds).

Measures C1 (Base Dynamics), C2 (Relation Discovery & Null-World FPR), C3 (Compositional Planning),
C4 (Context Validity & Exact 4-Way Retention), C5 (Causal Ablations), and Section 7
(Within-Family, OOD Zero-Adaptation, Budgeted Adaptation E0->E2(16), Old-Family Return).
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
from time import process_time
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_origin.representation import advance, initial
from track_b_v05.environment import Episode
from track_b_v101.context_validity import RelationValidityTracker
from track_b_v101.contextual_gate import BlindContextualGate
from track_b_v101.experiment import ROOT, make
from track_b_v101.general_dynamics_learner import FlexibleDynamicsLearner, GeneralNeuralLearner
from track_b_v101.generalized_driver_world import (
    CONTEXT_ID,
    DRIVER_REGIMES,
    GeneralizedDriverSpec,
    GeneralizedDriverWorld,
    audit_driver_regime_physics,
    build_generalized_abc_suite,
    build_generalized_g1_ghost_suite,
    build_generalized_old_suite,
    stable_str_offset,
)
from track_b_v101.no_aux_sgd import NoAuxSGDLearner
from track_b_v101.pre_action_planner import execute_policy_v108
from track_b_v101.targeted_verifier import TargetedContextVerifier, TargetedVerifierExplorer
from tools.v107_experiment import _peak_rss_mb_64
from tools.v108_dev_benchmark import (
    _eval_validity_accuracy,
    all_prior_excluded_seeds_v108,
)


V109_DEV_SEEDS = [2026112209100001 + i for i in range(8)]
REGIME_ORDER = ('E0', 'E1', 'E2', 'E3')

# 144-episode within-family continual schedule (old -> A -> B -> C -> ABC -> old)
V109_SCHEDULE_144 = (
    ('old', 16), ('A', 32), ('B', 32), ('C', 32), ('ABC', 16), ('old', 16),
)


def all_prior_excluded_seeds_v109(include_dev=True):
    s = set(all_prior_excluded_seeds_v108(include_dev=True))
    p = ROOT / 'docs/v108_confirmation_seeds.json'
    if p.exists():
        s |= set(int(x) for x in json.loads(p.read_text(encoding='utf-8')).get('seeds', []))
    if include_dev:
        s |= set(V109_DEV_SEEDS)
    return sorted(s)


class _OracleDynamicsLearner(NoAuxSGDLearner):
    """Evaluator-only B4 upper-bound diagnostic: exact true base dynamics + frozen 1D Hinge discovery.
    NEVER exposed to B0..B3; kept strictly inside evaluator script.
    """

    def __init__(self, model, cells, edges, seed, true_spec):
        super().__init__(model, cells, edges, seed)
        self._true_spec = true_spec
        self._oracle_world = GeneralizedDriverWorld('ABC', seed, spec=true_spec, null_world=True)
        self.gamma = true_spec.gamma.copy()
        self.driver_axis = np.full(6, true_spec.axes[0], dtype=np.int32)
        self.use_outcome_node = True

    def _build_node_bank(self, all_rows, excl_slots):
        self.gamma = self._true_spec.gamma.copy()
        self.driver_axis = np.full(6, self._true_spec.axes[0], dtype=np.int32)
        self.use_outcome_node = True
        return (
            {act: np.zeros((0, 6), np.float32) for act in range(5)},
            {act: np.zeros((0, 6), np.float32) for act in range(5)},
        )

    def _true_g(self, x_obs, act_arr):
        y_base = self._oracle_world.base_transition_only(x_obs[:, :6], act_arr)
        return (y_base - self.gamma[None, :] * x_obs[:, :6]).astype(np.float32)

    def _lut_lookup(self, x_obs, act_arr):
        return self._true_g(x_obs, act_arr)

    def _eval_node_bank(self, bank_x, bank_r, x_obs, act_arr, base_obs=None):
        g = self._true_g(x_obs, act_arr)
        if base_obs is not None:
            y_node = self.gamma[None, :] * x_obs[:, :6] + g
            return (y_node - base_obs).astype(np.float32)
        return g


def collect_generalized_episode(kind, seed, ep_idx, sp, learner, explorer, length=16, null_world=False):
    env = GeneralizedDriverWorld(kind, seed, spec=sp, null_world=null_world)
    obs = env.reset()
    history = initial(obs)
    explorer.begin_episode(learner, obs, ep_idx, length=length)
    actions, outcomes = [], []
    prev = -1
    for t in range(length):
        a = int(explorer.choose_action(learner, history, prev, t, length))
        nxt = env.step(a)
        actions.append(a)
        outcomes.append(nxt)
        history = advance(history, a, nxt)
        prev = a
    return Episode(f'e/{ep_idx}', initial(obs), np.asarray(actions, dtype=np.int64), np.stack(outcomes))


def collect_shared_stream(seed, sp, body_idx, schedule=V109_SCHEDULE_144, null_world=False, seed_offset=0):
    """Collect a deterministic shared experience stream so B0..B4 see IDENTICAL observations & actions."""
    ref = make('growth', body_idx, seed + 7)
    # Use a neutral blind explorer (FlexibleDynamicsLearner B2) or balanced explorer;
    # here we use B0's explorer on a B0 reference learner so B0 has zero disadvantage on stream collection!
    exp_learner = NoAuxSGDLearner(ref.base.model, ref.cells, ref.base.edges, seed + 7)
    gate = BlindContextualGate(mode='blind_recent_fit', recent_n=4, decay=0.40, act_thresh=0.05, min_energy=0.003, cadence=1, seed=seed)
    verifier = TargetedContextVerifier(gate=gate, stale_fit_eps_off=7, stale_fit_eps_on=9, max_ep_targets=2, window_eps=16, max_probes_per_window=5, shift_cooldown_eps=4, seed=seed)
    explorer = TargetedVerifierExplorer(verifier=verifier, mode='targeted', seed=seed, target_bonus=18.0, max_steered_steps_per_ep=4)

    episodes = []
    ep_idx = 0
    for kind, cnt in schedule:
        for _ in range(cnt):
            ep_seed = int(seed + 1000 + seed_offset + ep_idx * 53 + stable_str_offset(sp.regime, 500))
            ep = collect_generalized_episode(kind, ep_seed, ep_idx, sp, exp_learner, explorer, length=16, null_world=null_world)
            exp_learner.observe(ep)
            gate.update(exp_learner, ep_num=ep_idx + 1)
            verifier.observe_after_update(exp_learner, ep_num=ep_idx + 1)
            episodes.append((kind, ep))
            ep_idx += 1
    return episodes


def eval_base_and_regime_mse(learner, seed, sp, kind='ABC', null_world=False, n_steps=48):
    """Evaluate holdout prediction MSE (total, driver-axis, non-driver-axis).

    When null_world=True, evaluates the learner's pure BASE DYNAMICS component
    (gamma * x + _lut_lookup(x, a), with relation blocks disabled) against exact
    relation-free base physics — cleanly isolating C1 base-dynamics accuracy!
    """
    k_id = CONTEXT_ID.get(kind, 11)
    r_seed = int(seed + 600000 + k_id * 119 + stable_str_offset(sp.regime, 500) + (777 if null_world else 0))
    env = GeneralizedDriverWorld(kind, r_seed, spec=sp, null_world=null_world)
    obs0 = env.reset()
    rng = np.random.default_rng(r_seed + 97)
    acts = rng.integers(5, size=n_steps)
    outs = np.stack([env.step(int(a)) for a in acts])
    ep = Episode('eval', initial(obs0), acts, outs)
    x = ep.histories()
    a = ep.actions
    y = ep.outcomes

    if isinstance(learner, GeneralNeuralLearner):
        prev_a = np.where(np.sum(x[:, 18:23], axis=1) > 0, np.argmax(x[:, 18:23], axis=1), -1)
        if null_world:
            prev_a = np.full(len(a), -1, dtype=np.int64)  # Base action-only prediction for MLP
        pred = learner.predict_batch(x[:, :6], a, prev_a)
    elif null_world and getattr(learner, 'use_outcome_node', False):
        pred = (learner.gamma[None, :] * x[:, :6] + learner._lut_lookup(x[:, :6], a)).astype(np.float32)
    else:
        _, _, tgt = learner.base.nodes(x, a)
        src = np.roll(tgt, 1)
        src[0] = -1
        pred, _ = learner.predict(x, a, src, planning=False)

    sq = (pred - y) ** 2
    per_axis = [round(float(np.mean(sq[:, d])), 6) for d in range(6)]
    drv = sp.axes[0]
    return dict(
        mse=round(float(np.mean(sq)), 6),
        driver_axis_mse=per_axis[drv],
        non_driver_mse=round(float(np.mean([per_axis[d] for d in range(6) if d != drv])), 6),
        per_axis_mse=per_axis,
    )


def eval_discovery_generalized(learner, sp):
    """Exact discovery evaluation against GeneralizedDriverSpec truth (C2 metrics)."""
    if isinstance(learner, GeneralNeuralLearner):
        return dict(recall=0.0, precision=0.0, false_approval_rate=0.0, n_discovered=0, n_true_found=0, n_false_found=0, spec_th_err=None, spec_c_err=None, axis_acc=None)
    truth_by_slot = {int(r['slot']): r for r in sp.relations.values()}
    disc_slots = {int(s) for s in learner.discovered}
    true_found = disc_slots & set(truth_by_slot.keys())
    false_found = disc_slots - set(truth_by_slot.keys())
    th_errs, c_errs, axis_ok = [], [], []
    for s in sorted(true_found):
        tr = truth_by_slot[s]
        est = learner.discovered_specs.get(s)
        if est is not None:
            ax_match = (int(est['k']) == int(tr['k']) and int(est['d']) == int(tr['d']) and float(est['s_dir']) == float(tr['s_dir']))
            axis_ok.append(float(ax_match))
            if ax_match:
                th_errs.append(abs(float(est['th']) - float(tr['th'])))
                c_errs.append(abs(float(est['c']) - float(tr['c'])))
    n_non_true_slots = 20 - len(truth_by_slot)
    return dict(
        recall=round(len(true_found) / len(truth_by_slot), 4),
        precision=round(len(true_found) / max(len(disc_slots), 1), 4) if disc_slots else 1.0,
        false_approval_rate=round(len(false_found) / max(n_non_true_slots, 1), 4),
        n_discovered=len(disc_slots),
        n_true_found=len(true_found),
        n_false_found=len(false_found),
        true_found_slots=sorted(true_found),
        axis_acc=round(float(np.mean(axis_ok)), 4) if axis_ok else None,
        spec_th_err=round(float(np.mean(th_errs)), 5) if th_errs else None,
        spec_c_err=round(float(np.mean(c_errs)), 5) if c_errs else None,
    )


def eval_plan_tasks(learner, tracker, sp, tasks, policy='P4_pre_action_validity', fresh_context=False):
    elig = [t for t in tasks if t.get('eligible')]
    if not elig:
        return dict(n=0, success=None, error=None)
    succs, errs = [], []
    for t in elig:
        env = GeneralizedDriverWorld(t['world_kind'], t['reset_seed'], spec=sp, disable=t.get('disabled', ()))
        env.reset()
        env.obs = np.array(t['start'][:6], dtype=np.float32, copy=True)
        if isinstance(learner, GeneralNeuralLearner):
            res = learner.plan_execute(env, t['start'], t['horizon'], t['axis'], t['goal'], tolerance=t['tolerance'])
        else:
            res = execute_policy_v108(
                learner, env, t['start'], t['horizon'], t['axis'], t['goal'],
                policy=policy, tracker=tracker, tolerance=t['tolerance'], fresh_context=fresh_context,
            )
        succs.append(float(res['success']))
        errs.append(float(res['error']))
    return dict(n=len(elig), success=round(float(np.mean(succs)), 4), error=round(float(np.mean(errs)), 5))


def _make_model(model_name, body_idx, seed, sp):
    if model_name == 'B3_general_neural':
        return GeneralNeuralLearner(seed=seed + 7, hidden=128, steps_per_ep=24, batch_size=64)
    ref = make('growth', body_idx, seed + 7)
    m, c, e = ref.base.model, ref.cells, ref.base.edges
    if model_name == 'B0_frozen_v108':
        return NoAuxSGDLearner(m, c, e, seed + 7)
    if model_name == 'B1_generic_dynamics_only':
        return FlexibleDynamicsLearner(m, c, e, seed + 7, enable_relations=False, dynamics_mode='per_axis_cv')
    if model_name == 'B2_flexible_dynamics_relations':
        return FlexibleDynamicsLearner(m, c, e, seed + 7, enable_relations=True, dynamics_mode='per_axis_cv')
    if model_name == 'B2_dense_ridge_dev':
        return FlexibleDynamicsLearner(m, c, e, seed + 7, enable_relations=True, dynamics_mode='dense_multi_axis')
    if model_name == 'B2_relations_only':
        return FlexibleDynamicsLearner(m, c, e, seed + 7, enable_relations=True, linear_base_only=True)
    if model_name == 'B4_oracle_dynamics_diag':
        return _OracleDynamicsLearner(m, c, e, seed + 7, true_spec=sp)
    raise ValueError(model_name)


def run_dev_world(seed, body_idx):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = (
        'B0_frozen_v108',
        'B1_generic_dynamics_only',
        'B2_flexible_dynamics_relations',
        'B2_dense_ridge_dev',
        'B2_relations_only',
        'B3_general_neural',
        'B4_oracle_dynamics_diag',
    )

    out = dict(seed=int(seed), physics={}, regimes={}, null_fpr={}, ood_adapt={})
    e0_trained = {}
    e0_trackers = {}

    for reg in REGIME_ORDER:
        sp = GeneralizedDriverSpec(seed, regime=reg)
        out['physics'][reg] = audit_driver_regime_physics(seed, regime=reg)
        episodes = collect_shared_stream(seed, sp, body_idx)
        abc_suite = build_generalized_abc_suite(seed, sp)
        old_suite = build_generalized_old_suite(seed, sp)
        g1_suite = build_generalized_g1_ghost_suite(seed, sp, kind='old', n_tasks=4)

        reg_res = {}
        for mname in models:
            t0 = process_time()
            learner = _make_model(mname, body_idx, seed, sp)
            gate = None if isinstance(learner, GeneralNeuralLearner) else BlindContextualGate(
                mode='blind_recent_fit', recent_n=4, decay=0.40, act_thresh=0.05, min_energy=0.003, cadence=1, seed=seed,
            )
            tracker = None if isinstance(learner, GeneralNeuralLearner) else RelationValidityTracker()

            zs_abc = None
            post_abc = None
            disc_112 = None
            disc_128 = None
            base_mse_128 = None
            abc_mse_128 = None
            old_mse_144 = None
            old_plan_144 = None
            g1_p4_144 = None
            g1_p0_144 = None
            val_abc_128 = None
            val_old_144 = None
            c5_remove = None
            c5_shuffle = None

            for idx, (kind, ep) in enumerate(episodes):
                learner.observe(ep)
                if gate is not None:
                    gate.update(learner, ep_num=idx + 1)
                    tracker.update(learner, ep_num=idx + 1)
                ep_num = idx + 1
                if ep_num == 112:
                    disc_112 = eval_discovery_generalized(learner, sp)
                    zs_abc = eval_plan_tasks(learner, tracker, sp, abc_suite, policy='P4_pre_action_validity')
                elif ep_num == 128:
                    disc_128 = eval_discovery_generalized(learner, sp)
                    base_mse_128 = eval_base_and_regime_mse(learner, seed, sp, kind='ABC', null_world=True)
                    abc_mse_128 = eval_base_and_regime_mse(learner, seed, sp, kind='ABC', null_world=False)
                    post_abc = eval_plan_tasks(learner, tracker, sp, abc_suite, policy='P4_pre_action_validity')
                    if tracker is not None:
                        val_abc_128 = _eval_validity_accuracy(learner, tracker, sp, 'ABC')
                    # C5 causal remove/shuffle on B2
                    if mname == 'B2_flexible_dynamics_relations':
                        saved = {k: v.detach().clone() for k, v in learner.net.blocks.items()}
                        try:
                            with torch.no_grad():
                                for k in learner.net.blocks:
                                    if int(k) >= 5:
                                        learner.net.blocks[k].zero_()
                            c5_remove = eval_plan_tasks(learner, tracker, sp, abc_suite, policy='P4_pre_action_validity')
                            dkeys = sorted([k for k in saved if int(k) >= 5])
                            with torch.no_grad():
                                for ik, k in enumerate(dkeys):
                                    learner.net.blocks[k].copy_(saved[dkeys[(ik + 1) % len(dkeys)]])
                            c5_shuffle = eval_plan_tasks(learner, tracker, sp, abc_suite, policy='P4_pre_action_validity')
                        finally:
                            with torch.no_grad():
                                for k, v in saved.items():
                                    learner.net.blocks[k].copy_(v)
                elif ep_num == 144:
                    old_mse_144 = eval_base_and_regime_mse(learner, seed, sp, kind='old', null_world=False)
                    old_plan_144 = eval_plan_tasks(learner, tracker, sp, old_suite, policy='P4_pre_action_validity')
                    g1_p4_144 = eval_plan_tasks(learner, tracker, sp, g1_suite, policy='P4_pre_action_validity')
                    g1_p0_144 = eval_plan_tasks(learner, tracker, sp, g1_suite, policy='P0_always_on')
                    if tracker is not None:
                        val_old_144 = _eval_validity_accuracy(learner, tracker, sp, 'old')

            cpu_s = round(float(process_time() - t0), 3)
            drv = sp.axes[0]
            gamma_err_all = None
            gamma_err_drv = None
            if not isinstance(learner, GeneralNeuralLearner):
                gamma_err_all = round(float(np.mean(np.abs(learner.gamma - sp.gamma))), 5)
                gamma_err_drv = round(float(abs(float(learner.gamma[drv]) - float(sp.gamma[drv]))), 5)

            reg_res[mname] = dict(
                cpu_seconds=cpu_s,
                gamma_err_all=gamma_err_all,
                gamma_err_drv=gamma_err_drv,
                base_mse_128=base_mse_128,
                abc_mse_128=abc_mse_128,
                old_mse_144=old_mse_144,
                disc_112=disc_112,
                disc_128=disc_128,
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

        out['regimes'][reg] = reg_res

        # Null-World False Approval Rate check on B0 and B2 (48 episodes of pure base dynamics, 0 relations!)
        null_eps = collect_shared_stream(seed, sp, body_idx, schedule=(('ABC', 48),), null_world=True, seed_offset=90000)
        null_r = {}
        for mname in ('B0_frozen_v108', 'B2_flexible_dynamics_relations'):
            nl = _make_model(mname, body_idx, seed + 333, sp)
            for _, ep in null_eps:
                nl.observe(ep)
            null_r[mname] = dict(n_false_approved=len(nl.discovered), false_approval_rate=round(len(nl.discovered) / 20.0, 4))
        out['null_fpr'][reg] = null_r

    # Section 7: OOD Zero-Adaptation (E0 -> E1/E2/E3), Budgeted Adaptation (E0 -> E2 16 eps), Old-Family Return (E0)
    sp_e0 = GeneralizedDriverSpec(seed, regime='E0')
    sp_e2 = GeneralizedDriverSpec(seed, regime='E2')
    adapt_eps = collect_shared_stream(seed, sp_e2, body_idx, schedule=(('ABC', 16),), seed_offset=50000)
    abc_e0 = build_generalized_abc_suite(seed, sp_e0)
    abc_e2 = build_generalized_abc_suite(seed, sp_e2)

    for mname, lrn in e0_trained.items():
        tr = e0_trackers[mname]
        ood_zero = {}
        for target_reg in ('E1', 'E2', 'E3'):
            sp_t = GeneralizedDriverSpec(seed, regime=target_reg)
            ood_zero[target_reg] = dict(
                base_mse=eval_base_and_regime_mse(lrn, seed, sp_t, kind='ABC', null_world=True)['mse'],
                abc_mse=eval_base_and_regime_mse(lrn, seed, sp_t, kind='ABC', null_world=False)['mse'],
            )
        # Budgeted adaptation on E2 (16 eps) -> note: clone so original E0 state isn't clobbered
        lrn_ad = deepcopy(lrn)
        tr_ad = deepcopy(tr) if tr is not None else None
        slots_before = set(int(s) for s in lrn_ad.discovered)
        for idx_a, (_, ep_a) in enumerate(adapt_eps):
            lrn_ad.observe(ep_a)
            if tr_ad is not None:
                tr_ad.update(lrn_ad, ep_num=144 + idx_a + 1)
        slots_after = set(int(s) for s in lrn_ad.discovered)
        out['ood_adapt'][mname] = dict(
            ood_zero_adapt=ood_zero,
            e2_after_16ep_base_mse=eval_base_and_regime_mse(lrn_ad, seed, sp_e2, kind='ABC', null_world=True)['mse'],
            e2_after_16ep_abc_mse=eval_base_and_regime_mse(lrn_ad, seed, sp_e2, kind='ABC', null_world=False)['mse'],
            e2_after_16ep_abc_plan=eval_plan_tasks(lrn_ad, tr_ad, sp_e2, abc_e2, policy='P4_pre_action_validity')['success'],
            e0_return_exact_set_retention=round(len(slots_before & slots_after) / max(len(slots_before), 1), 4) if slots_before else None,
            e0_return_abc_plan=eval_plan_tasks(lrn_ad, tr_ad, sp_e0, abc_e0, policy='P4_pre_action_validity')['success'],
        )
    return out


def main():
    prior = set(all_prior_excluded_seeds_v109(include_dev=False))
    assert set(V109_DEV_SEEDS).isdisjoint(prior), 'V109_DEV_SEEDS overlaps prior seeds!'
    print(f"Verified V109_DEV_SEEDS ({len(V109_DEV_SEEDS)}) strictly disjoint from {len(prior)} prior seeds.", flush=True)

    runs = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_dev_world, s, idx % 5): s for idx, s in enumerate(V109_DEV_SEEDS)}
        for fut in as_completed(futs):
            r = fut.result()
            runs.append(r)
            e2_b0 = r['regimes']['E2']['B0_frozen_v108']
            e2_b2 = r['regimes']['E2']['B2_flexible_dynamics_relations']
            e3_b0 = r['regimes']['E3']['B0_frozen_v108']
            e3_b2 = r['regimes']['E3']['B2_flexible_dynamics_relations']
            print(
                f"[Dev {len(runs)}/{len(V109_DEV_SEEDS)}] seed={r['seed']} "
                f"E2 base(B0={e2_b0['base_mse_128']['mse']:.5f} B2={e2_b2['base_mse_128']['mse']:.5f}) R128(B0={e2_b0['disc_128']['recall']:.2f} B2={e2_b2['disc_128']['recall']:.2f}) | "
                f"E3 base(B0={e3_b0['base_mse_128']['mse']:.5f} B2={e3_b2['base_mse_128']['mse']:.5f}) R128(B0={e3_b0['disc_128']['recall']:.2f} B2={e3_b2['disc_128']['recall']:.2f})",
                flush=True,
            )

    runs.sort(key=lambda x: x['seed'])

    def _avg(lst):
        xs = [x for x in lst if x is not None]
        return round(float(np.mean(xs)), 5) if xs else None

    summary = dict(n_worlds=len(runs), physics={}, regimes={}, null_fpr={}, ood_adapt={})
    for reg in REGIME_ORDER:
        summary['physics'][reg] = dict(
            driver_rms=_avg([r['physics'][reg]['driver_rms'] for r in runs]),
            mean_fire_rate=_avg([r['physics'][reg]['mean_relation_fire_rate'] for r in runs]),
            abc_elig_total=sum(r['physics'][reg]['abc_eligible'] for r in runs),
            old_elig_total=sum(r['physics'][reg]['old_eligible'] for r in runs),
            g1_elig_total=sum(r['physics'][reg]['g1_eligible'] for r in runs),
        )
        summary['null_fpr'][reg] = {
            m: _avg([r['null_fpr'][reg][m]['false_approval_rate'] for r in runs])
            for m in ('B0_frozen_v108', 'B2_flexible_dynamics_relations')
        }
        summary['regimes'][reg] = {}
        for m in runs[0]['regimes'][reg]:
            summary['regimes'][reg][m] = dict(
                base_mse=_avg([r['regimes'][reg][m]['base_mse_128']['mse'] for r in runs]),
                drv_mse=_avg([r['regimes'][reg][m]['base_mse_128']['driver_axis_mse'] for r in runs]),
                gamma_err_drv=_avg([r['regimes'][reg][m]['gamma_err_drv'] for r in runs]),
                abc_mse=_avg([r['regimes'][reg][m]['abc_mse_128']['mse'] for r in runs]),
                old_mse=_avg([r['regimes'][reg][m]['old_mse_144']['mse'] for r in runs]),
                r112=_avg([r['regimes'][reg][m]['disc_112']['recall'] for r in runs]),
                r128=_avg([r['regimes'][reg][m]['disc_128']['recall'] for r in runs]),
                prec128=_avg([r['regimes'][reg][m]['disc_128']['precision'] for r in runs]),
                far128=_avg([r['regimes'][reg][m]['disc_128']['false_approval_rate'] for r in runs]),
                zs_abc=_avg([r['regimes'][reg][m]['zs_abc_112']['success'] for r in runs]),
                post_abc=_avg([r['regimes'][reg][m]['post_abc_128']['success'] for r in runs]),
                old_plan=_avg([r['regimes'][reg][m]['old_plan_144']['success'] for r in runs]),
                g1_p4=_avg([r['regimes'][reg][m]['g1_p4_144']['success'] for r in runs]),
                g1_p0=_avg([r['regimes'][reg][m]['g1_p0_144']['success'] for r in runs]),
                cpu=_avg([r['regimes'][reg][m]['cpu_seconds'] for r in runs]),
            )
    for m in runs[0]['ood_adapt']:
        summary['ood_adapt'][m] = dict(
            ood_e1_base=_avg([r['ood_adapt'][m]['ood_zero_adapt']['E1']['base_mse'] for r in runs]),
            ood_e2_base=_avg([r['ood_adapt'][m]['ood_zero_adapt']['E2']['base_mse'] for r in runs]),
            ood_e3_base=_avg([r['ood_adapt'][m]['ood_zero_adapt']['E3']['base_mse'] for r in runs]),
            e2_adapt16_base=_avg([r['ood_adapt'][m]['e2_after_16ep_base_mse'] for r in runs]),
            e2_adapt16_abc=_avg([r['ood_adapt'][m]['e2_after_16ep_abc_mse'] for r in runs]),
            e2_adapt16_plan=_avg([r['ood_adapt'][m]['e2_after_16ep_abc_plan'] for r in runs]),
            e0_ret=_avg([r['ood_adapt'][m]['e0_return_exact_set_retention'] for r in runs]),
            e0_ret_plan=_avg([r['ood_adapt'][m]['e0_return_abc_plan'] for r in runs]),
        )

    out_dir = ROOT / 'results/v109_development'
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / 'v109_dev_study_v2.json', dict(summary=summary, runs=runs))
    print("\n=== V109 PHASE 3 DEV SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
