"""Resumable CPU runner and environment-level statistical analyzer for ProtoMind v0.10.5.

Supports:
- Study A: Pre-registered non-inferiority confirmation of mscep_nsp_no_chain vs
  mscep_no_self_pump, mscep_full, balanced_pair_explore, and passive_random
  at 100% budget (144 eps = 2,304 transitions), including per-4-ep discovery history,
  first-approval transitions, revocation/re-approval tracking, Recall AUC, causal
  remove/shuffle controls, and old_slot_only vs old_full MSE decomposition.
- Study B: Exact same-seed sample-efficiency comparison at 50% (1,152) and 75% (1,728)
  transitions paired directly against the same seeds' 100% Study A runs.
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
from track_b_origin.representation import initial
from track_b_v05.environment import Episode
from track_b_v10.experiment import body_hash
from track_b_v101.experiment import (
    ROOT, code_digest, file_hash, make, suite, execute, prediction, discovery, save, restore,
)
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind
from tools.v104_experiment import (
    _experience_hash, _collect_step_by_step, _spec_estimation_errors, _run_causal_controls, _paired_env_stats,
)


V105_CONDITIONS = (
    'passive_random',
    'balanced_pair_explore',
    'mscep_full',
    'mscep_no_self_pump',
    'mscep_nsp_no_chain',
)

BUDGET_CONFIGS = {
    '100pct_2304': dict(
        schedule=(('old', 16), ('A', 32), ('B', 32), ('C', 32), ('ABC', 16), ('old', 16)),
        milestones=(16, 48, 80, 112, 128, 144),
        zero_shot=112,
        post=128,
        total=144,
    ),
    '75pct_1728': dict(
        schedule=(('old', 12), ('A', 24), ('B', 24), ('C', 24), ('ABC', 12), ('old', 12)),
        milestones=(12, 36, 60, 84, 96, 108),
        zero_shot=84,
        post=96,
        total=108,
    ),
    '50pct_1152': dict(
        schedule=(('old', 8), ('A', 16), ('B', 16), ('C', 16), ('ABC', 8), ('old', 8)),
        milestones=(8, 24, 40, 56, 64, 72),
        zero_shot=56,
        post=64,
        total=72,
    ),
}


def _eval_old_slot_only_mse(learner, seed, sp):
    """Evaluate fixed 'old' prediction MSE with non-old relation slots zeroed (isolates D2 vs D1/D5)."""
    ep_old = collect_blind('old', seed + 600000, 'eval/old', sp, length=48)
    x, a = ep_old.histories(), ep_old.actions
    _, targets = learner.predict(x, a, np.full(len(a), -1))
    source = np.roll(targets, 1)
    source[0] = -1
    p_all, _ = learner.predict(x, a, source)
    mse_all = float(np.mean((p_all - ep_old.outcomes) ** 2))

    tmp = deepcopy(learner)
    old_slot = sp.slot_old
    for k in list(tmp.net.blocks.keys()):
        if int(k) >= 5 and int(k) != old_slot:
            tmp.net.blocks[k].data.zero_()
    p_old, _ = tmp.predict(x, a, source)
    mse_old_only = float(np.mean((p_old - ep_old.outcomes) ** 2))
    return dict(mse_old_full=mse_all, mse_old_slot_only=mse_old_only,
                mse_d2_spurious_non_old=mse_all - mse_old_only)


def _trajectory_stats_budget(raw, sp, cfg):
    total_pairs = 0
    self_transitions = 0
    for ep in raw:
        a = ep.actions
        total_pairs += len(a) - 1
        self_transitions += int(np.sum(a[1:] == a[:-1]))

    # Compute phase boundaries dynamically for any budget (50%, 75%, 100%)
    phase_ranges = {}
    cur = 0
    for kind, count in cfg['schedule']:
        if kind not in phase_ranges:
            phase_ranges[kind] = (cur, cur + count)
        cur += count

    drv_axis = sp.axes[0]
    inter_spans = []
    inter_both_25 = 0
    inter_total = 0
    for name, r in sp.relations.items():
        p0, p1 = phase_ranges[r['phase']]
        s = r['slot']
        us = []
        for ep in raw[p0:p1]:
            x = ep.histories()[:, :6]
            a = ep.actions
            prev = np.roll(a, 1)
            prev[0] = -1
            m = (prev >= 0) & ((5 + 5 * prev + a) == s)
            if m.any():
                us.append(r['s_dir'] * x[m, r['k']])
        u_all = np.concatenate(us) if us else np.zeros(0, dtype=np.float32)
        if r['k'] != drv_axis:
            inter_total += 1
            if len(u_all) >= 2:
                inter_spans.append(float(np.ptp(u_all)))
                if float(np.max(u_all)) > 0.25 and float(np.max(-u_all)) > 0.25:
                    inter_both_25 += 1
            else:
                inter_spans.append(0.0)
    return dict(
        total_pair_opportunities=int(total_pairs),
        self_transitions=int(self_transitions),
        directed_pair_transitions=int(total_pairs - self_transitions),
        self_transition_rate=float(self_transitions / max(total_pairs, 1)),
        inter_mean_span=float(np.mean(inter_spans)) if inter_spans else 0.0,
        inter_both_tails_025_rate=float(inter_both_25 / max(inter_total, 1)),
    )


def run_one(condition, seed, index, out, budget_name='100pct_2304'):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = BUDGET_CONFIGS[budget_name]
    out = Path(out)
    label = f's{seed}_{condition}'
    ckpt = out / 'checkpoints' / f'{label}.pt'
    result_path = out / 'runs' / f'{label}.json'
    lock = dict(
        version='v0.10.5-minimal-ce',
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
            return dict(label=label, budget=budget_name, cached=True)

    if ckpt.exists():
        state = restore(ckpt)
        if state['lock'] != lock:
            raise ValueError(f'resume lock mismatch for {label}')
    else:
        learner = make('growth', index, seed + 7)
        explorer = CausalExcitationExplorer(policy=condition, seed=seed)
        state = dict(
            lock=lock,
            learner=learner,
            explorer=explorer,
            done=0,
            evaluations=[],
            discovery_trace=[],
            raw=[],
            body_sha256=body_hash(learner.base.model),
            explore_seconds=0.0,
            explore_cpu_seconds=0.0,
            wall_seconds=0.0,
            total_cpu_seconds=0.0,
        )
        state['evaluations'].append(dict(at=0, prediction=prediction(learner, seed), discovery=discovery(learner, seed)))

    learner = state['learner']
    explorer = state['explorer']
    sp = BlindWorldSpec(seed)
    flat = [kind for kind, n in cfg['schedule'] for _ in range(n)]
    milestones = set(cfg['milestones'])
    zs_at, post_at = cfg['zero_shot'], cfg['post']

    began = perf_counter()
    began_cpu = process_time()

    for n in range(state['done'], len(flat)):
        ep, esec, ecsec = _collect_step_by_step(flat[n], seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
        state['explore_seconds'] += esec
        state['explore_cpu_seconds'] += ecsec
        learner.observe(ep)
        state['raw'].append(ep)
        state['done'] = n + 1

        if (n + 1) % 4 == 0:
            d_step = discovery(learner, seed)
            state['discovery_trace'].append(dict(
                ep=n + 1,
                transitions=(n + 1) * 16,
                recall=d_step['recall'],
                matched=list(d_step['matched']),
                discovered=list(d_step['discovered']),
                approvals=d_step['approvals'],
                wrong_approvals=d_step['wrong_approvals'],
            ))

        if (n + 1) in milestones:
            disc = discovery(learner, seed)
            ev = dict(
                at=n + 1,
                prediction=prediction(learner, seed),
                discovery=disc,
                spec_errors=_spec_estimation_errors(disc),
            )
            if (n + 1) in (cfg['milestones'][0], total_eps):
                ev['old_mse_decomp'] = _eval_old_slot_only_mse(learner, seed, sp)
            if (n + 1) in (zs_at, post_at):
                ev['plans'] = [execute(learner, seed, t) for t in suite(seed)]
                if budget_name == '100pct_2304' and condition in ('mscep_nsp_no_chain', 'mscep_no_self_pump'):
                    ev['negative_controls'] = _run_causal_controls(learner, seed)
            state['evaluations'].append(ev)
            if (n + 1) in (zs_at, post_at):
                save(out / 'checkpoints' / f'{label}_ep{n + 1}.pt', state)
        assert body_hash(learner.base.model) == state['body_sha256'], 'inherited backbone changed'
        if state['done'] % 16 == 0:
            save(ckpt, state)

    state['wall_seconds'] += perf_counter() - began
    state['total_cpu_seconds'] += (process_time() - began_cpu)
    save(ckpt, state)

    # Compute per-relation discovery dynamics (first accurate approval, revocations, re-approvals, AUC)
    trace = state['discovery_trace']
    first_match_ep = {}
    revocations = 0
    reapprovals = 0
    prev_matched = set()
    for pt in trace:
        cur_m = set(pt['matched'])
        for s in cur_m:
            if s not in first_match_ep:
                first_match_ep[str(s)] = pt['ep']
            elif s not in prev_matched:
                reapprovals += 1
        for s in prev_matched:
            if s not in cur_m:
                revocations += 1
        prev_matched = cur_m
    zs_trace = [pt['recall'] for pt in trace if pt['ep'] <= zs_at]
    recall_auc_zs = float(np.mean(zs_trace)) if zs_trace else 0.0
    recall_auc_all = float(np.mean([pt['recall'] for pt in trace])) if trace else 0.0
    mean_first_trans = float(np.mean([ep * 16 for ep in first_match_ep.values()])) if first_match_ep else None

    budget = learner.budget()
    budget['real_transitions'] = int(sum(len(ep.actions) for ep in state['raw']))
    budget['explore_seconds'] = round(float(state['explore_seconds']), 4)
    budget['explore_cpu_seconds'] = round(float(state['explore_cpu_seconds']), 4)
    budget['wall_seconds'] = round(float(state['wall_seconds']), 4)
    budget['total_cpu_seconds'] = round(float(state['total_cpu_seconds']), 4)

    record = dict(
        lock=lock,
        done=state['done'],
        body_sha256=state['body_sha256'],
        experience_sha256=_experience_hash(state['raw']),
        host=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__),
        budget=budget,
        excitation_audit=_trajectory_stats_budget(state['raw'], sp, cfg),
        discovery_dynamics=dict(
            recall_auc_zs=recall_auc_zs,
            recall_auc_all=recall_auc_all,
            first_match_ep=first_match_ep,
            mean_first_discovery_transitions=mean_first_trans,
            revocations=int(revocations),
            reapprovals=int(reapprovals),
            trace=trace,
        ),
        events=learner.events,
        evaluations=state['evaluations'],
        metadata=sp.metadata(),
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(result_path, record)
    return dict(label=label, budget=budget_name, cached=False, total_cpu=budget['total_cpu_seconds'])


def _non_inferiority_stats(diffs, margin=0.05, seed=20261122):
    """One-sided non-inferiority test H0: mean(diff) <= -margin vs H1: mean(diff) > -margin.

    Computes exact paired bootstrap 95% CI (2.5% lower bound > -margin), shifted sign-flip
    permutation one-sided p-value, and paired t-test one-sided p-value.
    """
    base = _paired_env_stats(diffs, seed=seed)
    d = np.asarray(diffs, dtype=np.float64)
    shifted = d + float(margin)
    n = len(d)
    obs = float(np.mean(shifted))
    rng = np.random.default_rng(seed + 77)
    if n <= 16:
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        perm_vals = np.mean(bits * shifted[None, :], axis=1)
        ni_perm_p = float(np.mean(perm_vals >= obs - 1e-12))
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(50000, n))
        perm_vals = np.mean(signs * shifted[None, :], axis=1)
        ni_perm_p = float((1 + np.sum(perm_vals >= obs - 1e-12)) / (50000 + 1))
    base['ni_margin'] = float(margin)
    base['ni_pass_ci95'] = bool(base['ci95_low'] > -float(margin))
    base['ni_perm_p_one_sided'] = ni_perm_p
    base['ni_pass_p025'] = bool(ni_perm_p < 0.025)
    return base


def _holm_bonferroni(p_dict):
    """Apply Holm-Bonferroni FWER adjustment to a dict {name: raw_p}."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running_max = 0.0
    for rank, (name, p_val) in enumerate(items):
        adj = min(1.0, (m - rank) * float(p_val))
        running_max = max(running_max, adj)
        out[name] = dict(raw_p=float(p_val), holm_p=running_max)
    return out


def analyze_suite(directory, budget_name='100pct_2304', ni_margin=0.05):
    directory = Path(directory)
    cfg = BUDGET_CONFIGS[budget_name]
    zs_at, post_at, end_at, first_ms = cfg['zero_shot'], cfg['post'], cfg['total'], cfg['milestones'][0]

    runs = [json.loads(p.read_text()) for p in sorted((directory / 'runs').glob('*.json'))]
    seeds = sorted({r['lock']['seed'] for r in runs})
    present_conds = [c for c in V105_CONDITIONS if any(r['lock']['condition'] == c for r in runs)]

    def mean_or_none(vals):
        v = [x for x in vals if x is not None]
        return float(np.mean(v)) if v else None

    ref_cond = 'mscep_nsp_no_chain' if 'mscep_nsp_no_chain' in present_conds else present_conds[0]
    env_elig = []
    inelig_reasons = dict(oracle_gt_012=0, cf_le_016=0, frac_gt_010=0)
    for seed in seeds:
        r = next(x for x in runs if x['lock']['seed'] == seed and x['lock']['condition'] == ref_cond)
        ev_zs = next(e for e in r['evaluations'] if e['at'] == zs_at)
        real_tasks = [p for p in ev_zs['plans'] if p['tag'] != 'unreachable']
        elig = [p for p in real_tasks if p['eligible']]
        for p in real_tasks:
            if not p['eligible']:
                if p['oracle_best'] > 0.12:
                    inelig_reasons['oracle_gt_012'] += 1
                if not all(v > 0.16 for v in p['cf_best'].values()):
                    inelig_reasons['cf_le_016'] += 1
                if p['oracle_fraction'] > 0.10:
                    inelig_reasons['frac_gt_010'] += 1
        env_elig.append(dict(
            seed=seed,
            eligible_tasks=len(elig),
            total_tasks=len(real_tasks),
            eligibility_rate=len(elig) / len(real_tasks) if real_tasks else 0.0,
            tags=[p['tag'] for p in elig],
        ))

    summary = {}
    for cond in present_conds:
        cruns = sorted([r for r in runs if r['lock']['condition'] == cond], key=lambda x: x['lock']['seed'])
        per_seed = []
        all_elig_zs, all_elig_post, all_unreach = [], [], []
        by_type_zs = {t: [] for t in ('chain2', 'chain3', 'branch', 'converge')}
        by_type_post = {t: [] for t in ('chain2', 'chain3', 'branch', 'converge')}

        for r in cruns:
            ev_first = next(e for e in r['evaluations'] if e['at'] == first_ms)
            ev_zs = next(e for e in r['evaluations'] if e['at'] == zs_at)
            ev_post = next(e for e in r['evaluations'] if e['at'] == post_at)
            ev_end = next(e for e in r['evaluations'] if e['at'] == end_at)
            dz, dp, de = ev_zs['discovery'], ev_post['discovery'], ev_end['discovery']
            mp, me = set(dp['matched']), set(de['matched'])
            ret = (len(mp & me) / len(mp)) if mp else None
            old_first = next(p['mse'] for p in ev_first['prediction'] if p['kind'] == 'old')
            old_end = next(p['mse'] for p in ev_end['prediction'] if p['kind'] == 'old')
            decomp_end = ev_end.get('old_mse_decomp', {})
            ez = [p for p in ev_zs['plans'] if p['eligible']]
            ep_p = [p for p in ev_post['plans'] if p['eligible']]
            unr = [p for p in ev_zs['plans'] if p['tag'] == 'unreachable']
            all_elig_zs.extend(ez)
            all_elig_post.extend(ep_p)
            all_unreach.extend(unr)
            for p in ez:
                by_type_zs[p['tag']].append(int(p['success']))
            for p in ep_p:
                by_type_post[p['tag']].append(int(p['success']))
            se_zs = ev_zs.get('spec_errors', {})
            dyn = r.get('discovery_dynamics', {})
            per_seed.append(dict(
                seed=r['lock']['seed'],
                eligible_tasks=len(ez),
                zs_success=float(np.mean([int(p['success']) for p in ez])) if ez else None,
                zs_regret=float(np.mean([p['regret'] for p in ez])) if ez else None,
                post_success=float(np.mean([int(p['success']) for p in ep_p])) if ep_p else None,
                post_regret=float(np.mean([p['regret'] for p in ep_p])) if ep_p else None,
                recall_zs=dz['recall'],
                slot_recall_zs=dz['slot_recall'],
                precision_zs=dz['precision'],
                wrong_approval_zs=dz['wrong_approval_rate'],
                false_slot_zs=dz['false_slot_approval_rate'],
                null_fpr_zs=dz['null_candidate_false_positive_rate'],
                matched_zs=len(dz['matched']),
                th_mae_zs=se_zs.get('matched_th_mae'),
                c_rel_err_zs=se_zs.get('matched_c_rel_err'),
                recall_post=dp['recall'],
                precision_post=dp['precision'],
                wrong_approval_post=dp['wrong_approval_rate'],
                false_slot_post=dp['false_slot_approval_rate'],
                matched_post=len(dp['matched']),
                recall_end=de['recall'],
                retention=ret,
                dropped_post_end=sorted(mp - me),
                old_mse_first=old_first,
                old_mse_end=old_end,
                old_mse_delta=old_end - old_first,
                old_mse_slot_only_end=decomp_end.get('mse_old_slot_only'),
                old_mse_d2_spurious_end=decomp_end.get('mse_d2_spurious_non_old'),
                recall_auc_zs=dyn.get('recall_auc_zs'),
                recall_auc_all=dyn.get('recall_auc_all'),
                mean_first_discovery_transitions=dyn.get('mean_first_discovery_transitions'),
                revocations=dyn.get('revocations', 0),
                reapprovals=dyn.get('reapprovals', 0),
                excitation_audit=r.get('excitation_audit', {}),
                budget=r['budget'],
            ))

        summary[cond] = dict(
            runs=len(cruns),
            matched_zs_total=int(sum(x['matched_zs'] for x in per_seed)),
            matched_post_total=int(sum(x['matched_post'] for x in per_seed)),
            total_relations=7 * len(cruns),
            recall_zs=mean_or_none([x['recall_zs'] for x in per_seed]),
            slot_recall_zs=mean_or_none([x['slot_recall_zs'] for x in per_seed]),
            precision_zs=mean_or_none([x['precision_zs'] for x in per_seed]),
            wrong_approval_zs=mean_or_none([x['wrong_approval_zs'] for x in per_seed]),
            false_slot_zs=mean_or_none([x['false_slot_zs'] for x in per_seed]),
            null_fpr_zs=mean_or_none([x['null_fpr_zs'] for x in per_seed]),
            th_mae_zs=mean_or_none([x['th_mae_zs'] for x in per_seed]),
            c_rel_err_zs=mean_or_none([x['c_rel_err_zs'] for x in per_seed]),
            recall_post=mean_or_none([x['recall_post'] for x in per_seed]),
            precision_post=mean_or_none([x['precision_post'] for x in per_seed]),
            wrong_approval_post=mean_or_none([x['wrong_approval_post'] for x in per_seed]),
            false_slot_post=mean_or_none([x['false_slot_post'] for x in per_seed]),
            recall_end=mean_or_none([x['recall_end'] for x in per_seed]),
            retention=mean_or_none([x['retention'] for x in per_seed]),
            dropped_relations_total=int(sum(len(x['dropped_post_end']) for x in per_seed)),
            old_mse_first=mean_or_none([x['old_mse_first'] for x in per_seed]),
            old_mse_end=mean_or_none([x['old_mse_end'] for x in per_seed]),
            old_mse_delta=mean_or_none([x['old_mse_delta'] for x in per_seed]),
            old_mse_slot_only_end=mean_or_none([x['old_mse_slot_only_end'] for x in per_seed]),
            old_mse_d2_spurious_end=mean_or_none([x['old_mse_d2_spurious_end'] for x in per_seed]),
            recall_auc_zs=mean_or_none([x['recall_auc_zs'] for x in per_seed]),
            recall_auc_all=mean_or_none([x['recall_auc_all'] for x in per_seed]),
            mean_first_discovery_transitions=mean_or_none([x['mean_first_discovery_transitions'] for x in per_seed]),
            total_revocations=int(sum(x['revocations'] for x in per_seed)),
            total_reapprovals=int(sum(x['reapprovals'] for x in per_seed)),
            zs_success_env_mean=mean_or_none([x['zs_success'] for x in per_seed]),
            zs_success_task_pooled=float(np.mean([int(p['success']) for p in all_elig_zs])) if all_elig_zs else None,
            zs_regret_env_mean=mean_or_none([x['zs_regret'] for x in per_seed]),
            post_success_env_mean=mean_or_none([x['post_success'] for x in per_seed]),
            post_success_task_pooled=float(np.mean([int(p['success']) for p in all_elig_post])) if all_elig_post else None,
            post_regret_env_mean=mean_or_none([x['post_regret'] for x in per_seed]),
            per_task_type_zs={t: dict(n=len(v), rate=float(np.mean(v)) if v else None) for t, v in by_type_zs.items()},
            per_task_type_post={t: dict(n=len(v), rate=float(np.mean(v)) if v else None) for t, v in by_type_post.items()},
            unreachable_false_success=float(np.mean([int(p['success']) for p in all_unreach])) if all_unreach else None,
            mean_self_transition_rate=mean_or_none([x['excitation_audit'].get('self_transition_rate') for x in per_seed]),
            mean_inter_span=mean_or_none([x['excitation_audit'].get('inter_mean_span') for x in per_seed]),
            mean_parameters=mean_or_none([x['budget']['parameters'] for x in per_seed]),
            mean_aux_parameters=mean_or_none([x['budget']['auxiliary_parameters'] for x in per_seed]),
            mean_node_lut_scalars=mean_or_none([x['budget']['node_lut_scalars'] for x in per_seed]),
            mean_explore_cpu_seconds=mean_or_none([x['budget']['explore_cpu_seconds'] for x in per_seed]),
            mean_total_cpu_seconds=mean_or_none([x['budget']['total_cpu_seconds'] for x in per_seed]),
            mean_wall_seconds=mean_or_none([x['budget']['wall_seconds'] for x in per_seed]),
            per_seed=per_seed,
        )

    neg_controls = {}
    for ctrl_cond in ('mscep_nsp_no_chain', 'mscep_no_self_pump'):
        if ctrl_cond not in present_conds:
            continue
        mruns = [r for r in runs if r['lock']['condition'] == ctrl_cond]
        for ep_at, tag in ((zs_at, 'zs'), (post_at, 'post')):
            for mode in ('remove', 'shuffle'):
                env_succs, pooled = [], []
                for r in mruns:
                    ev = next(e for e in r['evaluations'] if e['at'] == ep_at)
                    if 'negative_controls' not in ev:
                        continue
                    elig = [p for p in ev['negative_controls'][mode] if p['eligible']]
                    if elig:
                        env_succs.append(float(np.mean([int(p['success']) for p in elig])))
                        pooled.extend(elig)
                if pooled:
                    neg_controls[f'{ctrl_cond}_{mode}_{tag}'] = dict(
                        env_mean=float(np.mean(env_succs)),
                        task_pooled=float(np.mean([int(p['success']) for p in pooled])),
                        eligible_envs=len(env_succs),
                        eligible_tasks=len(pooled),
                    )

    paired = {}
    holm_primary = {}
    if 'mscep_nsp_no_chain' in summary:
        p_by_s = {x['seed']: x for x in summary['mscep_nsp_no_chain']['per_seed']}
        for base in present_conds:
            if base == 'mscep_nsp_no_chain':
                continue
            b_by_s = {x['seed']: x for x in summary[base]['per_seed']}
            paired[f'no_chain_vs_{base}'] = dict(
                recall_zs=_non_inferiority_stats([p_by_s[s]['recall_zs'] - b_by_s[s]['recall_zs'] for s in seeds], margin=ni_margin, seed=301),
                recall_post=_non_inferiority_stats([p_by_s[s]['recall_post'] - b_by_s[s]['recall_post'] for s in seeds], margin=ni_margin, seed=302),
                recall_auc_zs=_paired_env_stats([p_by_s[s]['recall_auc_zs'] - b_by_s[s]['recall_auc_zs'] for s in seeds], seed=303),
                explore_cpu_seconds=_paired_env_stats([p_by_s[s]['budget']['explore_cpu_seconds'] - b_by_s[s]['budget']['explore_cpu_seconds'] for s in seeds], seed=304),
                total_cpu_seconds=_paired_env_stats([p_by_s[s]['budget']['total_cpu_seconds'] - b_by_s[s]['budget']['total_cpu_seconds'] for s in seeds], seed=305),
            )
        base_ps = {}
        for base in ('passive_random', 'balanced_pair_explore'):
            k = f'no_chain_vs_{base}'
            if k in paired:
                base_ps[k] = paired[k]['recall_zs']['perm_p_two_sided']
        if base_ps:
            holm_primary = _holm_bonferroni(base_ps)

    analysis = dict(
        version='v0.10.5-minimal-ce',
        budget_name=budget_name,
        real_transitions=cfg['total'] * 16,
        code_sha256=code_digest(),
        run_count=len(runs),
        environment_units=len(seeds),
        seeds=seeds,
        eligibility=dict(
            eligible_envs=int(sum(x['eligible_tasks'] > 0 for x in env_elig)),
            total_envs=len(env_elig),
            eligible_tasks=int(sum(x['eligible_tasks'] for x in env_elig)),
            total_tasks=int(sum(x['total_tasks'] for x in env_elig)),
            per_env_mean_rate=float(np.mean([x['eligibility_rate'] for x in env_elig])),
            ineligibility_reasons=inelig_reasons,
            per_env=env_elig,
        ),
        conditions=summary,
        negative_controls=neg_controls,
        paired_comparisons=paired,
        holm_primary_baselines_r_zs=holm_primary,
    )
    write_json(directory / 'analysis.json', analysis)
    return analysis


def analyze_study_b_cross_budget(dir_100, dir_75, dir_50, out_path, ni_margin=0.05):
    """Exact same-seed cross-budget comparison across 50%, 75%, and 100% budgets."""
    a100 = json.loads((Path(dir_100) / 'analysis.json').read_text())
    a75 = json.loads((Path(dir_75) / 'analysis.json').read_text())
    a50 = json.loads((Path(dir_50) / 'analysis.json').read_text())
    shared_seeds = sorted(set(a100['seeds']) & set(a75['seeds']) & set(a50['seeds']))
    assert len(shared_seeds) > 0, 'no shared seeds across 50%/75%/100% budgets'

    def by_seed(a_obj, cond):
        return {x['seed']: x for x in a_obj['conditions'][cond]['per_seed']}

    cross = dict(
        shared_seeds=shared_seeds,
        n_envs=len(shared_seeds),
        no_chain_75_vs_balanced_100=dict(
            recall_zs=_non_inferiority_stats(
                [by_seed(a75, 'mscep_nsp_no_chain')[s]['recall_zs'] - by_seed(a100, 'balanced_pair_explore')[s]['recall_zs'] for s in shared_seeds],
                margin=ni_margin, seed=401,
            ),
            recall_post=_non_inferiority_stats(
                [by_seed(a75, 'mscep_nsp_no_chain')[s]['recall_post'] - by_seed(a100, 'balanced_pair_explore')[s]['recall_post'] for s in shared_seeds],
                margin=ni_margin, seed=402,
            ),
            total_cpu=_paired_env_stats(
                [by_seed(a75, 'mscep_nsp_no_chain')[s]['budget']['total_cpu_seconds'] - by_seed(a100, 'balanced_pair_explore')[s]['budget']['total_cpu_seconds'] for s in shared_seeds],
                seed=403,
            ),
        ),
        no_chain_75_vs_passive_100=dict(
            recall_zs=_non_inferiority_stats(
                [by_seed(a75, 'mscep_nsp_no_chain')[s]['recall_zs'] - by_seed(a100, 'passive_random')[s]['recall_zs'] for s in shared_seeds],
                margin=ni_margin, seed=404,
            ),
            recall_post=_non_inferiority_stats(
                [by_seed(a75, 'mscep_nsp_no_chain')[s]['recall_post'] - by_seed(a100, 'passive_random')[s]['recall_post'] for s in shared_seeds],
                margin=ni_margin, seed=405,
            ),
        ),
        no_chain_75_vs_no_chain_100=dict(
            recall_zs=_paired_env_stats(
                [by_seed(a75, 'mscep_nsp_no_chain')[s]['recall_zs'] - by_seed(a100, 'mscep_nsp_no_chain')[s]['recall_zs'] for s in shared_seeds],
                seed=406,
            ),
        ),
        no_chain_50_vs_passive_50=dict(
            recall_zs=_paired_env_stats(
                [by_seed(a50, 'mscep_nsp_no_chain')[s]['recall_zs'] - by_seed(a50, 'passive_random')[s]['recall_zs'] for s in shared_seeds],
                seed=407,
            ),
        ),
        no_chain_75_vs_passive_75=dict(
            recall_zs=_paired_env_stats(
                [by_seed(a75, 'mscep_nsp_no_chain')[s]['recall_zs'] - by_seed(a75, 'passive_random')[s]['recall_zs'] for s in shared_seeds],
                seed=408,
            ),
        ),
        no_chain_50_vs_no_self_pump_50=dict(
            recall_zs=_non_inferiority_stats(
                [by_seed(a50, 'mscep_nsp_no_chain')[s]['recall_zs'] - by_seed(a50, 'mscep_no_self_pump')[s]['recall_zs'] for s in shared_seeds],
                margin=ni_margin, seed=409,
            ),
        ),
        no_chain_75_vs_no_self_pump_75=dict(
            recall_zs=_non_inferiority_stats(
                [by_seed(a75, 'mscep_nsp_no_chain')[s]['recall_zs'] - by_seed(a75, 'mscep_no_self_pump')[s]['recall_zs'] for s in shared_seeds],
                margin=ni_margin, seed=410,
            ),
        ),
        summary_by_budget={},
    )
    for b_tag, a_obj in (('50pct_1152', a50), ('75pct_1728', a75), ('100pct_2304', a100)):
        cross['summary_by_budget'][b_tag] = {}
        for cond in V105_CONDITIONS:
            sub = [by_seed(a_obj, cond)[s] for s in shared_seeds]
            zs_v = [x['zs_success'] for x in sub if x['zs_success'] is not None]
            ps_v = [x['post_success'] for x in sub if x['post_success'] is not None]
            ft_v = [x['mean_first_discovery_transitions'] for x in sub if x['mean_first_discovery_transitions'] is not None]
            cross['summary_by_budget'][b_tag][cond] = dict(
                recall_zs=float(np.mean([x['recall_zs'] for x in sub])),
                recall_post=float(np.mean([x['recall_post'] for x in sub])),
                recall_auc_zs=float(np.mean([x['recall_auc_zs'] for x in sub])),
                precision_zs=float(np.mean([x['precision_zs'] for x in sub if x['precision_zs'] is not None])),
                wrong_approval_zs=float(np.mean([x['wrong_approval_zs'] for x in sub if x['wrong_approval_zs'] is not None])),
                false_slot_zs=float(np.mean([x['false_slot_zs'] for x in sub if x['false_slot_zs'] is not None])),
                zs_success_env=float(np.mean(zs_v)) if zs_v else None,
                post_success_env=float(np.mean(ps_v)) if ps_v else None,
                mean_first_discovery_transitions=float(np.mean(ft_v)) if ft_v else None,
                total_revocations=int(sum(x['revocations'] for x in sub)),
                total_reapprovals=int(sum(x['reapprovals'] for x in sub)),
                total_cpu=float(np.mean([x['budget']['total_cpu_seconds'] for x in sub])),
            )
    write_json(Path(out_path), cross)
    return cross


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--budget', choices=list(BUDGET_CONFIGS.keys()), default='100pct_2304')
    p.add_argument('--seeds', nargs='+', type=int)
    p.add_argument('--seed-file', type=Path)
    p.add_argument('--seed-slice', type=int, default=None, help='Use first K seeds from seed-file (e.g. 16 for Study B)')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--conditions', nargs='+', default=list(V105_CONDITIONS))
    args = p.parse_args()

    if args.seed_file is not None:
        seeds = json.loads(args.seed_file.read_text())['seeds']
        if args.seed_slice is not None:
            seeds = seeds[:args.seed_slice]
    elif args.seeds:
        seeds = args.seeds
    else:
        raise ValueError('Provide --seeds or --seed-file')

    conds = [c for c in V105_CONDITIONS if c in args.conditions]
    jobs = [(c, s, i % 5, args.out, args.budget) for i, s in enumerate(seeds) for c in conds]
    if jobs:
        with ProcessPoolExecutor(max_workers=min(args.workers, 2)) as ex:
            futs = {ex.submit(run_one, *j): j for j in jobs}
            for fut in as_completed(futs):
                print(json.dumps(fut.result()), flush=True)

    analysis = analyze_suite(args.out, budget_name=args.budget)
    el = analysis['eligibility']
    print(f"\n=== v0.10.5 Suite Summary ({args.budget}, N={el['total_envs']} envs) ===")
    print(f"Eligible envs: {el['eligible_envs']}/{el['total_envs']} | Eligible tasks: {el['eligible_tasks']}/{el['total_tasks']} (rate {el['per_env_mean_rate']:.4f})")
    for cond, s in analysis['conditions'].items():
        zse = f"{s['zs_success_env_mean']:.3f}" if s['zs_success_env_mean'] is not None else 'N/A'
        pse = f"{s['post_success_env_mean']:.3f}" if s['post_success_env_mean'] is not None else 'N/A'
        p_zs = f"{s['precision_zs']:.3f}" if s['precision_zs'] is not None else 'N/A'
        fs_zs = f"{s['false_slot_zs']:.4f}" if s['false_slot_zs'] is not None else 'N/A'
        ret = f"{s['retention']:.3f}" if s['retention'] is not None else 'N/A'
        print(
            f"  {cond:24s} | R_zs={s['recall_zs']:.3f} ({s['matched_zs_total']:3d}/{s['total_relations']}) "
            f"R_post={s['recall_post']:.3f} ({s['matched_post_total']:3d}/{s['total_relations']}) "
            f"AUC={s['recall_auc_zs']:.3f} | Prec={p_zs} FSlot={fs_zs} | ZS={zse} Post={pse} | "
            f"Ret={ret} oldOnly={s['old_mse_slot_only_end']:.5f} D2={s['old_mse_d2_spurious_end']:.5f} | "
            f"expCPU={s['mean_explore_cpu_seconds']:.2f}s totCPU={s['mean_total_cpu_seconds']:.2f}s"
        )


if __name__ == '__main__':
    main()
