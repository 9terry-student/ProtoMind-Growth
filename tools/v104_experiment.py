"""Resumable CPU runner and environment-level statistical analyzer for ProtoMind v0.10.4.

Tests Self-Pump-Free Multi-Step Causal Excitation (mscep_no_self_pump) against
passive_random, balanced_pair_explore, balanced_pair_2x_grow_cpu, mscep_full,
mscep_t1_only, and exact 1-factor ablations (mscep_nsp_no_chain, mscep_nsp_no_surprise,
mscep_nsp_one_sided) under exact matched experience (2,304 transitions) and frozen v0.10.2 learner.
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
    ROOT, SCHEDULE, ZERO_SHOT, POST,
    code_digest, file_hash, make, suite, execute, prediction, discovery, save, restore, is_match,
)
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.worlds import BlindWorld, BlindWorldSpec


V104_CONDITIONS = (
    'passive_random',
    'balanced_pair_explore',
    'balanced_pair_2x_grow_cpu',
    'mscep_t1_only',
    'mscep_full',
    'mscep_no_self_pump',
    'mscep_nsp_no_chain',
    'mscep_nsp_no_surprise',
    'mscep_nsp_one_sided',
)


def _experience_hash(raw):
    d = hashlib.sha256()
    for ep in raw:
        d.update(ep.history.tobytes())
        d.update(ep.actions.tobytes())
        d.update(ep.outcomes.tobytes())
    return d.hexdigest()


def _collect_step_by_step(kind, ep_seed, ep_idx, sp, learner, explorer, length=16):
    env = BlindWorld(kind, ep_seed, spec=sp)
    obs0 = env.reset()
    start = initial(obs0)
    t0 = perf_counter()
    c0 = process_time()
    explorer.begin_episode(learner, obs0, ep_idx, length=length)
    actions = np.empty(length, dtype=np.int64)
    outs = np.empty((length, 6), dtype=np.float32)
    cur_obs = obs0.copy()
    prev_a = -1
    for t in range(length):
        a = explorer.choose_action(learner, cur_obs, prev_a, t, length=length)
        actions[t] = a
        explorer.record_transition(prev_a, a, cur_obs)
        nxt = env.step(int(a))
        outs[t] = nxt
        cur_obs = nxt
        prev_a = a
    return Episode(f'e/{ep_idx}', start, actions, outs), perf_counter() - t0, process_time() - c0


def _trajectory_excitation_stats(raw, sp):
    """Evaluator-only audit of self-transition opportunity cost and intermediate-axis tail span."""
    total_pairs = 0
    self_transitions = 0
    for ep in raw:
        a = ep.actions
        total_pairs += len(a) - 1
        self_transitions += int(np.sum(a[1:] == a[:-1]))

    phase_ranges = {'old': (0, 16), 'A': (16, 48), 'B': (48, 80), 'C': (80, 112)}
    drv_axis = sp.axes[0]
    inter_spans, inter_max_pos, inter_max_neg = [], [], []
    inter_both_sides_hit = 0
    inter_total = 0
    slot_rows_all = []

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
        slot_rows_all.append(len(u_all))
        if r['k'] != drv_axis:
            inter_total += 1
            if len(u_all) >= 2:
                inter_spans.append(float(np.ptp(u_all)))
                mp = float(np.max(u_all))
                mn = float(np.max(-u_all))
                inter_max_pos.append(mp)
                inter_max_neg.append(mn)
                if mp > 0.25 and mn > 0.25:
                    inter_both_sides_hit += 1
            else:
                inter_spans.append(0.0)
                inter_max_pos.append(0.0)
                inter_max_neg.append(0.0)

    return dict(
        total_pair_opportunities=int(total_pairs),
        self_transitions=int(self_transitions),
        directed_pair_transitions=int(total_pairs - self_transitions),
        self_transition_rate=float(self_transitions / max(total_pairs, 1)),
        mean_phase_slot_rows=float(np.mean(slot_rows_all)) if slot_rows_all else 0.0,
        inter_mean_span=float(np.mean(inter_spans)) if inter_spans else 0.0,
        inter_mean_max_pos=float(np.mean(inter_max_pos)) if inter_max_pos else 0.0,
        inter_mean_max_neg=float(np.mean(inter_max_neg)) if inter_max_neg else 0.0,
        inter_both_tails_025_rate=float(inter_both_sides_hit / max(inter_total, 1)),
    )


def _spec_estimation_errors(disc):
    """Compute threshold MAE and slope relative error on matched and discovered true-slot relations."""
    truth = disc['truth']
    specs = disc['specs']
    matched = set(disc['matched'])
    th_err_m, c_rel_m = [], []
    th_err_d, c_rel_d = [], []
    for s in disc['discovered']:
        if s not in truth and str(s) not in truth:
            continue
        t = truth.get(s, truth.get(str(s)))
        sp_hat = specs.get(s, specs.get(str(s)))
        if sp_hat is None:
            continue
        if sp_hat['k'] == t['k'] and sp_hat['d'] == t['d'] and sp_hat['s_dir'] == t['s_dir']:
            te = abs(float(sp_hat['th']) - float(t['th']))
            ce = abs(float(sp_hat['c']) - float(t['c'])) / max(abs(float(t['c'])), 1e-6)
            th_err_d.append(te)
            c_rel_d.append(ce)
            if s in matched:
                th_err_m.append(te)
                c_rel_m.append(ce)
    return dict(
        matched_th_mae=float(np.mean(th_err_m)) if th_err_m else None,
        matched_c_rel_err=float(np.mean(c_rel_m)) if c_rel_m else None,
        discovered_th_mae=float(np.mean(th_err_d)) if th_err_d else None,
        discovered_c_rel_err=float(np.mean(c_rel_d)) if c_rel_d else None,
    )


def _run_causal_controls(learner, seed):
    out = {}
    for mode in ('remove', 'shuffle'):
        control = deepcopy(learner)
        keys = [k for k in control.net.blocks if int(k) >= 5]
        weights = {k: control.net.blocks[k].detach().clone() for k in keys}
        for k in keys:
            control.net.blocks[k].data.zero_()
        if mode == 'shuffle' and keys:
            slots = [s for s in range(5, 30) if (s - 5) // 5 != (s - 5) % 5]
            destinations = np.random.default_rng(seed + 391).permutation(slots)
            for k, dest in zip(keys, destinations):
                control.net.add(int(dest))
                control.net.blocks[str(dest)].data.copy_(weights[k])
        out[mode] = [execute(control, seed, t) for t in suite(seed)]
    return out


def run_one(condition, seed, index, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out)
    label = f's{seed}_{condition}'
    ckpt = out / 'checkpoints' / f'{label}.pt'
    result_path = out / 'runs' / f'{label}.json'
    lock = dict(
        version='v0.10.4-nsp',
        code_sha256=code_digest(),
        seed=int(seed),
        bootstrap=int(index),
        condition=condition,
        bootstrap_sha256=file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{index}.pt'),
        protocol=json.loads((ROOT / 'track_b_v101/protocol.json').read_text()),
    )
    total_eps = sum(n for _, n in SCHEDULE)
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if existing['lock'] != lock:
            raise ValueError(f'result lock mismatch for {label}')
        if existing['done'] == total_eps:
            return dict(label=label, cached=True)

    policy_name = 'balanced_pair_explore' if condition == 'balanced_pair_2x_grow_cpu' else condition

    if ckpt.exists():
        state = restore(ckpt)
        if state['lock'] != lock:
            raise ValueError(f'resume lock mismatch for {label}')
    else:
        learner = make('growth', index, seed + 7)
        explorer = CausalExcitationExplorer(policy=policy_name, seed=seed)
        state = dict(
            lock=lock,
            learner=learner,
            explorer=explorer,
            done=0,
            evaluations=[],
            raw=[],
            body_sha256=body_hash(learner.base.model),
            explore_seconds=0.0,
            explore_cpu_seconds=0.0,
            extra_grow_seconds=0.0,
            wall_seconds=0.0,
            total_cpu_seconds=0.0,
        )
        state['evaluations'].append(dict(at=0, prediction=prediction(learner, seed), discovery=discovery(learner, seed)))

    learner = state['learner']
    explorer = state['explorer']
    sp = BlindWorldSpec(seed)
    flat = [kind for kind, n in SCHEDULE for _ in range(n)]
    began = perf_counter()
    began_cpu = process_time()

    for n in range(state['done'], len(flat)):
        ep, esec, ecsec = _collect_step_by_step(flat[n], seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
        state['explore_seconds'] += esec
        state['explore_cpu_seconds'] = state.get('explore_cpu_seconds', 0.0) + ecsec
        learner.observe(ep)
        if condition == 'balanced_pair_2x_grow_cpu' and len(learner.curves) % 2 == 0 and len(learner.curves) % 4 != 0:
            t_eg = perf_counter()
            learner.grow()
            eg_sec = perf_counter() - t_eg
            learner.train_seconds += eg_sec
            state['extra_grow_seconds'] += eg_sec
        state['raw'].append(ep)
        state['done'] = n + 1

        if n + 1 in (16, 48, 80, ZERO_SHOT, POST, len(flat)):
            disc = discovery(learner, seed)
            ev = dict(
                at=n + 1,
                prediction=prediction(learner, seed),
                discovery=disc,
                spec_errors=_spec_estimation_errors(disc),
            )
            if n + 1 in (ZERO_SHOT, POST):
                ev['plans'] = [execute(learner, seed, t) for t in suite(seed)]
                if condition in ('mscep_no_self_pump', 'mscep_full'):
                    ev['negative_controls'] = _run_causal_controls(learner, seed)
            state['evaluations'].append(ev)
            if n + 1 in (ZERO_SHOT, POST):
                save(out / 'checkpoints' / f'{label}_ep{n + 1}.pt', state)
        assert body_hash(learner.base.model) == state['body_sha256'], 'inherited backbone changed'
        if state['done'] % 16 == 0:
            save(ckpt, state)

    state['wall_seconds'] += perf_counter() - began
    state['total_cpu_seconds'] = state.get('total_cpu_seconds', 0.0) + (process_time() - began_cpu)
    save(ckpt, state)
    budget = learner.budget()
    budget['real_transitions'] = int(sum(len(ep.actions) for ep in state['raw']))
    budget['explore_seconds'] = round(float(state['explore_seconds']), 4)
    budget['explore_cpu_seconds'] = round(float(state.get('explore_cpu_seconds', 0.0)), 4)
    budget['extra_grow_seconds'] = round(float(state['extra_grow_seconds']), 4)
    budget['wall_seconds'] = round(float(state['wall_seconds']), 4)
    budget['total_cpu_seconds'] = round(float(state.get('total_cpu_seconds', 0.0)), 4)

    record = dict(
        lock=lock,
        done=state['done'],
        body_sha256=state['body_sha256'],
        experience_sha256=_experience_hash(state['raw']),
        host=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__),
        budget=budget,
        excitation_audit=_trajectory_excitation_stats(state['raw'], sp),
        events=learner.events,
        evaluations=state['evaluations'],
        metadata=sp.metadata(),
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(result_path, record)
    return dict(label=label, cached=False, wall_seconds=budget['wall_seconds'])


def _paired_env_stats(diffs, seed=20261121):
    """Environment-level paired statistics: mean, SD, SE, W/T/L, bootstrap 95% CI, permutation & Wilcoxon p."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se_d = float(sd_d / np.sqrt(n)) if n > 1 else 0.0
    wins = int(np.sum(d > 1e-12))
    ties = int(np.sum(np.abs(d) <= 1e-12))
    losses = int(np.sum(d < -1e-12))

    # Deterministic paired bootstrap 95% CI (10,000 resamples)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10000, n))
    boot_means = np.mean(d[idx], axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))

    # Paired sign-flip permutation p-value (exact if n <= 16, else 50,000 Monte Carlo)
    obs_abs = abs(mean_d)
    if n <= 16:
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        perm_means = np.abs(np.mean(bits * d[None, :], axis=1))
        perm_p = float(np.mean(perm_means >= obs_abs - 1e-12))
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(50000, n))
        perm_means = np.abs(np.mean(signs * d[None, :], axis=1))
        perm_p = float((1 + np.sum(perm_means >= obs_abs - 1e-12)) / (50000 + 1))

    # Wilcoxon signed-rank exact/MC p-value on non-zero differences
    nz = d[np.abs(d) > 1e-12]
    m = len(nz)
    if m == 0:
        wilcoxon_p = 1.0
    else:
        abs_nz = np.abs(nz)
        order = np.argsort(abs_nz)
        ranks = np.empty(m, dtype=np.float64)
        i = 0
        while i < m:
            j = i
            while j + 1 < m and abs(abs_nz[order[j + 1]] - abs_nz[order[i]]) <= 1e-12:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            i = j + 1
        obs_w = abs(float(np.sum(np.sign(nz) * ranks)))
        if m <= 16:
            bits = ((np.arange(1 << m)[:, None] >> np.arange(m)) & 1) * 2 - 1
            w_dist = np.abs(bits @ ranks)
            wilcoxon_p = float(np.mean(w_dist >= obs_w - 1e-12))
        else:
            signs = rng.choice(np.array([-1.0, 1.0]), size=(50000, m))
            w_dist = np.abs(signs @ ranks)
            wilcoxon_p = float((1 + np.sum(w_dist >= obs_w - 1e-12)) / (50000 + 1))

    return dict(
        n_envs=n,
        mean_diff=mean_d,
        sd_diff=sd_d,
        se_diff=se_d,
        ci95_low=ci_lo,
        ci95_high=ci_hi,
        min_diff=float(np.min(d)),
        max_diff=float(np.max(d)),
        wins=wins,
        ties=ties,
        losses=losses,
        perm_p_two_sided=perm_p,
        wilcoxon_p_two_sided=wilcoxon_p,
    )


def analyze(directory):
    directory = Path(directory)
    runs = [json.loads(p.read_text()) for p in sorted((directory / 'runs').glob('*.json'))]
    seeds = sorted({r['lock']['seed'] for r in runs})
    present_conds = [c for c in V104_CONDITIONS if any(r['lock']['condition'] == c for r in runs)]

    def mean_or_none(vals):
        v = [x for x in vals if x is not None]
        return float(np.mean(v)) if v else None

    # Per-environment eligibility and ineligibility diagnosis
    ref_cond = 'mscep_no_self_pump' if 'mscep_no_self_pump' in present_conds else present_conds[0]
    env_elig = []
    inelig_reasons = dict(oracle_gt_012=0, cf_le_016=0, frac_gt_010=0)
    for seed in seeds:
        r = next(x for x in runs if x['lock']['seed'] == seed and x['lock']['condition'] == ref_cond)
        ev112 = next(e for e in r['evaluations'] if e['at'] == ZERO_SHOT)
        real_tasks = [p for p in ev112['plans'] if p['tag'] != 'unreachable']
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
        all_elig_112, all_elig_128, all_unreach = [], [], []
        by_type_112 = {t: [] for t in ('chain2', 'chain3', 'branch', 'converge')}
        by_type_128 = {t: [] for t in ('chain2', 'chain3', 'branch', 'converge')}

        for r in cruns:
            ev16 = next(e for e in r['evaluations'] if e['at'] == 16)
            ev48 = next(e for e in r['evaluations'] if e['at'] == 48)
            ev80 = next(e for e in r['evaluations'] if e['at'] == 80)
            ev112 = next(e for e in r['evaluations'] if e['at'] == ZERO_SHOT)
            ev128 = next(e for e in r['evaluations'] if e['at'] == POST)
            ev144 = next(e for e in r['evaluations'] if e['at'] == 144)
            d112, d128, d144 = ev112['discovery'], ev128['discovery'], ev144['discovery']
            m128, m144 = set(d128['matched']), set(d144['matched'])
            ret = (len(m128 & m144) / len(m128)) if m128 else None
            dropped_128_144 = sorted(m128 - m144)
            old16 = next(p['mse'] for p in ev16['prediction'] if p['kind'] == 'old')
            old144 = next(p['mse'] for p in ev144['prediction'] if p['kind'] == 'old')
            e112 = [p for p in ev112['plans'] if p['eligible']]
            e128 = [p for p in ev128['plans'] if p['eligible']]
            unr = [p for p in ev112['plans'] if p['tag'] == 'unreachable']
            all_elig_112.extend(e112)
            all_elig_128.extend(e128)
            all_unreach.extend(unr)
            for p in e112:
                by_type_112[p['tag']].append(int(p['success']))
            for p in e128:
                by_type_128[p['tag']].append(int(p['success']))

            se112 = ev112.get('spec_errors', {})
            se128 = ev128.get('spec_errors', {})
            ex_aud = r.get('excitation_audit', {})
            per_seed.append(dict(
                seed=r['lock']['seed'],
                eligible_tasks=len(e112),
                zs_success=float(np.mean([int(p['success']) for p in e112])) if e112 else None,
                zs_regret=float(np.mean([p['regret'] for p in e112])) if e112 else None,
                post_success=float(np.mean([int(p['success']) for p in e128])) if e128 else None,
                post_regret=float(np.mean([p['regret'] for p in e128])) if e128 else None,
                recall_16=ev16['discovery']['recall'],
                recall_48=ev48['discovery']['recall'],
                recall_80=ev80['discovery']['recall'],
                recall_112=d112['recall'],
                slot_recall_112=d112['slot_recall'],
                precision_112=d112['precision'],
                wrong_approval_112=d112['wrong_approval_rate'],
                false_slot_112=d112['false_slot_approval_rate'],
                null_fpr_112=d112['null_candidate_false_positive_rate'],
                matched_112=len(d112['matched']),
                th_mae_112=se112.get('matched_th_mae'),
                c_rel_err_112=se112.get('matched_c_rel_err'),
                recall_128=d128['recall'],
                precision_128=d128['precision'],
                wrong_approval_128=d128['wrong_approval_rate'],
                false_slot_128=d128['false_slot_approval_rate'],
                matched_128=len(d128['matched']),
                th_mae_128=se128.get('matched_th_mae'),
                c_rel_err_128=se128.get('matched_c_rel_err'),
                recall_144=d144['recall'],
                retention=ret,
                dropped_128_144=dropped_128_144,
                old_mse_16=old16,
                old_mse_144=old144,
                old_mse_delta=old144 - old16,
                excitation_audit=ex_aud,
                budget=r['budget'],
            ))

        summary[cond] = dict(
            runs=len(cruns),
            matched_112_total=int(sum(x['matched_112'] for x in per_seed)),
            matched_128_total=int(sum(x['matched_128'] for x in per_seed)),
            total_relations=7 * len(cruns),
            recall_curve={
                '16': mean_or_none([x['recall_16'] for x in per_seed]),
                '48': mean_or_none([x['recall_48'] for x in per_seed]),
                '80': mean_or_none([x['recall_80'] for x in per_seed]),
                '112': mean_or_none([x['recall_112'] for x in per_seed]),
                '128': mean_or_none([x['recall_128'] for x in per_seed]),
                '144': mean_or_none([x['recall_144'] for x in per_seed]),
            },
            recall_112=mean_or_none([x['recall_112'] for x in per_seed]),
            slot_recall_112=mean_or_none([x['slot_recall_112'] for x in per_seed]),
            precision_112=mean_or_none([x['precision_112'] for x in per_seed]),
            wrong_approval_112=mean_or_none([x['wrong_approval_112'] for x in per_seed]),
            false_slot_112=mean_or_none([x['false_slot_112'] for x in per_seed]),
            null_fpr_112=mean_or_none([x['null_fpr_112'] for x in per_seed]),
            th_mae_112=mean_or_none([x['th_mae_112'] for x in per_seed]),
            c_rel_err_112=mean_or_none([x['c_rel_err_112'] for x in per_seed]),
            recall_128=mean_or_none([x['recall_128'] for x in per_seed]),
            precision_128=mean_or_none([x['precision_128'] for x in per_seed]),
            wrong_approval_128=mean_or_none([x['wrong_approval_128'] for x in per_seed]),
            false_slot_128=mean_or_none([x['false_slot_128'] for x in per_seed]),
            th_mae_128=mean_or_none([x['th_mae_128'] for x in per_seed]),
            c_rel_err_128=mean_or_none([x['c_rel_err_128'] for x in per_seed]),
            recall_144=mean_or_none([x['recall_144'] for x in per_seed]),
            retention=mean_or_none([x['retention'] for x in per_seed]),
            dropped_relations_total=int(sum(len(x['dropped_128_144']) for x in per_seed)),
            old_mse_16=mean_or_none([x['old_mse_16'] for x in per_seed]),
            old_mse_144=mean_or_none([x['old_mse_144'] for x in per_seed]),
            old_mse_delta=mean_or_none([x['old_mse_delta'] for x in per_seed]),
            zs_success_env_mean=mean_or_none([x['zs_success'] for x in per_seed]),
            zs_success_task_pooled=float(np.mean([int(p['success']) for p in all_elig_112])) if all_elig_112 else None,
            zs_regret_env_mean=mean_or_none([x['zs_regret'] for x in per_seed]),
            post_success_env_mean=mean_or_none([x['post_success'] for x in per_seed]),
            post_success_task_pooled=float(np.mean([int(p['success']) for p in all_elig_128])) if all_elig_128 else None,
            post_regret_env_mean=mean_or_none([x['post_regret'] for x in per_seed]),
            per_task_type_zs={t: dict(n=len(v), rate=float(np.mean(v)) if v else None) for t, v in by_type_112.items()},
            per_task_type_post={t: dict(n=len(v), rate=float(np.mean(v)) if v else None) for t, v in by_type_128.items()},
            unreachable_false_success=float(np.mean([int(p['success']) for p in all_unreach])) if all_unreach else None,
            mean_self_transition_rate=mean_or_none([x['excitation_audit'].get('self_transition_rate') for x in per_seed]),
            mean_directed_pair_transitions=mean_or_none([x['excitation_audit'].get('directed_pair_transitions') for x in per_seed]),
            mean_inter_span=mean_or_none([x['excitation_audit'].get('inter_mean_span') for x in per_seed]),
            mean_inter_both_tails_025=mean_or_none([x['excitation_audit'].get('inter_both_tails_025_rate') for x in per_seed]),
            mean_parameters=mean_or_none([x['budget']['parameters'] for x in per_seed]),
            mean_aux_parameters=mean_or_none([x['budget']['auxiliary_parameters'] for x in per_seed]),
            mean_node_lut_scalars=mean_or_none([x['budget']['node_lut_scalars'] for x in per_seed]),
            mean_node_bank_scalars=mean_or_none([x['budget']['node_bank_scalars'] for x in per_seed]),
            mean_train_rows=mean_or_none([x['budget']['train_rows'] for x in per_seed]),
            mean_node_fit_rows=mean_or_none([x['budget']['node_fit_rows'] for x in per_seed]),
            mean_relation_fit_rows=mean_or_none([x['budget']['relation_fit_rows'] for x in per_seed]),
            mean_gate_rows=mean_or_none([x['budget']['gate_rows'] for x in per_seed]),
            mean_explore_seconds=mean_or_none([x['budget']['explore_seconds'] for x in per_seed]),
            mean_explore_cpu_seconds=mean_or_none([x['budget'].get('explore_cpu_seconds') for x in per_seed]),
            mean_train_seconds=mean_or_none([x['budget']['train_seconds'] for x in per_seed]),
            mean_wall_seconds=mean_or_none([x['budget']['wall_seconds'] for x in per_seed]),
            mean_total_cpu_seconds=mean_or_none([x['budget'].get('total_cpu_seconds') for x in per_seed]),
            per_seed=per_seed,
        )

    # Causal negative controls for mscep_no_self_pump and mscep_full (at ep 112 and ep 128)
    neg_controls = {}
    for ctrl_cond in ('mscep_no_self_pump', 'mscep_full'):
        if ctrl_cond not in present_conds:
            continue
        mruns = [r for r in runs if r['lock']['condition'] == ctrl_cond]
        for ep_at, tag in ((ZERO_SHOT, 'ep112'), (POST, 'ep128')):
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
                neg_controls[f'{ctrl_cond}_{mode}_{tag}'] = dict(
                    env_mean=float(np.mean(env_succs)) if env_succs else None,
                    task_pooled=float(np.mean([int(p['success']) for p in pooled])) if pooled else None,
                    eligible_envs=len(env_succs),
                    eligible_tasks=len(pooled),
                )

    # Environment-level paired statistical tests for primary candidate mscep_no_self_pump
    paired = {}
    if 'mscep_no_self_pump' in summary:
        p_by_s = {x['seed']: x for x in summary['mscep_no_self_pump']['per_seed']}
        for base in present_conds:
            if base == 'mscep_no_self_pump':
                continue
            b_by_s = {x['seed']: x for x in summary[base]['per_seed']}
            paired[f'nsp_vs_{base}'] = dict(
                recall_112=_paired_env_stats([p_by_s[s]['recall_112'] - b_by_s[s]['recall_112'] for s in seeds], seed=101),
                recall_128=_paired_env_stats([p_by_s[s]['recall_128'] - b_by_s[s]['recall_128'] for s in seeds], seed=102),
                wall_seconds=_paired_env_stats([p_by_s[s]['budget']['wall_seconds'] - b_by_s[s]['budget']['wall_seconds'] for s in seeds], seed=103),
                total_cpu_seconds=_paired_env_stats([p_by_s[s]['budget'].get('total_cpu_seconds', p_by_s[s]['budget']['wall_seconds']) - b_by_s[s]['budget'].get('total_cpu_seconds', b_by_s[s]['budget']['wall_seconds']) for s in seeds], seed=105),
                explore_cpu_seconds=_paired_env_stats([p_by_s[s]['budget'].get('explore_cpu_seconds', p_by_s[s]['budget']['explore_seconds']) - b_by_s[s]['budget'].get('explore_cpu_seconds', b_by_s[s]['budget']['explore_seconds']) for s in seeds], seed=106),
                inter_span=_paired_env_stats([p_by_s[s]['excitation_audit']['inter_mean_span'] - b_by_s[s]['excitation_audit']['inter_mean_span'] for s in seeds], seed=104),
            )

    analysis = dict(
        version='v0.10.4-nsp',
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
    )
    write_json(directory / 'analysis.json', analysis)
    return analysis


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int)
    p.add_argument('--seed-file', type=Path)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--conditions', nargs='+', default=list(V104_CONDITIONS))
    args = p.parse_args()

    if args.seed_file is not None:
        seeds = json.loads(args.seed_file.read_text())['seeds']
    elif args.seeds:
        seeds = args.seeds
    else:
        raise ValueError('Provide --seeds or --seed-file')

    conds = [c for c in V104_CONDITIONS if c in args.conditions]
    # Interleave by seed so all conditions for each environment run under matched shared-host load
    jobs = [(c, s, i % 5, args.out) for i, s in enumerate(seeds) for c in conds]
    if jobs:
        with ProcessPoolExecutor(max_workers=min(args.workers, 2)) as ex:
            futs = {ex.submit(run_one, *j): j for j in jobs}
            for fut in as_completed(futs):
                res = fut.result()
                print(json.dumps(res), flush=True)

    analysis = analyze(args.out)
    el = analysis['eligibility']
    print("\n=== v0.10.4 Suite Analysis Summary ===")
    print(f"Envs: {el['total_envs']} | Eligible envs: {el['eligible_envs']}/{el['total_envs']} | Eligible tasks: {el['eligible_tasks']}/{el['total_tasks']} (per-env rate {el['per_env_mean_rate']:.4f}) | Inelig: {el['ineligibility_reasons']}")
    for cond, s in analysis['conditions'].items():
        zse = f"{s['zs_success_env_mean']:.3f}" if s['zs_success_env_mean'] is not None else 'N/A'
        zsp = f"{s['zs_success_task_pooled']:.3f}" if s['zs_success_task_pooled'] is not None else 'N/A'
        pse = f"{s['post_success_env_mean']:.3f}" if s['post_success_env_mean'] is not None else 'N/A'
        p112 = f"{s['precision_112']:.3f}" if s['precision_112'] is not None else 'N/A'
        w112 = f"{s['wrong_approval_112']:.3f}" if s['wrong_approval_112'] is not None else 'N/A'
        f112 = f"{s['false_slot_112']:.4f}" if s['false_slot_112'] is not None else 'N/A'
        ret = f"{s['retention']:.3f}" if s['retention'] is not None else 'N/A'
        print(
            f"  {cond:26s} | R@112={s['recall_112']:.3f} ({s['matched_112_total']:3d}/{s['total_relations']}) "
            f"R@128={s['recall_128']:.3f} ({s['matched_128_total']:3d}/{s['total_relations']}) | "
            f"Prec={p112} WApp={w112} FSlot={f112} | ZS={zse}({zsp}) Post={pse} | "
            f"Ret={ret} Span={s['mean_inter_span']:.2f} Self={s['mean_self_transition_rate']:.3f} | "
            f"exp={s['mean_explore_seconds']:.2f}s wall={s['mean_wall_seconds']:.2f}s"
        )
    if analysis['negative_controls']:
        print("Negative Controls:", json.dumps(analysis['negative_controls']))


if __name__ == '__main__':
    main()
