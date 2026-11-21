"""Resumable CPU runner and analyzer for ProtoMind v0.10.3 MSCEP experiments.

All conditions run at exact matched experience (144 episodes x 16 steps = 2,304 transitions),
deterministic single-threaded CPU execution, and SHA-256 verified checkpoints.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_origin.representation import initial
from track_b_v05.environment import Episode
from track_b_v10.experiment import body_hash
from track_b_v101.experiment import (
    ROOT, SCHEDULE, ZERO_SHOT, POST,
    code_digest, file_hash, make, suite, execute, prediction, discovery, save, restore,
)
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.worlds import BlindWorld, BlindWorldSpec


V103_PRIMARY_CONDITIONS = (
    'passive_random',
    'balanced_pair_explore',
    'balanced_pair_2x_grow_cpu',
    'mscep_t1_only',
    'mscep_no_surprise',
    'mscep_no_self_pump',
    'mscep_no_chain',
    'mscep_full',
)
V103_REPLAY_CONDITIONS = (
    'mscep_full_v101_growth',
    'mscep_full_neural',
)
V103_CONDITIONS = V103_PRIMARY_CONDITIONS + V103_REPLAY_CONDITIONS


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
    return Episode(f'e/{ep_idx}', start, actions, outs), perf_counter() - t0


def run_one(condition, seed, index, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out)
    label = f's{seed}_{condition}'
    ckpt = out / 'checkpoints' / f'{label}.pt'
    result_path = out / 'runs' / f'{label}.json'
    lock = dict(
        version='v0.10.3-mscep',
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

    is_replay = condition in V103_REPLAY_CONDITIONS
    replay_raw = None
    if is_replay:
        src_ckpt = out / 'checkpoints' / f's{seed}_mscep_full.pt'
        src_state = restore(src_ckpt)
        replay_raw = src_state['raw']
        assert len(replay_raw) == total_eps, f'mscep_full checkpoint incomplete for seed {seed}'
        learner_cond = 'v101_growth' if condition == 'mscep_full_v101_growth' else 'neural'
        policy_name = 'mscep_full'
    else:
        learner_cond = 'growth'
        policy_name = 'balanced_pair_explore' if condition == 'balanced_pair_2x_grow_cpu' else condition

    if ckpt.exists():
        state = restore(ckpt)
        if state['lock'] != lock:
            raise ValueError(f'resume lock mismatch for {label}')
    else:
        learner = make(learner_cond, index, seed + 7)
        explorer = None if is_replay else CausalExcitationExplorer(policy=policy_name, seed=seed)
        state = dict(
            lock=lock,
            learner=learner,
            explorer=explorer,
            done=0,
            evaluations=[],
            raw=[],
            body_sha256=body_hash(learner.base.model),
            explore_seconds=0.0,
            extra_grow_seconds=0.0,
            wall_seconds=0.0,
        )
        state['evaluations'].append(dict(at=0, prediction=prediction(learner, seed), discovery=discovery(learner, seed)))

    learner = state['learner']
    explorer = state['explorer']
    sp = BlindWorldSpec(seed)
    flat = [kind for kind, n in SCHEDULE for _ in range(n)]
    began = perf_counter()

    for n in range(state['done'], len(flat)):
        if is_replay:
            ep = replay_raw[n]
            esec = 0.0
        else:
            ep, esec = _collect_step_by_step(flat[n], seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
        state['explore_seconds'] += esec
        learner.observe(ep)
        # Explicit 2x-grow extra-CPU control for balanced_pair_explore
        if condition == 'balanced_pair_2x_grow_cpu' and len(learner.curves) % 2 == 0 and len(learner.curves) % 4 != 0:
            t_eg = perf_counter()
            learner.grow()
            eg_sec = perf_counter() - t_eg
            learner.train_seconds += eg_sec
            state['extra_grow_seconds'] += eg_sec
        state['raw'].append(ep)
        state['done'] = n + 1

        if n + 1 in (16, 48, 80, ZERO_SHOT, POST, len(flat)):
            ev = dict(at=n + 1, prediction=prediction(learner, seed), discovery=discovery(learner, seed))
            if n + 1 in (ZERO_SHOT, POST):
                ev['plans'] = [execute(learner, seed, t) for t in suite(seed)]
                if condition == 'mscep_full' and n + 1 == ZERO_SHOT:
                    ev['negative_controls'] = {}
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
                        ev['negative_controls'][mode] = [execute(control, seed, t) for t in suite(seed)]
            state['evaluations'].append(ev)
            if n + 1 in (ZERO_SHOT, POST):
                save(out / 'checkpoints' / f'{label}_ep{n + 1}.pt', state)
        assert body_hash(learner.base.model) == state['body_sha256'], 'inherited backbone changed'
        if state['done'] % 16 == 0:
            save(ckpt, state)

    state['wall_seconds'] += perf_counter() - began
    save(ckpt, state)
    budget = learner.budget()
    budget['explore_seconds'] = round(float(state['explore_seconds']), 4)
    budget['extra_grow_seconds'] = round(float(state['extra_grow_seconds']), 4)
    budget['wall_seconds'] = round(float(state['wall_seconds']), 4)

    record = dict(
        lock=lock,
        done=state['done'],
        body_sha256=state['body_sha256'],
        experience_sha256=_experience_hash(state['raw']),
        host=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__),
        budget=budget,
        events=learner.events,
        evaluations=state['evaluations'],
        metadata=sp.metadata(),
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(result_path, record)
    return dict(label=label, cached=False, wall_seconds=budget['wall_seconds'])


def analyze(directory):
    directory = Path(directory)
    runs = [json.loads(p.read_text()) for p in sorted((directory / 'runs').glob('*.json'))]
    seeds = sorted({r['lock']['seed'] for r in runs})
    present_conds = [c for c in V103_CONDITIONS if any(r['lock']['condition'] == c for r in runs)]

    def mean_or_none(vals):
        v = [x for x in vals if x is not None]
        return float(np.mean(v)) if v else None

    # Per-environment eligibility summary
    ref_cond = 'mscep_full' if 'mscep_full' in present_conds else present_conds[0]
    env_elig = []
    for seed in seeds:
        r = next(x for x in runs if x['lock']['seed'] == seed and x['lock']['condition'] == ref_cond)
        ev112 = next(e for e in r['evaluations'] if e['at'] == ZERO_SHOT)
        real_tasks = [p for p in ev112['plans'] if p['tag'] != 'unreachable']
        elig = [p for p in real_tasks if p['eligible']]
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
        for r in cruns:
            ev16 = next(e for e in r['evaluations'] if e['at'] == 16)
            ev112 = next(e for e in r['evaluations'] if e['at'] == ZERO_SHOT)
            ev128 = next(e for e in r['evaluations'] if e['at'] == POST)
            ev144 = next(e for e in r['evaluations'] if e['at'] == 144)
            d112, d128, d144 = ev112['discovery'], ev128['discovery'], ev144['discovery']
            m128, m144 = set(d128['matched']), set(d144['matched'])
            ret = (len(m128 & m144) / len(m128)) if m128 else None
            old16 = next(p['mse'] for p in ev16['prediction'] if p['kind'] == 'old')
            old144 = next(p['mse'] for p in ev144['prediction'] if p['kind'] == 'old')
            e112 = [p for p in ev112['plans'] if p['eligible']]
            e128 = [p for p in ev128['plans'] if p['eligible']]
            unr = [p for p in ev112['plans'] if p['tag'] == 'unreachable']
            all_elig_112.extend(e112)
            all_elig_128.extend(e128)
            all_unreach.extend(unr)
            per_seed.append(dict(
                seed=r['lock']['seed'],
                eligible_tasks=len(e112),
                zs_success=float(np.mean([int(p['success']) for p in e112])) if e112 else None,
                zs_regret=float(np.mean([p['regret'] for p in e112])) if e112 else None,
                post_success=float(np.mean([int(p['success']) for p in e128])) if e128 else None,
                recall_112=d112['recall'],
                slot_recall_112=d112['slot_recall'],
                precision_112=d112['precision'],
                wrong_approval_112=d112['wrong_approval_rate'],
                false_slot_112=d112['false_slot_approval_rate'],
                null_fpr_112=d112['null_candidate_false_positive_rate'],
                matched_112=len(d112['matched']),
                recall_128=d128['recall'],
                precision_128=d128['precision'],
                wrong_approval_128=d128['wrong_approval_rate'],
                false_slot_128=d128['false_slot_approval_rate'],
                matched_128=len(d128['matched']),
                recall_144=d144['recall'],
                retention=ret,
                old_mse_16=old16,
                old_mse_144=old144,
                old_mse_delta=old144 - old16,
                budget=r['budget'],
            ))

        summary[cond] = dict(
            runs=len(cruns),
            matched_112_total=int(sum(x['matched_112'] for x in per_seed)),
            matched_128_total=int(sum(x['matched_128'] for x in per_seed)),
            total_relations=7 * len(cruns),
            recall_112=mean_or_none([x['recall_112'] for x in per_seed]),
            slot_recall_112=mean_or_none([x['slot_recall_112'] for x in per_seed]),
            precision_112=mean_or_none([x['precision_112'] for x in per_seed]),
            wrong_approval_112=mean_or_none([x['wrong_approval_112'] for x in per_seed]),
            false_slot_112=mean_or_none([x['false_slot_112'] for x in per_seed]),
            null_fpr_112=mean_or_none([x['null_fpr_112'] for x in per_seed]),
            recall_128=mean_or_none([x['recall_128'] for x in per_seed]),
            precision_128=mean_or_none([x['precision_128'] for x in per_seed]),
            wrong_approval_128=mean_or_none([x['wrong_approval_128'] for x in per_seed]),
            false_slot_128=mean_or_none([x['false_slot_128'] for x in per_seed]),
            recall_144=mean_or_none([x['recall_144'] for x in per_seed]),
            retention=mean_or_none([x['retention'] for x in per_seed]),
            old_mse_16=mean_or_none([x['old_mse_16'] for x in per_seed]),
            old_mse_144=mean_or_none([x['old_mse_144'] for x in per_seed]),
            old_mse_delta=mean_or_none([x['old_mse_delta'] for x in per_seed]),
            zs_success_env_mean=mean_or_none([x['zs_success'] for x in per_seed]),
            zs_success_task_pooled=float(np.mean([int(p['success']) for p in all_elig_112])) if all_elig_112 else None,
            zs_regret_env_mean=mean_or_none([x['zs_regret'] for x in per_seed]),
            post_success_env_mean=mean_or_none([x['post_success'] for x in per_seed]),
            post_success_task_pooled=float(np.mean([int(p['success']) for p in all_elig_128])) if all_elig_128 else None,
            unreachable_false_success=float(np.mean([int(p['success']) for p in all_unreach])) if all_unreach else None,
            mean_parameters=mean_or_none([x['budget']['parameters'] for x in per_seed]),
            mean_aux_parameters=mean_or_none([x['budget']['auxiliary_parameters'] for x in per_seed]),
            mean_train_rows=mean_or_none([x['budget']['train_rows'] for x in per_seed]),
            mean_node_fit_rows=mean_or_none([x['budget']['node_fit_rows'] for x in per_seed]),
            mean_relation_fit_rows=mean_or_none([x['budget']['relation_fit_rows'] for x in per_seed]),
            mean_gate_rows=mean_or_none([x['budget']['gate_rows'] for x in per_seed]),
            mean_explore_seconds=mean_or_none([x['budget']['explore_seconds'] for x in per_seed]),
            mean_train_seconds=mean_or_none([x['budget']['train_seconds'] for x in per_seed]),
            mean_wall_seconds=mean_or_none([x['budget']['wall_seconds'] for x in per_seed]),
            per_seed=per_seed,
        )

    # Causal negative controls on mscep_full
    neg_controls = {}
    if 'mscep_full' in present_conds:
        mruns = [r for r in runs if r['lock']['condition'] == 'mscep_full']
        for mode in ('remove', 'shuffle'):
            env_succs, pooled = [], []
            for r in mruns:
                ev112 = next(e for e in r['evaluations'] if e['at'] == ZERO_SHOT)
                elig = [p for p in ev112['negative_controls'][mode] if p['eligible']]
                if elig:
                    env_succs.append(float(np.mean([int(p['success']) for p in elig])))
                    pooled.extend(elig)
            neg_controls[f'mscep_full_{mode}'] = dict(
                zs_success_env_mean=float(np.mean(env_succs)) if env_succs else None,
                zs_success_task_pooled=float(np.mean([int(p['success']) for p in pooled])) if pooled else None,
                eligible_tasks=len(pooled),
            )

    # Paired seed-by-seed recall comparison for mscep_full vs baselines
    paired = {}
    if 'mscep_full' in summary:
        m_by_s = {x['seed']: x for x in summary['mscep_full']['per_seed']}
        for base in ('passive_random', 'balanced_pair_explore', 'balanced_pair_2x_grow_cpu', 'mscep_t1_only', 'mscep_no_surprise', 'mscep_no_self_pump', 'mscep_no_chain'):
            if base not in summary:
                continue
            b_by_s = {x['seed']: x for x in summary[base]['per_seed']}
            d112 = [m_by_s[s]['recall_112'] - b_by_s[s]['recall_112'] for s in seeds]
            d128 = [m_by_s[s]['recall_128'] - b_by_s[s]['recall_128'] for s in seeds]
            paired[f'mscep_full_vs_{base}'] = dict(
                delta_recall_112_mean=float(np.mean(d112)),
                delta_recall_112_min=float(np.min(d112)),
                delta_recall_112_max=float(np.max(d112)),
                wins_112=int(sum(d > 1e-9 for d in d112)),
                ties_112=int(sum(abs(d) <= 1e-9 for d in d112)),
                losses_112=int(sum(d < -1e-9 for d in d112)),
                delta_recall_128_mean=float(np.mean(d128)),
                wins_128=int(sum(d > 1e-9 for d in d128)),
                ties_128=int(sum(abs(d) <= 1e-9 for d in d128)),
                losses_128=int(sum(d < -1e-9 for d in d128)),
            )

    analysis = dict(
        version='v0.10.3-mscep',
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
    p.add_argument('--conditions', nargs='+', default=list(V103_CONDITIONS))
    args = p.parse_args()

    if args.seed_file is not None:
        seeds = json.loads(args.seed_file.read_text())['seeds']
    elif args.seeds:
        seeds = args.seeds
    else:
        raise ValueError('Provide --seeds or --seed-file')

    primary = [c for c in V103_PRIMARY_CONDITIONS if c in args.conditions]
    replay = [c for c in V103_REPLAY_CONDITIONS if c in args.conditions]

    # Stage 1: primary exploration conditions
    jobs1 = [(c, s, i % 5, args.out) for c in primary for i, s in enumerate(seeds)]
    if jobs1:
        with ProcessPoolExecutor(max_workers=min(args.workers, 2)) as ex:
            futs = {ex.submit(run_one, *j): j for j in jobs1}
            for fut in as_completed(futs):
                res = fut.result()
                print(json.dumps(res), flush=True)

    # Stage 2: replay conditions sharing exact mscep_full episode stream
    jobs2 = [(c, s, i % 5, args.out) for c in replay for i, s in enumerate(seeds)]
    if jobs2:
        with ProcessPoolExecutor(max_workers=min(args.workers, 2)) as ex:
            futs = {ex.submit(run_one, *j): j for j in jobs2}
            for fut in as_completed(futs):
                res = fut.result()
                print(json.dumps(res), flush=True)

    analysis = analyze(args.out)
    print("\n=== v0.10.3 Suite Analysis Summary ===")
    el = analysis['eligibility']
    print(f"Envs: {el['total_envs']} | Eligible envs: {el['eligible_envs']}/{el['total_envs']} | Eligible tasks: {el['eligible_tasks']}/{el['total_tasks']} (per-env rate {el['per_env_mean_rate']:.3f})")
    for cond, s in analysis['conditions'].items():
        zse = f"{s['zs_success_env_mean']:.3f}" if s['zs_success_env_mean'] is not None else 'N/A'
        zsp = f"{s['zs_success_task_pooled']:.3f}" if s['zs_success_task_pooled'] is not None else 'N/A'
        pse = f"{s['post_success_env_mean']:.3f}" if s['post_success_env_mean'] is not None else 'N/A'
        p112 = f"{s['precision_112']:.3f}" if s['precision_112'] is not None else 'N/A'
        w112 = f"{s['wrong_approval_112']:.3f}" if s['wrong_approval_112'] is not None else 'N/A'
        f112 = f"{s['false_slot_112']:.4f}" if s['false_slot_112'] is not None else 'N/A'
        ret = f"{s['retention']:.3f}" if s['retention'] is not None else 'N/A'
        print(
            f"  {cond:26s} | R@112={s['recall_112']:.3f} ({s['matched_112_total']:2d}/{s['total_relations']}) "
            f"R@128={s['recall_128']:.3f} ({s['matched_128_total']:2d}/{s['total_relations']}) | "
            f"Prec={p112} WApp={w112} FSlot={f112} | ZS_env={zse} ZS_pool={zsp} Post={pse} | "
            f"Ret={ret} | exp={s['mean_explore_seconds']:.2f}s trn={s['mean_train_seconds']:.2f}s wall={s['mean_wall_seconds']:.2f}s P={s['mean_parameters']:.0f}"
        )
    if analysis['negative_controls']:
        print("Negative Controls:", json.dumps(analysis['negative_controls']))


if __name__ == '__main__':
    main()
