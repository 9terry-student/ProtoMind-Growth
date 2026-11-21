"""v0.10.3 Development Benchmark: Falsifiable comparison of MSCEP & ablations
vs passive_random and balanced_pair_explore on 8 fresh v0.10.3 development seeds
at exact matched experience (144 eps x 16 steps = 2,304 transitions) and frozen v0.10.2 learner.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from track_b_origin.representation import initial
from track_b_v05.environment import Episode
from track_b_v101.experiment import SCHEDULE, ZERO_SHOT, POST, make, suite, execute, discovery, prediction
from track_b_v101.explorer import CausalExcitationExplorer, POLICIES
from track_b_v101.worlds import BlindWorld, BlindWorldSpec

V103_DEV_SEEDS = [
    2026112103000107,
    2026112103000211,
    2026112103000313,
    2026112103000419,
    2026112103000523,
    2026112103000631,
    2026112103000733,
    2026112103000839,
]


def collect_with_explorer(kind, ep_seed, ep_idx, sp, learner, explorer, length=16):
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
    explore_sec = perf_counter() - t0
    return Episode(f'e/{ep_idx}', start, actions, outs), explore_sec


def run_one(policy, idx, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    flat = [kind for kind, n in SCHEDULE for _ in range(n)]
    learner = make('growth', idx % 5, seed + 7)
    explorer = CausalExcitationExplorer(policy=policy, seed=seed)

    explore_sec_total = 0.0
    t_all = perf_counter()
    evals = {}
    episodes = []

    for n, kind in enumerate(flat):
        ep, esec = collect_with_explorer(kind, seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
        explore_sec_total += esec
        episodes.append(ep)
        learner.observe(ep)
        if n + 1 in (16, 48, 80, ZERO_SHOT, POST, len(flat)):
            disc = discovery(learner, seed)
            pred = prediction(learner, seed)
            ev = dict(at=n + 1, discovery=disc, prediction=pred)
            if n + 1 in (ZERO_SHOT, POST):
                tasks = suite(seed)
                ev['plans'] = [execute(learner, seed, t) for t in tasks]
            evals[n + 1] = ev

    wall_sec = perf_counter() - t_all
    d112 = evals[ZERO_SHOT]['discovery']
    d128 = evals[POST]['discovery']
    d144 = evals[len(flat)]['discovery']
    matched_128 = set(d128['matched'])
    matched_144 = set(d144['matched'])
    retention = (len(matched_128 & matched_144) / len(matched_128)) if matched_128 else None

    old_mse_16 = next(p['mse'] for p in evals[16]['prediction'] if p['kind'] == 'old')
    old_mse_144 = next(p['mse'] for p in evals[len(flat)]['prediction'] if p['kind'] == 'old')

    elig_112 = [p for p in evals[ZERO_SHOT]['plans'] if p['eligible']]
    elig_128 = [p for p in evals[POST]['plans'] if p['eligible']]

    missed_112 = []
    for name, r in sp.relations.items():
        if r['slot'] not in d112['matched']:
            missed_112.append(dict(
                name=name, slot=r['slot'], phase=r['phase'],
                is_drv=(r['k'] == sp.axes[0]), th=round(r['th'], 3), c=round(r['c'], 3),
                found_slot=(r['slot'] in d112['discovered']),
            ))

    missed_128 = [name for name, r in sp.relations.items() if r['slot'] not in d128['matched']]

    return dict(
        policy=policy,
        seed=seed,
        eligible_tasks=len(elig_112),
        zs_success=float(np.mean([int(p['success']) for p in elig_112])) if elig_112 else None,
        zs_regret=float(np.mean([p['regret'] for p in elig_112])) if elig_112 else None,
        post_success=float(np.mean([int(p['success']) for p in elig_128])) if elig_128 else None,
        recall_112=d112['recall'],
        slot_recall_112=d112['slot_recall'],
        precision_112=d112['precision'],
        wrong_app_112=d112['wrong_approval_rate'],
        false_slot_112=d112['false_slot_approval_rate'],
        null_fpr_112=d112['null_candidate_false_positive_rate'],
        recall_128=d128['recall'],
        precision_128=d128['precision'],
        false_slot_128=d128['false_slot_approval_rate'],
        wrong_app_128=d128['wrong_approval_rate'],
        recall_144=d144['recall'],
        retention=retention,
        old_mse_16=old_mse_16,
        old_mse_144=old_mse_144,
        missed_112=missed_112,
        missed_128=missed_128,
        budget=learner.budget(),
        explore_seconds=round(explore_sec_total, 4),
        wall_seconds=round(wall_sec, 4),
    )


def summarize(policy, rows):
    def mean_valid(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    r112 = mean_valid('recall_112')
    r128 = mean_valid('recall_128')
    sr112 = mean_valid('slot_recall_112')
    p112 = mean_valid('precision_112')
    wa112 = mean_valid('wrong_app_112')
    fs112 = mean_valid('false_slot_112')
    nfpr = mean_valid('null_fpr_112')
    zss = mean_valid('zs_success')
    pss = mean_valid('post_success')
    ret = mean_valid('retention')
    exp_s = float(np.mean([r['explore_seconds'] for r in rows]))
    trn_s = float(np.mean([r['budget']['train_seconds'] for r in rows]))
    wall_s = float(np.mean([r['wall_seconds'] for r in rows]))
    params = float(np.mean([r['budget']['parameters'] for r in rows]))
    print(
        f"  {policy:22s} | R@112={r112:.3f} ({int(round(r112*56)):2d}/56) "
        f"SR@112={sr112:.3f} R@128={r128:.3f} ({int(round(r128*56)):2d}/56) | "
        f"Prec={p112:.3f} WApp={wa112:.3f} FSlot={fs112:.4f} NFPR={nfpr:.4f} | "
        f"ZS={zss:.3f} Post={pss:.3f} Ret={ret:.3f} | "
        f"exp={exp_s:.2f}s trn={trn_s:.2f}s wall={wall_s:.2f}s P={params:.0f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='results/v103_dev_bench_v3.json')
    parser.add_argument('--policies', nargs='+', default=list(POLICIES))
    args = parser.parse_args()
    pols = [p for p in args.policies if p in POLICIES]
    jobs = [(pol, idx, seed) for pol in pols for idx, seed in enumerate(V103_DEV_SEEDS)]
    results = {pol: [] for pol in pols}
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_one, pol, idx, seed): (pol, seed) for pol, idx, seed in jobs}
        for fut in as_completed(futs):
            row = fut.result()
            results[row['policy']].append(row)

    for pol in pols:
        results[pol].sort(key=lambda r: r['seed'])

    print("\n=== v0.10.3 Development Benchmark (8 fresh seeds, 56 relations, 2,304 transitions) ===")
    for pol in pols:
        summarize(pol, results[pol])

    if 'mscep_full' in results:
        print("\n--- Remaining Missed Relations at ep 112 for mscep_full ---")
        for r in results['mscep_full']:
            for m in r['missed_112']:
                print(f"  s={str(r['seed'])[-4:]} {m['name']:8s} (drv={str(m['is_drv']):5s}, th={m['th']:+.2f}, c={m['c']:+.2f}, found_slot={m['found_slot']})")
        print("\n--- Remaining Missed Relations at ep 128 for mscep_full ---")
        for r in results['mscep_full']:
            if r['missed_128']:
                print(f"  s={str(r['seed'])[-4:]} missed_128={r['missed_128']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f"\nSaved {out_path}")


if __name__ == '__main__':
    main()
