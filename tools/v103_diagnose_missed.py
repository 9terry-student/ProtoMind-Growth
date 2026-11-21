"""v0.10.3 Step 1 Diagnostic: Classify every remaining missed relation of frozen v0.10.2
on 8 fresh v0.10.3 development seeds (disjoint from all v0.10.1 and v0.10.2 dev/conf seeds)
under passive_random and balanced_pair_explore, and measure physical excitation headroom
for Multi-Step Causal Excitation Planning (MSCEP).
"""
import json
from pathlib import Path
import numpy as np
import torch

from track_b_origin.representation import initial
from track_b_v05.environment import Episode
from track_b_v101.experiment import SCHEDULE, ZERO_SHOT, POST, make, suite, execute, discovery, prediction
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind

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


def collect_balanced_pair(kind, ep_seed, ep_idx, sp, length=16):
    env = BlindWorld(kind, ep_seed, spec=sp)
    start = initial(env.reset())
    rng = np.random.default_rng(ep_seed + 97)
    euler = [0, 1, 2, 3, 4, 0, 2, 4, 1, 3, 0, 3, 1, 4, 2, 0, 4, 3, 2, 1]
    shift = (ep_idx * 7) % 20
    perm = rng.permutation(5) if (ep_idx % 8 >= 4) else np.arange(5)
    seq_idx = [(euler[(shift + t) % 20] + (ep_idx % 5)) % 5 for t in range(length)]
    actions = [int(perm[seq_idx[0]])]
    for t in range(1, length):
        cand = int(perm[seq_idx[t]])
        if cand == actions[-1]:
            cand = (cand + 1) % 5
        actions.append(cand)
    actions = np.asarray(actions, dtype=np.int64)
    out = [env.step(int(a)) for a in actions]
    return Episode(f'e/{ep_idx}', start, actions, np.stack(out))


def theoretical_3step_max_u(sp, kind, r, ep_seeds):
    """Compute physical max achievable s_dir * x_k at step t before executing slot=(src, tgt)
    across the given phase's episode initial resets via 3-step constructive node pumping or t=1 reset leverage.
    """
    src, tgt = divmod(r['slot'] - 5, 5)
    k = r['k']
    s_dir = r['s_dir']
    max_t1 = []
    max_3step = []
    for s_ep in ep_seeds:
        env = BlindWorld(kind, s_ep, spec=sp)
        x0 = env.reset()
        # Option 1: t=0 action=src -> state at t=1 entering slot=(src, tgt)
        x1 = env.transition(x0, np.asarray(src), np.asarray(-1))
        max_t1.append(float(s_dir * x1[k]))
        # Option 2: 3-step pumping (a0, a1, a2=src) -> state at t=3 entering slot=(src, tgt)
        best_val = float(s_dir * x1[k])
        # Evaluate all 25 (a0, a1) pairs followed by a2=src
        for a0 in range(5):
            xa = env.transition(x0, np.asarray(a0), np.asarray(-1))
            for a1 in range(5):
                xb = env.transition(xa, np.asarray(a1), np.asarray(a0))
                xc = env.transition(xb, np.asarray(src), np.asarray(a1))
                val = float(s_dir * xc[k])
                if val > best_val:
                    best_val = val
        max_3step.append(best_val)
    return dict(
        episodes_exceeding_th_t1=int(sum(v > r['th'] + 0.03 for v in max_t1)),
        episodes_exceeding_th_3step=int(sum(v > r['th'] + 0.03 for v in max_3step)),
        max_u_t1=round(float(max(max_t1)), 3),
        max_u_3step=round(float(max(max_3step)), 3),
    )


def analyze_policy(policy_name):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    phase_ranges = {'old': (0, 16), 'A': (16, 48), 'B': (48, 80), 'C': (80, 112)}
    missed_records = []
    seed_summaries = []

    for idx, seed in enumerate(V103_DEV_SEEDS):
        sp = BlindWorldSpec(seed)
        flat = [kind for kind, n in SCHEDULE for _ in range(n)]
        learner = make('growth', idx % 5, seed + 7)
        episodes = []
        for n in range(ZERO_SHOT):
            if policy_name == 'passive_random':
                ep = collect_blind(flat[n], seed + 1000 + n * 53, n, sp, length=16)
            else:
                ep = collect_balanced_pair(flat[n], seed + 1000 + n * 53, n, sp, length=16)
            episodes.append(ep)
            learner.observe(ep)

        disc = discovery(learner, seed)
        tasks = suite(seed)
        eligible = [t for t in tasks if t['eligible']]
        plans = [execute(learner, seed, t) for t in eligible]
        succ = float(np.mean([int(p['success']) for p in plans])) if eligible else None

        seed_summaries.append(dict(
            seed=seed,
            eligible=len(eligible),
            success=succ,
            recall=disc['recall'],
            slot_recall=disc['slot_recall'],
            precision=disc['precision'],
            false_slot=disc['false_slot_approval_rate'],
            wrong_approval=disc['wrong_approval_rate'],
        ))

        for name, r in sp.relations.items():
            s = r['slot']
            if s in disc['matched']:
                continue
            p_start, p_end = phase_ranges[r['phase']]
            fit_eps = [episodes[i] for i in range(p_start, p_end) if (i + 1) % 4 != 0]
            hold_eps = [episodes[i] for i in range(p_start, p_end) if (i + 1) % 4 == 0]
            fit_seeds = [seed + 1000 + i * 53 for i in range(p_start, p_end) if (i + 1) % 4 != 0]

            def slot_u_stats(ep_list):
                us = []
                active_eps = 0
                for ep in ep_list:
                    x = ep.histories()[:, :6]
                    a = ep.actions
                    prev = np.roll(a, 1)
                    prev[0] = -1
                    m = (prev >= 0) & ((5 + 5 * prev + a) == s)
                    if m.any():
                        u_e = r['s_dir'] * x[m, r['k']]
                        us.append(u_e)
                        if np.any(u_e > r['th'] + 0.02):
                            active_eps += 1
                u_all = np.concatenate(us) if us else np.zeros(0)
                na = int((u_all > r['th'] + 0.02).sum()) if len(u_all) else 0
                ni = int((u_all <= r['th'] + 0.005).sum()) if len(u_all) else 0
                max_u = float(np.max(u_all)) if len(u_all) else -9.0
                max_y = float(abs(r['c']) * max(max_u - r['th'], 0.0)) if len(u_all) else 0.0
                y_true = abs(r['c']) * np.maximum(u_all - r['th'], 0.0) if len(u_all) else np.zeros(0)
                before_true = float(np.mean(y_true ** 2)) if len(u_all) else 0.0
                sp_act = float(np.ptp(u_all[u_all > r['th'] + 0.02])) if na >= 2 else 0.0
                return dict(
                    rows=int(len(u_all)), na=na, ni=ni, active_eps=active_eps,
                    max_u=round(max_u, 3), max_y=round(max_y, 3),
                    before_true=round(before_true, 5), spread=round(sp_act, 3),
                )

            f_st = slot_u_stats(fit_eps)
            h_st = slot_u_stats(hold_eps)
            phys = theoretical_3step_max_u(sp, r['phase'], r, fit_seeds)
            is_drv = (r['k'] == sp.axes[0])
            if f_st['na'] < 2 or f_st['active_eps'] < 2:
                cat = 'M1_driver_tail_starvation' if is_drv else 'M2_intermediate_unexcited'
            else:
                cat = 'M3_fit_or_gate_reject'
            missed_records.append(dict(
                seed=seed, name=name, slot=s, phase=r['phase'], is_drv=is_drv,
                th=round(r['th'], 3), c=round(r['c'], 3),
                gamma_k=round(float(sp.gamma[r['k']]), 3),
                found_slot=bool(s in disc['discovered']),
                category=cat, fit=f_st, hold=h_st, physical_ceiling=phys,
            ))

    return seed_summaries, missed_records


def main():
    out = {}
    for policy in ('passive_random', 'balanced_pair_explore'):
        sums, missed = analyze_policy(policy)
        out[policy] = dict(summaries=sums, missed=missed)
        succs = [x['success'] for x in sums if x['success'] is not None]
        recs = [x['recall'] for x in sums]
        precs = [x['precision'] for x in sums if x['precision'] is not None]
        fslots = [x['false_slot'] for x in sums if x['false_slot'] is not None]
        print(f"\n=== {policy} (8 fresh v103 dev seeds, 56 relations) ===")
        print(
            f"  Eligible envs: {len(succs)}/8 ({sum(x['eligible'] for x in sums)}/64 tasks) | "
            f"Zero-Shot Success: {np.mean(succs):.3f} | Recall: {np.mean(recs):.3f} ({int(round(np.mean(recs)*56))}/56) | "
            f"Precision: {np.mean(precs):.3f} | FalseSlot: {np.mean(fslots):.4f}"
        )
        cats = {}
        for m in missed:
            cats[m['category']] = cats.get(m['category'], 0) + 1
        print(f"  Missed total: {len(missed)}/56 | Breakdown: {cats}")
        for m in missed:
            p = m['physical_ceiling']
            f = m['fit']
            print(
                f"    [{m['category']:26s}] s={str(m['seed'])[-4:]} {m['name']:8s} (drv={str(m['is_drv']):5s}, th={m['th']:+.2f}, c={m['c']:+.2f}, gk={m['gamma_k']:.2f}): "
                f"FIT(rows={f['rows']:2d}, na={f['na']:2d}, epA={f['active_eps']:2d}, max_u={f['max_u']:+.2f}, max_y={f['max_y']:.2f}, bef={f['before_true']:.4f}, sp={f['spread']:.2f}) | "
                f"3STEP_CEIL(ep>th={p['episodes_exceeding_th_3step']:2d}/24, max_u={p['max_u_3step']:+.2f}, t1_ep={p['episodes_exceeding_th_t1']:2d})"
            )

    Path('results/v103_dev_missed_diagnosis.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print("\nSaved results/v103_dev_missed_diagnosis.json")


if __name__ == '__main__':
    main()
