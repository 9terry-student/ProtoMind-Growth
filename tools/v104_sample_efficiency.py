"""v0.10.4 Automatic Follow-Up (Section 9): Reduced-Experience Sample-Efficiency Study.

Tests whether self-pump-free multi-step causal excitation (mscep_no_self_pump,
mscep_nsp_no_chain) discovers relations with 50% (1,152 transitions) and 75% (1,728 transitions)
experience budgets compared to passive_random, balanced_pair_explore, and mscep_full,
on 12 fresh unexposed 63-bit seeds disjoint from all 73 prior seeds.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import secrets
from time import perf_counter, process_time
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_origin.representation import initial
from track_b_v05.environment import Episode
from track_b_v101.experiment import ROOT, code_digest, make, suite, execute, discovery, prediction
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.worlds import BlindWorld, BlindWorldSpec
from tools.v104_experiment import _collect_step_by_step, _paired_env_stats, _trajectory_excitation_stats
from tools.v104_freeze import EXPOSED_AND_PRIOR_SEEDS


FOLLOWUP_POLICIES = (
    'passive_random',
    'balanced_pair_explore',
    'mscep_full',
    'mscep_no_self_pump',
    'mscep_nsp_no_chain',
)

BUDGETS = {
    '50pct_1152': dict(
        schedule=(('old', 8), ('A', 16), ('B', 16), ('C', 16), ('ABC', 8), ('old', 8)),
        zero_shot=56,
        post=64,
        total=72,
    ),
    '75pct_1728': dict(
        schedule=(('old', 12), ('A', 24), ('B', 24), ('C', 24), ('ABC', 12), ('old', 12)),
        zero_shot=84,
        post=96,
        total=108,
    ),
}


def run_one_budget(budget_name, policy, seed, index):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = BUDGETS[budget_name]
    sp = BlindWorldSpec(seed)
    flat = [kind for kind, n in cfg['schedule'] for _ in range(n)]
    learner = make('growth', index, seed + 7)
    explorer = CausalExcitationExplorer(policy=policy, seed=seed)

    t0, c0 = perf_counter(), process_time()
    exp_cpu = 0.0
    raw = []
    ev_zs = ev_post = ev_end = None

    for n, kind in enumerate(flat):
        ep, _, ec = _collect_step_by_step(kind, seed + 1000 + n * 53, n, sp, learner, explorer, length=16)
        exp_cpu += ec
        raw.append(ep)
        learner.observe(ep)
        if n + 1 == cfg['zero_shot']:
            disc = discovery(learner, seed)
            plans = [execute(learner, seed, t) for t in suite(seed)]
            ev_zs = dict(disc=disc, plans=plans)
        elif n + 1 == cfg['post']:
            disc = discovery(learner, seed)
            plans = [execute(learner, seed, t) for t in suite(seed)]
            ev_post = dict(disc=disc, plans=plans)
        elif n + 1 == cfg['total']:
            ev_end = dict(disc=discovery(learner, seed))

    wall_s = perf_counter() - t0
    tot_cpu = process_time() - c0
    elig_zs = [p for p in ev_zs['plans'] if p['eligible']]
    elig_post = [p for p in ev_post['plans'] if p['eligible']]
    m_post = set(ev_post['disc']['matched'])
    m_end = set(ev_end['disc']['matched'])
    ret = (len(m_post & m_end) / len(m_post)) if m_post else None

    return dict(
        budget=budget_name,
        transitions=cfg['total'] * 16,
        policy=policy,
        seed=int(seed),
        eligible_tasks=len(elig_zs),
        recall_zs=ev_zs['disc']['recall'],
        matched_zs=len(ev_zs['disc']['matched']),
        precision_zs=ev_zs['disc']['precision'],
        false_slot_zs=ev_zs['disc']['false_slot_approval_rate'],
        wrong_app_zs=ev_zs['disc']['wrong_approval_rate'],
        recall_post=ev_post['disc']['recall'],
        matched_post=len(ev_post['disc']['matched']),
        zs_success=float(np.mean([int(p['success']) for p in elig_zs])) if elig_zs else None,
        post_success=float(np.mean([int(p['success']) for p in elig_post])) if elig_post else None,
        retention=ret,
        explore_cpu_seconds=round(exp_cpu, 4),
        total_cpu_seconds=round(tot_cpu, 4),
        wall_seconds=round(wall_s, 4),
    )


def main():
    out_dir = ROOT / 'results/v104_sample_efficiency'
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_file = out_dir / 'seeds.json'

    conf_seeds = json.loads((ROOT / 'docs/v104_confirmation_seeds.json').read_text())['seeds']
    excluded = set(EXPOSED_AND_PRIOR_SEEDS) | set(conf_seeds)
    if seed_file.exists():
        seeds = json.loads(seed_file.read_text())['seeds']
    else:
        seeds = []
        while len(seeds) < 12:
            s = secrets.randbits(63)
            if 10 ** 12 <= s < 2 ** 63 - 2000000 and s not in excluded and s not in seeds:
                seeds.append(s)
        write_json(seed_file, dict(
            note='12 fresh 63-bit seeds disjoint from all 73 prior seeds (v0.10.1..v0.10.4 confirmation)',
            code_sha256=code_digest(),
            seeds=seeds,
        ))

    jobs = [
        (b, p, s, i % 5)
        for b in ('50pct_1152', '75pct_1728')
        for i, s in enumerate(seeds)
        for p in FOLLOWUP_POLICIES
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(run_one_budget, *j): j for j in jobs}
        for fut in as_completed(futs):
            rows.append(fut.result())

    def mean_valid(xs):
        v = [x for x in xs if x is not None]
        return float(np.mean(v)) if v else None

    summary = {}
    for b in ('50pct_1152', '75pct_1728'):
        summary[b] = dict(conditions={}, paired={})
        for p in FOLLOWUP_POLICIES:
            sub = sorted([r for r in rows if r['budget'] == b and r['policy'] == p], key=lambda x: x['seed'])
            summary[b]['conditions'][p] = dict(
                runs=len(sub),
                matched_zs_total=int(sum(x['matched_zs'] for x in sub)),
                matched_post_total=int(sum(x['matched_post'] for x in sub)),
                total_relations=7 * len(sub),
                recall_zs=mean_valid([x['recall_zs'] for x in sub]),
                recall_post=mean_valid([x['recall_post'] for x in sub]),
                precision_zs=mean_valid([x['precision_zs'] for x in sub]),
                false_slot_zs=mean_valid([x['false_slot_zs'] for x in sub]),
                wrong_app_zs=mean_valid([x['wrong_app_zs'] for x in sub]),
                zs_success_env=mean_valid([x['zs_success'] for x in sub]),
                post_success_env=mean_valid([x['post_success'] for x in sub]),
                retention=mean_valid([x['retention'] for x in sub]),
                explore_cpu_seconds=mean_valid([x['explore_cpu_seconds'] for x in sub]),
                total_cpu_seconds=mean_valid([x['total_cpu_seconds'] for x in sub]),
                per_seed=sub,
            )
        nsp_by_s = {x['seed']: x for x in summary[b]['conditions']['mscep_no_self_pump']['per_seed']}
        nc_by_s = {x['seed']: x for x in summary[b]['conditions']['mscep_nsp_no_chain']['per_seed']}
        for base in ('passive_random', 'balanced_pair_explore', 'mscep_full'):
            b_by_s = {x['seed']: x for x in summary[b]['conditions'][base]['per_seed']}
            summary[b]['paired'][f'nsp_vs_{base}'] = dict(
                recall_zs=_paired_env_stats([nsp_by_s[s]['recall_zs'] - b_by_s[s]['recall_zs'] for s in seeds], seed=201),
                recall_post=_paired_env_stats([nsp_by_s[s]['recall_post'] - b_by_s[s]['recall_post'] for s in seeds], seed=202),
            )
            summary[b]['paired'][f'nsp_no_chain_vs_{base}'] = dict(
                recall_zs=_paired_env_stats([nc_by_s[s]['recall_zs'] - b_by_s[s]['recall_zs'] for s in seeds], seed=203),
                recall_post=_paired_env_stats([nc_by_s[s]['recall_post'] - b_by_s[s]['recall_post'] for s in seeds], seed=204),
            )

    out_json = out_dir / 'analysis.json'
    write_json(out_json, dict(code_sha256=code_digest(), seeds=seeds, summary=summary))

    print("\n=== v0.10.4 Follow-Up: Reduced-Experience Sample-Efficiency (12 fresh seeds, 84 relations) ===")
    for b in ('50pct_1152', '75pct_1728'):
        print(f"\n--- Budget: {b} ---")
        for p in FOLLOWUP_POLICIES:
            s = summary[b]['conditions'][p]
            zse = f"{s['zs_success_env']:.3f}" if s['zs_success_env'] is not None else 'N/A'
            pse = f"{s['post_success_env']:.3f}" if s['post_success_env'] is not None else 'N/A'
            print(
                f"  {p:24s} | R_zs={s['recall_zs']:.3f} ({s['matched_zs_total']:2d}/84) "
                f"R_post={s['recall_post']:.3f} ({s['matched_post_total']:2d}/84) | "
                f"Prec={s['precision_zs']:.3f} FSlot={s['false_slot_zs']:.4f} | "
                f"ZS={zse} Post={pse} Ret={s['retention']:.3f} | cpu={s['total_cpu_seconds']:.2f}s"
            )
        for k, v in summary[b]['paired'].items():
            rz = v['recall_zs']
            print(f"    {k:34s}: dR_zs={rz['mean_diff']:+.4f} (W/T/L={rz['wins']}/{rz['ties']}/{rz['losses']}, p={rz['perm_p_two_sided']:.4f})")


if __name__ == '__main__':
    main()
