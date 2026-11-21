"""Print detailed confirmation tables from results/v103_confirmation/analysis.json for reporting."""
import json
from pathlib import Path
import numpy as np

a = json.loads(Path('results/v103_confirmation/analysis.json').read_text())
print("=== 1. Per-Environment Eligibility (10 fresh confirmation seeds) ===")
el = a['eligibility']
print(f"Total envs: {el['total_envs']} | Eligible envs: {el['eligible_envs']}/{el['total_envs']} | Eligible tasks: {el['eligible_tasks']}/{el['total_tasks']} | Mean per-env rate: {el['per_env_mean_rate']:.4f}")
for row in el['per_env']:
    print(f"  seed={row['seed']} | eligible={row['eligible_tasks']}/{row['total_tasks']} ({row['eligibility_rate']:.3f}) | tags={row['tags']}")

print("\n=== 2. Full Condition Metrics ===")
for c, s in a['conditions'].items():
    print(json.dumps({
        'cond': c,
        'R112': round(s['recall_112'], 4),
        'M112': f"{s['matched_112_total']}/{s['total_relations']}",
        'SR112': round(s['slot_recall_112'], 4),
        'P112': None if s['precision_112'] is None else round(s['precision_112'], 4),
        'WA112': None if s['wrong_approval_112'] is None else round(s['wrong_approval_112'], 4),
        'FS112': None if s['false_slot_112'] is None else round(s['false_slot_112'], 4),
        'NFPR112': None if s['null_fpr_112'] is None else round(s['null_fpr_112'], 4),
        'R128': round(s['recall_128'], 4),
        'M128': f"{s['matched_128_total']}/{s['total_relations']}",
        'P128': None if s['precision_128'] is None else round(s['precision_128'], 4),
        'WA128': None if s['wrong_approval_128'] is None else round(s['wrong_approval_128'], 4),
        'FS128': None if s['false_slot_128'] is None else round(s['false_slot_128'], 4),
        'R144': round(s['recall_144'], 4),
        'Ret': None if s['retention'] is None else round(s['retention'], 4),
        'old16': round(s['old_mse_16'], 5),
        'old144': round(s['old_mse_144'], 5),
        'old_d': round(s['old_mse_delta'], 5),
        'ZS_env': None if s['zs_success_env_mean'] is None else round(s['zs_success_env_mean'], 4),
        'ZS_pool': None if s['zs_success_task_pooled'] is None else round(s['zs_success_task_pooled'], 4),
        'ZS_reg': None if s['zs_regret_env_mean'] is None else round(s['zs_regret_env_mean'], 4),
        'Post_env': None if s['post_success_env_mean'] is None else round(s['post_success_env_mean'], 4),
        'Post_pool': None if s['post_success_task_pooled'] is None else round(s['post_success_task_pooled'], 4),
        'unr_fs': round(s['unreachable_false_success'], 4),
        'params': round(s['mean_parameters'], 1),
        'aux_p': round(s['mean_aux_parameters'], 1),
        'nfit_r': round(s['mean_node_fit_rows'], 0),
        'rfit_r': round(s['mean_relation_fit_rows'], 0),
        'gate_r': round(s['mean_gate_rows'], 0),
        'exp_s': round(s['mean_explore_seconds'], 2),
        'trn_s': round(s['mean_train_seconds'], 2),
        'wall_s': round(s['mean_wall_seconds'], 2),
    }))

print("\n=== 3. Paired Seed Comparisons (mscep_full vs baselines) ===")
for k, v in a['paired_comparisons'].items():
    print(f"  {k}: {json.dumps(v)}")

print("\n=== 4. Paired Seed Comparisons (mscep_no_self_pump vs baselines, exploratory post-hoc) ===")
nsp = {x['seed']: x for x in a['conditions']['mscep_no_self_pump']['per_seed']}
for base in ('passive_random', 'balanced_pair_explore', 'balanced_pair_2x_grow_cpu', 'mscep_full', 'mscep_t1_only'):
    b = {x['seed']: x for x in a['conditions'][base]['per_seed']}
    d112 = [nsp[s]['recall_112'] - b[s]['recall_112'] for s in a['seeds']]
    d128 = [nsp[s]['recall_128'] - b[s]['recall_128'] for s in a['seeds']]
    print(f"  mscep_no_self_pump vs {base:26s}: dR112={np.mean(d112):+.4f} (W/T/L={sum(x>1e-9 for x in d112)}/{sum(abs(x)<=1e-9 for x in d112)}/{sum(x<-1e-9 for x in d112)}) | dR128={np.mean(d128):+.4f} (W/T/L={sum(x>1e-9 for x in d128)}/{sum(abs(x)<=1e-9 for x in d128)}/{sum(x<-1e-9 for x in d128)})")

print("\n=== 5. Per-Seed Matched/Recall & ZS/Post Comparison ===")
for s in a['seeds']:
    parts = [f"s={s}"]
    for c in ('passive_random', 'balanced_pair_explore', 'balanced_pair_2x_grow_cpu', 'mscep_t1_only', 'mscep_full', 'mscep_no_self_pump'):
        row = next(x for x in a['conditions'][c]['per_seed'] if x['seed'] == s)
        zs = '-' if row['zs_success'] is None else f"{row['zs_success']:.2f}"
        ps = '-' if row['post_success'] is None else f"{row['post_success']:.2f}"
        parts.append(f"{c[:6]}:{row['matched_112']}->{row['matched_128']}({zs}/{ps})")
    print("  " + " | ".join(parts))

print("\n=== 6. Negative Controls ===")
print(json.dumps(a['negative_controls'], indent=2))
