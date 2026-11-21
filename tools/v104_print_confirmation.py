"""Print full v0.10.4 24-seed confirmation statistics & pre-registered H1-H4 evaluation."""
import json
from pathlib import Path
import numpy as np

a = json.loads(Path('results/v104_confirmation/analysis.json').read_text())

print("=== 1. Paired Environment-Level Statistical Tests (N=24, mscep_no_self_pump vs each condition) ===")
for k, v in a['paired_comparisons'].items():
    r112 = v['recall_112']
    r128 = v['recall_128']
    ecpu = v['explore_cpu_seconds']
    tcpu = v['total_cpu_seconds']
    sp = v['inter_span']
    print(f"\n[{k}]")
    print(f"  R@112 : diff={r112['mean_diff']:+.4f} (SE={r112['se_diff']:.4f}, 95%CI=[{r112['ci95_low']:+.4f},{r112['ci95_high']:+.4f}]) W/T/L={r112['wins']}/{r112['ties']}/{r112['losses']} | perm_p={r112['perm_p_two_sided']:.5f} wilcoxon_p={r112['wilcoxon_p_two_sided']:.5f}")
    print(f"  R@128 : diff={r128['mean_diff']:+.4f} (SE={r128['se_diff']:.4f}, 95%CI=[{r128['ci95_low']:+.4f},{r128['ci95_high']:+.4f}]) W/T/L={r128['wins']}/{r128['ties']}/{r128['losses']} | perm_p={r128['perm_p_two_sided']:.5f} wilcoxon_p={r128['wilcoxon_p_two_sided']:.5f}")
    print(f"  ExpCPU: diff={ecpu['mean_diff']:+.4f}s (95%CI=[{ecpu['ci95_low']:+.4f},{ecpu['ci95_high']:+.4f}]) | perm_p={ecpu['perm_p_two_sided']:.5f}")
    print(f"  TotCPU: diff={tcpu['mean_diff']:+.4f}s (95%CI=[{tcpu['ci95_low']:+.4f},{tcpu['ci95_high']:+.4f}]) | perm_p={tcpu['perm_p_two_sided']:.5f}")
    print(f"  Span  : diff={sp['mean_diff']:+.4f} (95%CI=[{sp['ci95_low']:+.4f},{sp['ci95_high']:+.4f}]) | perm_p={sp['perm_p_two_sided']:.5f}")

print("\n=== 2. Full Condition Metrics (N=24) ===")
for c, s in a['conditions'].items():
    print(json.dumps({
        'cond': c,
        'R112': round(s['recall_112'], 4),
        'M112': f"{s['matched_112_total']}/{s['total_relations']}",
        'R128': round(s['recall_128'], 4),
        'M128': f"{s['matched_128_total']}/{s['total_relations']}",
        'P112': round(s['precision_112'], 4),
        'WA112': round(s['wrong_approval_112'], 4),
        'FS112': round(s['false_slot_112'], 4),
        'NFPR112': round(s['null_fpr_112'], 4),
        'thMAE112': round(s['th_mae_112'], 4),
        'cRel112': round(s['c_rel_err_112'], 4),
        'ZS_env': round(s['zs_success_env_mean'], 4),
        'ZS_pool': round(s['zs_success_task_pooled'], 4),
        'ZS_reg': round(s['zs_regret_env_mean'], 4),
        'Post_env': round(s['post_success_env_mean'], 4),
        'Post_pool': round(s['post_success_task_pooled'], 4),
        'Post_reg': round(s['post_regret_env_mean'], 4),
        'Ret': round(s['retention'], 4),
        'Drop': s['dropped_relations_total'],
        'old16': round(s['old_mse_16'], 5),
        'old144': round(s['old_mse_144'], 5),
        'old_d': round(s['old_mse_delta'], 5),
        'Span': round(s['mean_inter_span'], 4),
        'Both25': round(s['mean_inter_both_tails_025'], 4),
        'Self': round(s['mean_self_transition_rate'], 4),
        'DirPairs': round(s['mean_directed_pair_transitions'], 1),
        'exp_cpu': round(s['mean_explore_cpu_seconds'], 3),
        'tot_cpu': round(s['mean_total_cpu_seconds'], 3),
        'wall_s': round(s['mean_wall_seconds'], 2),
        'params': round(s['mean_parameters'], 1),
    }))

print("\n=== 3. Per-Task-Type Compositional Success (ZS @112 & Post @128) ===")
for c, s in a['conditions'].items():
    print(f"  {c:26s} | ZS={s['per_task_type_zs']} | Post={s['per_task_type_post']}")

print("\n=== 4. Recall Learning Curve across Episode Milestones (16, 48, 80, 112, 128, 144) ===")
for c, s in a['conditions'].items():
    rc = {k: round(v, 4) for k, v in s['recall_curve'].items()}
    print(f"  {c:26s} | {rc}")

print("\n=== 5. Per-Environment Eligibility Breakdown (24 seeds) ===")
el = a['eligibility']
print(f"Eligible envs: {el['eligible_envs']}/{el['total_envs']} | Eligible tasks: {el['eligible_tasks']}/{el['total_tasks']} | Rate: {el['per_env_mean_rate']:.4f} | Inelig: {el['ineligibility_reasons']}")
for row in el['per_env']:
    if row['eligible_tasks'] > 0:
        print(f"  seed={row['seed']} elig={row['eligible_tasks']}/8 ({row['eligibility_rate']:.3f}) tags={row['tags']}")
