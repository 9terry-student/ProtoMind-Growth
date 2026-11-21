"""Print complete Study A (N=32) statistical analysis & pre-registered P1/P2/P3/S1 evaluation."""
import json
from pathlib import Path

a = json.loads(Path('results/v105_confirmation_study_a/analysis.json').read_text())

print("=== 1. Study A Paired Non-Inferiority & Superiority Stats (N=32 envs, mscep_nsp_no_chain vs each) ===")
for k, v in a['paired_comparisons'].items():
    rz = v['recall_zs']
    rp = v['recall_post']
    auc = v['recall_auc_zs']
    ec = v['explore_cpu_seconds']
    tc = v['total_cpu_seconds']
    print(f"\n[{k}]")
    print(f"  R@112 : diff={rz['mean_diff']:+.4f} (SE={rz['se_diff']:.4f}, 95%CI=[{rz['ci95_low']:+.4f},{rz['ci95_high']:+.4f}]) W/T/L={rz['wins']}/{rz['ties']}/{rz['losses']} | 2s_perm_p={rz['perm_p_two_sided']:.5f} wilc_p={rz['wilcoxon_p_two_sided']:.5f} | NI(>-0.05): CI_pass={rz['ni_pass_ci95']} ni_p={rz['ni_perm_p_one_sided']:.5f}")
    print(f"  R@128 : diff={rp['mean_diff']:+.4f} (SE={rp['se_diff']:.4f}, 95%CI=[{rp['ci95_low']:+.4f},{rp['ci95_high']:+.4f}]) W/T/L={rp['wins']}/{rp['ties']}/{rp['losses']} | 2s_perm_p={rp['perm_p_two_sided']:.5f} wilc_p={rp['wilcoxon_p_two_sided']:.5f} | NI(>-0.05): CI_pass={rp['ni_pass_ci95']} ni_p={rp['ni_perm_p_one_sided']:.5f}")
    print(f"  AUC_zs: diff={auc['mean_diff']:+.4f} (95%CI=[{auc['ci95_low']:+.4f},{auc['ci95_high']:+.4f}]) | 2s_perm_p={auc['perm_p_two_sided']:.5f}")
    print(f"  ExpCPU: diff={ec['mean_diff']:+.4f}s (95%CI=[{ec['ci95_low']:+.4f},{ec['ci95_high']:+.4f}]) | 2s_perm_p={ec['perm_p_two_sided']:.5f}")
    print(f"  TotCPU: diff={tc['mean_diff']:+.4f}s (95%CI=[{tc['ci95_low']:+.4f},{tc['ci95_high']:+.4f}]) | 2s_perm_p={tc['perm_p_two_sided']:.5f}")

print("\n=== 2. Holm-Bonferroni Primary Baseline Family (R@112) ===")
print(json.dumps(a['holm_primary_baselines_r_zs'], indent=2))

print("\n=== 3. Full Condition Table (N=32) ===")
for c, s in a['conditions'].items():
    print(json.dumps({
        'cond': c,
        'R112': round(s['recall_zs'], 4),
        'M112': f"{s['matched_zs_total']}/{s['total_relations']}",
        'R128': round(s['recall_post'], 4),
        'M128': f"{s['matched_post_total']}/{s['total_relations']}",
        'AUC_zs': round(s['recall_auc_zs'], 4),
        '1stTrans': round(s['mean_first_discovery_transitions'], 1),
        'Rev': s['total_revocations'],
        'Reapp': s['total_reapprovals'],
        'P112': round(s['precision_zs'], 4),
        'WA112': round(s['wrong_approval_zs'], 4),
        'FS112': round(s['false_slot_zs'], 4),
        'NFPR112': round(s['null_fpr_zs'], 4),
        'thMAE': round(s['th_mae_zs'], 4),
        'cRel': round(s['c_rel_err_zs'], 4),
        'ZS_env': round(s['zs_success_env_mean'], 4),
        'ZS_pool': round(s['zs_success_task_pooled'], 4),
        'ZS_reg': round(s['zs_regret_env_mean'], 4),
        'Post_env': round(s['post_success_env_mean'], 4),
        'Post_pool': round(s['post_success_task_pooled'], 4),
        'Ret': round(s['retention'], 4),
        'Drop': s['dropped_relations_total'],
        'old16': round(s['old_mse_first'], 5),
        'old144': round(s['old_mse_end'], 5),
        'oldOnly144': round(s['old_mse_slot_only_end'], 5),
        'D2_144': round(s['old_mse_d2_spurious_end'], 5),
        'expCPU': round(s['mean_explore_cpu_seconds'], 3),
        'totCPU': round(s['mean_total_cpu_seconds'], 3),
        'params': round(s['mean_parameters'], 1),
    }))

print("\n=== 4. Negative Controls & Per-Task-Type ===")
print(json.dumps(a['negative_controls'], indent=2))
for c, s in a['conditions'].items():
    print(f"  {c:24s} | ZS={s['per_task_type_zs']} | Post={s['per_task_type_post']}")
