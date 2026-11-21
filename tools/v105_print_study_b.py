"""Compute & print Study B exact same-seed cross-budget statistics (50% vs 75% vs 100%)
plus true per-relation first-discovery transitions from saved 4-episode traces.
"""
import json
from pathlib import Path
import numpy as np

from track_b_v101.worlds import BlindWorldSpec
from tools.v105_experiment import analyze_study_b_cross_budget, V105_CONDITIONS, BUDGET_CONFIGS, _holm_bonferroni

cross = analyze_study_b_cross_budget(
    'results/v105_confirmation_study_a',
    'results/v105_confirmation_study_b_75',
    'results/v105_confirmation_study_b_50',
    'results/v105_confirmation_study_b_cross_analysis.json',
    ni_margin=0.05,
)

print("=== 1. Study B Same-Seed Summary (Exact Same N=16 Confirmation Envs across 50%, 75%, 100%) ===")
for b_tag in ('50pct_1152', '75pct_1728', '100pct_2304'):
    print(f"\n--- {b_tag} ---")
    for cond in V105_CONDITIONS:
        s = cross['summary_by_budget'][b_tag][cond]
        print(
            f"  {cond:24s} | R_zs={s['recall_zs']:.3f} R_post={s['recall_post']:.3f} AUC={s['recall_auc_zs']:.3f} | "
            f"Prec={s['precision_zs']:.3f} WApp={s['wrong_approval_zs']:.3f} FSlot={s['false_slot_zs']:.4f} | "
            f"ZS={s['zs_success_env']:.3f} Post={s['post_success_env']:.3f} | Rev={s['total_revocations']} Reapp={s['total_reapprovals']} | totCPU={s['total_cpu']:.2f}s"
        )

print("\n=== 2. Study B Pre-Registered Same-Seed Hypotheses (B1 & B2, N=16) ===")
b1 = cross['no_chain_75_vs_balanced_100']
print(f"B1 [no_chain@75% (1728) vs balanced@100% (2304)]:")
print(f"  R_zs  : diff={b1['recall_zs']['mean_diff']:+.4f} (95%CI=[{b1['recall_zs']['ci95_low']:+.4f},{b1['recall_zs']['ci95_high']:+.4f}]) W/T/L={b1['recall_zs']['wins']}/{b1['recall_zs']['ties']}/{b1['recall_zs']['losses']} | NI(>-0.05): CI_pass={b1['recall_zs']['ni_pass_ci95']} ni_p={b1['recall_zs']['ni_perm_p_one_sided']:.5f} 2s_p={b1['recall_zs']['perm_p_two_sided']:.5f}")
print(f"  R_post: diff={b1['recall_post']['mean_diff']:+.4f} (95%CI=[{b1['recall_post']['ci95_low']:+.4f},{b1['recall_post']['ci95_high']:+.4f}]) | NI(>-0.05): CI_pass={b1['recall_post']['ni_pass_ci95']} ni_p={b1['recall_post']['ni_perm_p_one_sided']:.5f}")
print(f"  TotCPU: diff={b1['total_cpu']['mean_diff']:+.3f}s (95%CI=[{b1['total_cpu']['ci95_low']:+.3f},{b1['total_cpu']['ci95_high']:+.3f}]) p={b1['total_cpu']['perm_p_two_sided']:.5f}")

b1p = cross['no_chain_75_vs_passive_100']
print(f"Extra [no_chain@75% (1728) vs passive@100% (2304)]:")
print(f"  R_zs  : diff={b1p['recall_zs']['mean_diff']:+.4f} (95%CI=[{b1p['recall_zs']['ci95_low']:+.4f},{b1p['recall_zs']['ci95_high']:+.4f}]) W/T/L={b1p['recall_zs']['wins']}/{b1p['recall_zs']['ties']}/{b1p['recall_zs']['losses']} | NI(>-0.05): CI_pass={b1p['recall_zs']['ni_pass_ci95']} ni_p={b1p['recall_zs']['ni_perm_p_one_sided']:.5f}")

b2_50 = cross['no_chain_50_vs_passive_50']['recall_zs']
b2_75 = cross['no_chain_75_vs_passive_75']['recall_zs']
holm_b2 = _holm_bonferroni({'50pct': b2_50['perm_p_two_sided'], '75pct': b2_75['perm_p_two_sided']})
print(f"B2 [no_chain vs passive_random at 50% & 75%, Holm-Bonferroni]:")
print(f"  50pct : diff={b2_50['mean_diff']:+.4f} (95%CI=[{b2_50['ci95_low']:+.4f},{b2_50['ci95_high']:+.4f}]) W/T/L={b2_50['wins']}/{b2_50['ties']}/{b2_50['losses']} raw_p={b2_50['perm_p_two_sided']:.5f} holm_p={holm_b2['50pct']['holm_p']:.5f}")
print(f"  75pct : diff={b2_75['mean_diff']:+.4f} (95%CI=[{b2_75['ci95_low']:+.4f},{b2_75['ci95_high']:+.4f}]) W/T/L={b2_75['wins']}/{b2_75['ties']}/{b2_75['losses']} raw_p={b2_75['perm_p_two_sided']:.5f} holm_p={holm_b2['75pct']['holm_p']:.5f}")

print(f"Extra [no_chain vs no_self_pump at 50% & 75%]:")
for tag, key in (('50pct', 'no_chain_50_vs_no_self_pump_50'), ('75pct', 'no_chain_75_vs_no_self_pump_75')):
    v = cross[key]['recall_zs']
    print(f"  {tag}: diff={v['mean_diff']:+.4f} (95%CI=[{v['ci95_low']:+.4f},{v['ci95_high']:+.4f}]) NI_pass={v['ni_pass_ci95']} ni_p={v['ni_perm_p_one_sided']:.5f}")

print("\n=== 3. Exact Per-Relation First-Discovery Transitions After Phase Entry (Study A N=32, from saved 4-ep traces) ===")
phase_start_ep = {'old': 0, 'A': 16, 'B': 48, 'C': 80}
seeds_32 = json.loads(Path('docs/v105_confirmation_seeds.json').read_text())['seeds']
for cond in V105_CONDITIONS:
    all_lag_trans = []
    by_rel_found = {nm: 0 for nm in ('old', 'A', 'B', 'B_mid', 'C', 'B_branch', 'D_conv')}
    by_rel_lag = {nm: [] for nm in by_rel_found}
    for s in seeds_32:
        r = json.loads(Path(f'results/v105_confirmation_study_a/runs/s{s}_{cond}.json').read_text())
        sp = BlindWorldSpec(s)
        trace = r['discovery_dynamics']['trace']
        first_ep = {}
        for pt in trace:
            for slot in pt['matched']:
                if slot not in first_ep:
                    first_ep[slot] = pt['ep']
        for nm, rel in sp.relations.items():
            sl = rel['slot']
            if sl in first_ep and first_ep[sl] <= 112:
                by_rel_found[nm] += 1
                lag_ep = max(4, first_ep[sl] - phase_start_ep[rel['phase']])
                by_rel_lag[nm].append(lag_ep * 16)
                all_lag_trans.append(lag_ep * 16)
    rel_summary = {nm: f"{by_rel_found[nm]}/32({np.mean(by_rel_lag[nm]):.0f}t)" if by_rel_lag[nm] else "0/32" for nm in by_rel_found}
    print(f"  {cond:24s} | Mean lag to discovery={np.mean(all_lag_trans):.1f} trans ({len(all_lag_trans)}/224 found<=112) | {rel_summary}")
