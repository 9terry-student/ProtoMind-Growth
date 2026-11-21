"""Detailed 7-point diagnostic on v0.10.4 fresh 8-seed development results."""
import json
from pathlib import Path
import numpy as np
from track_b_v101.worlds import BlindWorldSpec

d = json.loads(Path('results/v104_development/analysis.json').read_text())
print("=== 1. Paired Env-Level Stats (mscep_no_self_pump vs each condition, N=8 dev envs) ===")
for k, v in d['paired_comparisons'].items():
    r112 = v['recall_112']
    r128 = v['recall_128']
    sp = v['inter_span']
    print(
        f"  {k:32s} | dR112={r112['mean_diff']:+.4f} (W/T/L={r112['wins']}/{r112['ties']}/{r112['losses']}, p={r112['perm_p_two_sided']:.4f}) | "
        f"dR128={r128['mean_diff']:+.4f} (W/T/L={r128['wins']}/{r128['ties']}/{r128['losses']}, p={r128['perm_p_two_sided']:.4f}) | "
        f"dSpan={sp['mean_diff']:+.3f}"
    )

print("\n=== 2. Estimation Error (th MAE, c rel err) & Excitation Audit ===")
for c, s in d['conditions'].items():
    print(
        f"  {c:26s} | thMAE={s['th_mae_112']:.4f} cRel={s['c_rel_err_112']:.4f} | "
        f"Self={s['mean_self_transition_rate']:.3f} DirPairs={s['mean_directed_pair_transitions']:.0f}/2160 "
        f"Span={s['mean_inter_span']:.3f} BothTails25={s['mean_inter_both_tails_025']:.3f} | "
        f"Dropped128->144={s['dropped_relations_total']} oldMSE_d={s['old_mse_delta']:+.5f}"
    )

print("\n=== 3. Check False-Slot Approvals & Missed Relations on mscep_no_self_pump vs mscep_nsp_no_chain vs mscep_full ===")
for c in ('mscep_full', 'mscep_no_self_pump', 'mscep_nsp_no_chain', 'mscep_nsp_one_sided'):
    print(f"--- {c} ---")
    for seed in d['seeds']:
        r = json.loads(Path(f'results/v104_development/runs/s{seed}_{c}.json').read_text())
        sp = BlindWorldSpec(seed)
        ev112 = next(e for e in r['evaluations'] if e['at'] == 112)
        ev128 = next(e for e in r['evaluations'] if e['at'] == 128)
        truth_slots = {rel['slot']: name for name, rel in sp.relations.items()}
        false_ev = [e for e in r['events'] if e.get('approved') and e['slot'] not in truth_slots]
        m112 = set(ev112['discovery']['matched'])
        m128 = set(ev128['discovery']['matched'])
        miss112 = [f"{nm}(th={rel['th']:+.2f},gk={sp.gamma[rel['k']]:.2f},drv={rel['k']==sp.axes[0]})" for nm, rel in sp.relations.items() if rel['slot'] not in m112]
        miss128 = [f"{nm}(th={rel['th']:+.2f},gk={sp.gamma[rel['k']]:.2f})" for nm, rel in sp.relations.items() if rel['slot'] not in m128]
        if false_ev or len(miss128) > 0:
            print(f"  s={str(seed)[-4:]} false_slots={len(false_ev)} m112={miss112} | m128={miss128}")

print("\n=== 4. Eligibility & Per-Task-Type Breakdown ===")
el = d['eligibility']
print(f"Eligible envs: {el['eligible_envs']}/{el['total_envs']}, tasks: {el['eligible_tasks']}/{el['total_tasks']}, reasons: {el['ineligibility_reasons']}")
for c in ('passive_random', 'balanced_pair_explore', 'mscep_full', 'mscep_no_self_pump', 'mscep_nsp_no_chain', 'mscep_nsp_one_sided'):
    print(f"  {c:26s} ZS_by_type={d['conditions'][c]['per_task_type_zs']} | Post_by_type={d['conditions'][c]['per_task_type_post']}")
