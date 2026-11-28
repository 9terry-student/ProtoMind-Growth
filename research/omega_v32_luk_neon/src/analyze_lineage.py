"""Registered A2/A3 summary (DUAL_UTILITY_CONTRACT A2_lineage)."""
import glob, json, sys
import numpy as np
L = json.load(open(sys.argv[1]))
vp = {}
for f in glob.glob('/home/claude/v31data/runs/rslRank004/SFK_*__*.json'):
    for r in json.load(open(f))['arms']['LateRank']['revisions']:
        vp[r['key']] = r['independent_anchor_gain']
rows = []
for x in L:
    ca = x['certified'] - x['birth']
    real = x['T_pre']['Real']['indep'][ca - 1]
    row = {'root': x['root'], 'family': x['family'], 'depth': x['depth'], 'birth': x['birth'], 'certified': x['certified'],
           'parent_VP_birth': vp[x['parent']], 'parent_depth': x['parent_depth'], 'replay_rel_err': x['replay_rel_err'],
           'real_indep_at_cert': real, 'real_late_trial': x['T_pre']['Real']['late_trial_gain']}
    for t in ('T_pre', 'T_birth'):
        for arm, v in x[t].items():
            if arm == 'Real': continue
            row[f'{t}:{arm}:delta_cert'] = real - v['indep'][ca - 1]
            row[f'{t}:{arm}:delta_age12'] = x['T_pre']['Real']['indep'][-1] - v['indep'][-1]
            row[f'{t}:{arm}:streak_by12'] = v['streak_age'] is not None
            if t == 'T_pre':
                row[f'T_pre:{arm}:late_trial'] = v['late_trial_gain']
                row[f'T_pre:{arm}:would_admit'] = v['late_trial_gain'] >= 0.004
    for arm, v in x['T_deploy'].items():
        if arm != 'Real': row[f'T_deploy:{arm}:delta'] = x['T_deploy']['Real'] - v
    rows.append(row)
def frac(key, thr=0.012, sub=None):
    s = [r for r in rows if key in r and (sub is None or sub(r))]
    return {'n': len(s), 'k': sum(r[key] >= thr for r in s), 'mean': float(np.mean([r[key] for r in s])) if s else None}
res = {'n_children': len(rows), 'roots': sorted(set(r['root'] for r in rows)),
       'replay_max_rel_err': max(r['replay_rel_err'] for r in rows),
       'T_pre_blocked': frac('T_pre:Blocked:delta_cert'), 'T_pre_random': frac('T_pre:Random:delta_cert'),
       'T_pre_shuffled': frac('T_pre:Shuffled:delta_cert'), 'T_birth_blocked': frac('T_birth:Blocked:delta_cert'),
       'T_birth_random': frac('T_birth:Random:delta_cert'), 'T_deploy_blocked': frac('T_deploy:Blocked:delta'),
       'parent_no_ancestor': frac('T_pre:ParentNoAncestor:delta_cert'), 'grandparent': frac('T_pre:Grandparent:delta_cert'),
       'low_VP_parent_children': [{k: r[k] for k in ('root', 'depth', 'birth', 'parent_VP_birth', 'T_pre:Blocked:delta_cert', 'T_pre:Random:delta_cert', 'T_pre:Shuffled:delta_cert', 'T_pre:Blocked:would_admit')} for r in rows if r['parent_VP_birth'] < 0.012],
       'would_admit_real': sum(r['real_late_trial'] >= 0.004 for r in rows), 'would_admit_blocked': sum(r['T_pre:Blocked:would_admit'] for r in rows),
       'criterion_ancestor_learning_contribution': None, 'rows': rows}
el = [r for r in rows]
ok = sum(r['T_pre:Blocked:delta_cert'] >= 0.012 and r['T_pre:Random:delta_cert'] >= 0.012 for r in el)
res['criterion_ancestor_learning_contribution'] = {'k_both_ge_0.012': ok, 'n': len(el), 'met_2_3': ok >= 2 * len(el) / 3}
json.dump(res, open(sys.argv[2], 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1))
