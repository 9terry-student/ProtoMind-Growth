"""Prespecified per-bootstrap metrics for ProtoMind v0.10. Episodes are never treated as model repeats."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from track_b_origin.persistence import write_json

CURRENT = ((24, 'shift'), (40, 'A'), (56, 'B'), (72, 'AB'), (88, 'reverse'))


def metrics(r):
    table = {(e['snapshot'], e['kind']): e for e in r['evaluations']}
    new = [table[k] for k in CURRENT]
    plans = [p for e in new for p in e['plans']]
    reach = [p for p in plans if p['reachable']]
    plans_v09 = [p for e in new for p in e.get('plans_v09', [])]
    reach_v09 = [p for p in plans_v09 if p['reachable']]
    old0 = table[(0, 'old')]
    old88 = table[(88, 'old')]
    old104 = table[(104, 'old')]

    def success(e, key='plans'):
        return float(np.mean([p['success'] for p in e[key]]))

    def stratum_metric(eval_rec, stratum_name, field='success'):
        matches = [p[field] for p in eval_rec['plans'] if p.get('stratum') == stratum_name]
        return float(np.mean(matches)) if matches else 0.0

    probes = r.get('compositional_probes', [])
    probes_56 = [p for p in probes if p['snapshot'] == 56]
    probes_72 = [p for p in probes if p['snapshot'] == 72]
    reach_56 = [p for p in probes_56 if p['reachable']]
    reach_72 = [p for p in probes_72 if p['reachable']]
    neg_56 = [p for p in probes_56 if not p['reachable']]
    neg_72 = [p for p in probes_72 if not p['reachable']]

    def tag_metric(probe_list, tag_name, field='success'):
        matches = [p[field] for p in probe_list if p['tag'] == tag_name]
        return float(np.mean(matches)) if matches else 0.0

    result = dict(
        # Overall continual new-regime performance (repaired v0.10 grid)
        new_prediction_mse=float(np.mean([e['prediction_mse'] for e in new])),
        new_goal_success=float(np.mean([p['success'] for p in plans])),
        new_goal_count=len(plans),
        new_reachable_success=float(np.mean([p['success'] for p in reach])) if reach else 0.0,
        new_reachable_count=len(reach),
        new_oracle_regret=float(np.mean([p['regret'] for p in plans])),
        new_reachable_regret=float(np.mean([p['regret'] for p in reach])) if reach else 0.0,
        # Preserved v0.9 7-task grid comparison
        v09_new_goal_success=float(np.mean([p['success'] for p in plans_v09])) if plans_v09 else 0.0,
        v09_new_reachable_success=float(np.mean([p['success'] for p in reach_v09])) if reach_v09 else 0.0,
        v09_new_oracle_regret=float(np.mean([p['regret'] for p in plans_v09])) if plans_v09 else 0.0,
        # Individual relation learning accuracy (A at 40, B at 56)
        single_A_mse=float(table[(40, 'A')]['prediction_mse']),
        single_B_mse=float(table[(56, 'B')]['prediction_mse']),
        single_A_goal_success=stratum_metric(table[(40, 'A')], 'single_A', 'success'),
        single_B_goal_success=stratum_metric(table[(56, 'B')], 'single_B', 'success'),
        single_A_regret=stratum_metric(table[(40, 'A')], 'single_A', 'regret'),
        single_B_regret=stratum_metric(table[(56, 'B')], 'single_B', 'regret'),
        # Unseen composition (Zero-shot AB at snapshot 56, before AB training)
        zero_shot_AB_mse=float(table[(56, 'AB')]['prediction_mse']),
        zero_shot_reverse_mse=float(table[(56, 'reverse')]['prediction_mse']),
        zero_shot_AB_success=success(table[(56, 'AB')]),
        zero_shot_chain_h4_success=stratum_metric(table[(56, 'AB')], 'composition_h4', 'success'),
        zero_shot_chain_h5_success=stratum_metric(table[(56, 'AB')], 'composition_h5', 'success'),
        zero_shot_chain_success=stratum_metric(table[(56, 'AB')], 'composition_h5', 'success'),
        zero_shot_chain_h5_regret=stratum_metric(table[(56, 'AB')], 'composition_h5', 'regret'),
        # Multi-instance unseen compositions at snapshot 56 (15 reachable tasks across 5 compositional families x 3 instances)
        zero_shot_multi_comp_success=float(np.mean([p['success'] for p in reach_56])) if reach_56 else 0.0,
        zero_shot_multi_comp_regret=float(np.mean([p['regret'] for p in reach_56])) if reach_56 else 0.0,
        zero_shot_tag_AB_h4=tag_metric(probes_56, 'chain_AB_h4', 'success'),
        zero_shot_tag_AB_mid_h5=tag_metric(probes_56, 'chain_AB_mid_h5', 'success'),
        zero_shot_tag_AB_h5=tag_metric(probes_56, 'chain_AB_h5', 'success'),
        zero_shot_tag_rev_h4=tag_metric(probes_56, 'chain_reverse_AB_h4', 'success'),
        zero_shot_tag_rev_h5=tag_metric(probes_56, 'chain_reverse_AB_h5', 'success'),
        # Direct post-AB learning (Snapshot 72, after 16 episodes of AB)
        learned_AB_mse=float(table[(72, 'AB')]['prediction_mse']),
        learned_AB_success=success(table[(72, 'AB')]),
        learned_chain_h4_success=stratum_metric(table[(72, 'AB')], 'composition_h4', 'success'),
        learned_chain_h5_success=stratum_metric(table[(72, 'AB')], 'composition_h5', 'success'),
        learned_chain_success=stratum_metric(table[(72, 'AB')], 'composition_h5', 'success'),
        learned_chain_h5_regret=stratum_metric(table[(72, 'AB')], 'composition_h5', 'regret'),
        learned_multi_comp_success=float(np.mean([p['success'] for p in reach_72])) if reach_72 else 0.0,
        learned_multi_comp_regret=float(np.mean([p['regret'] for p in reach_72])) if reach_72 else 0.0,
        learned_tag_AB_h4=tag_metric(probes_72, 'chain_AB_h4', 'success'),
        learned_tag_AB_mid_h5=tag_metric(probes_72, 'chain_AB_mid_h5', 'success'),
        learned_tag_AB_h5=tag_metric(probes_72, 'chain_AB_h5', 'success'),
        learned_tag_rev_h4=tag_metric(probes_72, 'chain_reverse_AB_h4', 'success'),
        learned_tag_rev_h5=tag_metric(probes_72, 'chain_reverse_AB_h5', 'success'),
        # Negative controls (unreachable compositional targets in A-only, B-only, or out-of-range AB)
        neg_control_false_success_56=float(np.mean([p['success'] for p in neg_56])) if neg_56 else 0.0,
        neg_control_false_success_72=float(np.mean([p['success'] for p in neg_72])) if neg_72 else 0.0,
        # Retention of old knowledge
        old_initial_mse=float(old0['prediction_mse']),
        old_before_return_mse=float(old88['prediction_mse']),
        old_after_return_mse=float(old104['prediction_mse']),
        old_forgetting_before=float(old88['prediction_mse'] - old0['prediction_mse']),
        old_forgetting_after=float(old104['prediction_mse'] - old0['prediction_mse']),
        old_initial_success=success(old0),
        old_before_return_success=success(old88),
        old_after_return_success=success(old104),
        # Budget and structure
        parameter_growth=r['budget']['parameters'] - r['budget']['initial_parameters'],
        added_relations=sum(e['approved'] for e in r['events']),
        novel_episode_flags=sum(e.get('novel', False) for e in r['curves']),
        **r['budget'],
    )
    result['acquisition_actions'] = {}
    boundaries = ((0, 8, 'old'), (8, 24, 'shift'), (24, 40, 'A'), (40, 56, 'B'), (56, 72, 'AB'), (72, 88, 'reverse'), (88, 104, 'return'))
    for start, end, name in boundaries:
        curve = np.asarray([c['mse'] for c in r['curves'][start:end]])
        target = float(curve[:4].mean()) * .5
        hit = next(((i + 1) * 12 for i in range(7, len(curve)) if curve[i - 3:i + 1].mean() <= target), None)
        result['acquisition_actions'][name] = hit
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    rows = []
    for f in sorted((out / 'runs').glob('*.json')):
        r = json.loads(f.read_text())
        rows.append(dict(model=r['lock']['model'], condition=r['lock']['condition'], metrics=metrics(r)))
    aggregate = {}
    paired = {}
    for condition in sorted({r['condition'] for r in rows}):
        selected = [r for r in rows if r['condition'] == condition]
        record = {}
        for key, value in selected[0]['metrics'].items():
            if not isinstance(value, (int, float)):
                continue
            vals = [r['metrics'][key] for r in selected]
            record[key] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0., per_model=vals)
        aggregate[condition] = record
    by = {(r['model'], r['condition']): r['metrics'] for r in rows}
    pairs = (
        ('growth', 'fixed'),
        ('growth', 'static'),
        ('growth', 'all_pairs'),
        ('growth', 'v09_growth'),
        ('growth', 'v09_all_pairs'),
        ('growth', 'no_gate'),
        ('growth', 'no_preserve'),
        ('growth', 'no_cond_fit'),
        ('growth', 'no_chain_rollout'),
        ('growth', 'no_relations'),
        ('growth', 'no_plan_use'),
        ('all_pairs', 'neural'),
        ('static', 'neural_small'),
    )
    compare_keys = (
        'new_prediction_mse', 'new_goal_success', 'new_reachable_success', 'new_oracle_regret',
        'zero_shot_AB_mse', 'zero_shot_chain_h5_success', 'zero_shot_multi_comp_success',
        'learned_chain_h5_success', 'learned_multi_comp_success', 'old_forgetting_after',
    )
    for left, right in pairs:
        models = sorted(m for m, c in by if c == left and (m, right) in by)
        if not models:
            continue
        paired[left + '_minus_' + right] = {
            key: [by[(m, left)][key] - by[(m, right)][key] for m in models]
            for key in compare_keys
        }
    subsets = {}
    for label, indices in (('blind_models', (1, 2, 4)), ('fresh_bootstraps', (3, 4)), ('preserved_bootstraps', (0, 1, 2))):
        subsets[label] = {}
        for condition in aggregate:
            group = [r for r in rows if r['model'] in indices and r['condition'] == condition]
            if group:
                subsets[label][condition] = {
                    k: dict(mean=float(np.mean([r['metrics'][k] for r in group])), models=[r['model'] for r in group])
                    for k in ('new_prediction_mse', 'new_goal_success', 'new_reachable_success', 'new_oracle_regret', 'zero_shot_multi_comp_success', 'learned_multi_comp_success')
                }
    write_json(out / 'analysis.json', dict(
        replication_unit='independent bootstrap model, descriptive n only',
        rows=rows, aggregate=aggregate, paired=paired, subsets=subsets,
    ))
    with (out / 'metrics.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        keys = [k for k, v in rows[0]['metrics'].items() if isinstance(v, (int, float))]
        writer = csv.DictWriter(stream, fieldnames=['model', 'condition'] + keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(model=r['model'], condition=r['condition'], **{k: r['metrics'][k] for k in keys}))
    summary_keys = ('new_prediction_mse', 'new_goal_success', 'zero_shot_chain_h5_success', 'zero_shot_multi_comp_success', 'learned_chain_h5_success', 'learned_multi_comp_success', 'parameter_growth')
    print(json.dumps({c: {k: round(d[k]['mean'], 6) for k in summary_keys} for c, d in aggregate.items()}, indent=2))


if __name__ == '__main__':
    main()
