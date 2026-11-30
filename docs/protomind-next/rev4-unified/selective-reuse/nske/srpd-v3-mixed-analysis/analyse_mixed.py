"""Apply the pinned V3 statistics to independently validated checkpoints and summarize runtime sensitivity."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import platform
import statistics
import time

from audit_mixed import DIGEST, PACKAGE, PREFIX, load_frozen, read, sha_file, write


def portable(x):
    if isinstance(x, dict):
        return {k: portable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [portable(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def describe(xs):
    from scipy.stats import t
    if not xs:
        return dict(n=0, mean=None, ci95=None, sd=None)
    mean = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) >= 2 else None
    d = t.ppf(.975, len(xs)-1)*sd/math.sqrt(len(xs)) if sd is not None else None
    return dict(n=len(xs), mean=mean, ci95=[mean-d, mean+d] if d is not None else None,
                sd=sd, median=statistics.median(xs), min=min(xs), max=max(xs))


def env_diagnostics(e, stats):
    cells = stats.cells(e)
    n = Counter(c.get('label', 'UNSCORABLE') for c in cells)
    out = Counter()
    rows = [r for r in e['rows'] if r['stage'] == 'TEST']
    fixed = 'Mix' if e['family'] == 'W1' else 'K2'
    drift = []
    for c in cells:
        g, b = c['g'], c['bin']
        out['same_B_Fixed_cell'] += c['reuse'] == fixed
        out['same_B_BL1_cell'] += c['reuse'] == 'BL1'
        out['same_B_noCV_cell'] += c['reuse'] == e['frozen']['noCV'][g][b]['decision']['reuse']
        if not c['scorable']:
            continue
        out['scorable'] += 1
        out['opportunity'] += c['opportunity']
        out['information_sufficient'] += c['info_sufficient']
        out['defer_with_opportunity'] += c['decision'] == 'DEFER' and c['opportunity']
        out['defer_information_sufficient'] += c['decision'] == 'DEFER' and c['info_sufficient']
        out['defer_opportunity_low_power'] += c['decision'] == 'DEFER' and c['opportunity'] and not c['info_sufficient']
        out['defer_no_opportunity'] += c['decision'] == 'DEFER' and not c['opportunity']
        out['opportunity_n_below_16'] += c['opportunity'] and c['n_update'] < stats.NSKE_NMIN
        out['opportunity_low_power_n_at_least_16'] += c['opportunity'] and not c['info_sufficient'] and c['n_update'] >= stats.NSKE_NMIN
        if c['n_update']:
            ev = e['evidence']['B'][g][b]
            denom = sum(r['W'] for r in ev)
            est = {j: sum(r['D'][j] for r in ev)/denom for j in c['theta']}
            out['cells_with_update_and_test'] += 1
            out['best_candidate_mismatch'] += min(est,key=lambda j: (est[j],j)) != c['jstar']
            out['best_test_candidate_update_above_margin'] += c['opportunity'] and est[c['jstar']] >= -stats.DELTA
            if c['opportunity']:
                drift.append(dict(candidate=c['jstar'], update_est=est[c['jstar']], test_theta=c['theta'][c['jstar']],
                                  n_update=c['n_update'], power=c['power']))
    out['same_B_Fixed_TEST_rows'] = sum(r['reuse']['B'] == fixed for r in rows)
    out['same_B_noCV_TEST_rows'] = sum(r['reuse']['B'] == r['reuse']['noCV'] for r in rows)
    out['TEST_rows'] = len(rows)
    return dict(labels=dict(n), counts=dict(out), opportunities_with_update=drift)


def summarize(group, risks, diagnostics, stats):
    rr = [risks[e['env_tag']] for e in group]
    arm_names = sorted({k for r in rr for k in r})
    h4 = stats.pd_h4(group, rule_set='AMD1') if group else None
    labels = Counter()
    d = Counter()
    drift_means = defaultdict(list)
    for e in group:
        x = diagnostics[e['env_tag']]
        labels.update(x['labels'])
        d.update(x['counts'])
        dr = x['opportunities_with_update']
        if dr:
            drift_means['update_est_at_TEST_best'].append(statistics.mean(a['update_est'] for a in dr))
            drift_means['test_theta_at_TEST_best'].append(statistics.mean(a['test_theta'] for a in dr))
            drift_means['update_minus_test_at_TEST_best'].append(statistics.mean(a['update_est']-a['test_theta'] for a in dr))
    return dict(n_environments=len(group), families=dict(Counter(e['family'] for e in group)),
                mean_risk={a:describe([r[a] for r in rr]) for a in arm_names},
                paired_B_minus={a:describe([r['B']-r[a] for r in rr]) for a in arm_names if a != 'B'},
                cell_labels=dict(labels), assertions_by_cell_descriptive=dict(d),
                update_vs_test_descriptive={k:describe(v) for k,v in drift_means.items()},
                h4_counts={k:{'numerator':s['a_total'],'denominator':s['n_total'],'n_env_contributing':s['contributing_envs']}
                           for k,s in h4['sub'].items()} if h4 else {})


def auxiliary_partitions(envs, stats):
    by_family = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    powers = {level: defaultdict(Counter) for level in (.7, .8, .9)}
    for env in envs:
        family = env['family']
        rows = defaultdict(list)
        for row in env['rows']:
            if row['stage'] == 'DECISION':
                rows['DECISION_TEST_0'].append(row)
            else:
                for key in ('g', 'bin', 'nu'):
                    rows[f'TEST_{key}_{row[key]}'].append(row)
        for label, group in rows.items():
            den = sum(r['den'] for r in group)
            for arm in stats.POLICIES:
                by_family[family][label][arm].append(sum(r['num'][arm] for r in group)/den)
        cells = [c for c in stats.cells(env) if c['scorable']]
        for level, counts in powers.items():
            sufficient = [c for c in cells if c['opportunity'] and c['power'] >= level]
            insufficient = [c for c in cells if not (c['opportunity'] and c['power'] >= level)]
            c_count = sum(c['decision']=='ACCEPT' and c['theta'][c['reuse']] < -stats.DELTA for c in sufficient)
            d_count = sum(c['decision']=='DEFER' for c in insufficient)
            counts[family].update(dict(c_num=c_count, c_den=len(sufficient), c_n_env=int(bool(sufficient)),
                                       d_num=d_count, d_den=len(insufficient), d_n_env=int(bool(insufficient))))
    return dict(partitioned_risks={f:{key:{arm:describe(v) for arm,v in arms.items()} for key,arms in values.items()}
                                    for f,values in by_family.items()},
                power_thresholds_descriptive={str(k):{f:dict(v) for f,v in vals.items()} for k,vals in powers.items()})


def w2_difference(a, b, risks):
    from scipy.stats import t
    out = {}
    for control in ('A_frozen','Sham','Fixed','BL1','Shadow','noCV'):
        x, y = [[risks[e['env_tag']]['B'] - risks[e['env_tag']][control] for e in s] for s in (a,b)]
        if min(len(x),len(y)) < 2:
            continue
        d = statistics.mean(x)-statistics.mean(y)
        vx, vy = statistics.variance(x)/len(x), statistics.variance(y)/len(y)
        denom = vx**2/(len(x)-1)+vy**2/(len(y)-1)
        margin = t.ppf(.975, (vx+vy)**2/denom)*math.sqrt(vx+vy) if denom else 0
        out[control] = dict(n_a=len(x), n_b=len(y), difference_in_paired_contrasts=d, ci95=[d-margin,d+margin])
    return out


def resources(meter, inventory, stat_cpu, stat_wall):
    budgets = meter['budgets']
    fps = meter['fingerprints']
    ref = fps.get('BASE28',{}).get('identity',{})
    roles = {}
    for role, b in budgets.items():
        workers = b['process_groups']
        reserved = 900 if b['finalization_reserve_charged'] else 0
        if role == 'BASE28' and reserved:
            reserved = 1800  # frozen original PACK_CPU and PACK_WALL, see budget module
        finished = [s for s in b['sessions'] if s['kind'].endswith('SESSION_FINISHED')]
        starts = [s for s in b['sessions'] if s['kind'] == 'SESSION_STARTED']
        roles[role] = dict(charged_cpu_seconds=b['cpu_seconds'], charged_wall_seconds=b['wall_seconds'],
                           packaging_reserve_cpu_seconds=reserved, packaging_reserve_wall_seconds=(1200 if role == 'BASE28' and reserved else reserved), cpu_limit_seconds=b['limits']['cpu_seconds'],
                           wall_limit_seconds=b['limits']['wall_seconds'], workers=workers, sessions=b['sessions'],
                           session_wall_seconds=[end['epoch']-start['epoch'] for start,end in zip(starts,finished)],
                           other_charged_cpu_excluding_current_workers_and_pack=b['cpu_seconds']-reserved-sum(w['cpu'] for w in workers),
                           rss_peak_bytes=b['rss_peak_bytes'], storage_bytes=b['storage_bytes'],
                           runtime_sha256=fps[role]['identity_sha256'],
                           runtime_fields_different_to_Kaggle=[k for k in sorted(set(ref)|set(fps[role]['identity'])) if
                                                              ref.get(k)!=fps[role]['identity'].get(k)])
    audit = meter['amendment']
    cpu_charged = sum(x['cpu_seconds'] for x in budgets.values())
    wall_branch = max((b['wall_seconds'] for r,b in budgets.items() if r!='BASE28'), default=0)
    wall_charged = budgets.get('BASE28',{}).get('wall_seconds',0)+wall_branch
    complete = len(budgets)==4
    resource = dict(complete=complete, roles=roles, charged_execution_cpu_seconds=cpu_charged,
                    charged_execution_critical_path_wall_seconds=wall_charged,
                    amended_total_cpu_seconds=cpu_charged+audit['audit_cpu_seconds'] if complete else None,
                    amended_total_wall_seconds=wall_charged+audit['audit_wall_seconds'] if complete else None,
                    cpu_limit_seconds=audit['cpu_hours']*3600, wall_limit_seconds=audit['wall_hours']*3600,
                    audit_reserve_cpu_seconds=audit['audit_cpu_seconds'], audit_reserve_wall_seconds=audit['audit_wall_seconds'],
                    offline_audit_cpu_seconds=inventory['offline_audit_cpu_seconds'], offline_audit_wall_seconds=inventory['offline_audit_wall_seconds'],
                    offline_statistics_cpu_seconds=stat_cpu, offline_statistics_wall_seconds=stat_wall,
                    projected_cpu_hours=18.7168, projected_wall_hours=4.6792,
                    base_incomplete_at_split=[t for t in inventory['base_started'] if t not in inventory['base_completed']],
                    timings_scope='ENV_RESULT.seconds is run_env wall for the completing invocation, excluding store generation and the later verify_complete. It includes selector/world/oracle work, evaluation, ledger and I/O.',
                    spawn_scope='Cumulative charge includes prior split session. The last session process-group list overwrites the first session list. Exact spawn-only CPU or separate model / evaluator / journal / I/O CPU is unavailable.',
                    family_driver_wall_seconds={f:describe([e['driver_seconds'] for e in inventory['environments'] if e['family']==f and e['status']=='VALID']) for f in ('W1','W2')})
    if complete:
        first_kaggle, last_kaggle = roles['KAGGLE']['session_wall_seconds']
        residual = roles['KAGGLE']['other_charged_cpu_excluding_current_workers_and_pack']
        resource['kaggle_spawn_history'] = dict(first_split_session_meter_wall_seconds=first_kaggle,
            last_split_session_meter_wall_seconds=last_kaggle,
            failed_environments=[r['env_tag'] for r in inventory['environments'] if r.get('failure_records')],
            cpu_mixed_residual_seconds=residual, failed_spawn_cpu_seconds=None,
            prior_session_pack_reserve_seconds_inferred_from_frozen_finally=900,
            estimate_scope='Final charged CPU minus last-session worker groups and final 900-second pack charge. Includes first session (including its pack charge), supervisor and input checks. Upper bound on first-session CPU before decomposing charges.')
        resource.update(cpu_within_limit=resource['amended_total_cpu_seconds']<=resource['cpu_limit_seconds'],
                        wall_within_limit=resource['amended_total_wall_seconds']<=resource['wall_limit_seconds'],
                        execution_cpu_ratio_to_projection=cpu_charged/3600/18.7168,
                        audit_usage_definition='Audit/statistics subprocess timings, excluding Drive acquisition, report authoring and publication.')
    for role, v in roles.items():
        rows = [e for e in inventory['environments'] if e['archive_role']==role and e['status']=='VALID']
        v['charged_cpu_seconds_per_completed_environment']=v['charged_cpu_seconds']/len(rows) if rows else None
        v['driver_wall_seconds_by_family']={f:describe([e['driver_seconds'] for e in rows if e['family']==f]) for f in ('W1','W2')}
    return resource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scratch', type=Path, help='private directory created by audit_mixed.py')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cpu, wall = time.process_time(), time.monotonic()
    integrity = read(args.output/(PREFIX+'INTEGRITY.json'))
    pkg = args.scratch/'package'/PACKAGE.removesuffix('.zip')
    load_frozen(pkg.resolve())
    import numpy
    import scipy
    import srpd_common  # Configures dependency paths for the frozen Rademacher diagnostic.
    import srpd_stats as stats
    need_sha = integrity['sources']['stats_sha256']
    if sha_file(Path(stats.__file__)) != need_sha or integrity['sources']['registered_files_digest'] != DIGEST:
        raise SystemExit('frozen statistics identity mismatch')
    rows = [r for r in integrity['environments'] if r['status']=='VALID']
    envs = []
    for r in rows:
        ck = args.scratch/'validated'/(r['env_tag']+'.json')
        if sha_file(ck) != r['checkpoint_sha256']:
            raise SystemExit('audited checkpoint copy differs')
        envs.append(read(ck)['body'])
    result = stats.analyse(envs, integrity_ok=integrity['status']=='PASS', expected={'W1':32,'W2':32}, binding='AMD1')
    result['analysis_runtime'] = dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
                                      frozen_stats_sha256=need_sha)
    if 'PD_H123' in result:
        result['AMD1_BINDING_CLASSIFICATION']=result['classification']
        h123, legacy = result['PD_H123'], result['PD_H4_GR04']
        result['GR04_LEGACY_CLASSIFICATION']=stats.classify(h123,legacy,True)
        result['GR04_UPDATE_VALUE_CLAIM']=stats.update_value_claim(h123,legacy,result['SHAM_USEFUL_ACCEPT_AUX'])
        result['AMD1_GR04_DIFFERENCES']={k:dict(binding=s['state'], legacy=legacy['sub'][k]['state'],
             contributing_envs=s['contributing_envs']) for k,s in result['PD_H4_AMD1']['sub'].items() if s['state']!=legacy['sub'][k]['state']}
        for h in h123.values():
            h['n_environments'] = {'W1':32,'W2':32}
            h['missing'] = []
            for direction in ('support', 'refute'):
                b = h[direction]
                b['t_observed'] = b['mean']/b['se'] if b['se'] else None
        for h4 in (result['PD_H4_AMD1'], legacy):
            for key, sub in h4['sub'].items():
                num = sum(.5 * n / 32 for n in sub['a_total'].values())
                den = sum(.5 * n / 32 for n in sub['n_total'].values())
                by_family = {f: numpy.array([v[key][0] - sub['R0']*v[key][1] for v in h4['per_env'].values()
                                              if v['family'] == f]) for f in ('W1','W2')}
                mean, se, df = stats.family_stat(by_family)
                sub.update(family_balanced_numerator=num, family_balanced_denominator=den,
                           linearized_mean=mean, linearized_se=se, linearized_df=df,
                           t_observed=mean/se if se else None)
    result['auxiliary_descriptive'] = auxiliary_partitions(envs, stats)
    write(args.output/(PREFIX+'ANALYSIS.json'), portable(result))
    risks = {e['env_tag']:stats.env_risks(e) for e in envs}
    diag = {e['env_tag']:env_diagnostics(e,stats) for e in envs}
    by_role = {r['env_tag']:r['archive_role'] for r in rows}
    kaggle = [e for e in envs if by_role[e['env_tag']] in ('BASE28','KAGGLE')]
    w2_kaggle = [e for e in kaggle if e['family']=='W2']
    c1 = [e for e in envs if by_role[e['env_tag']]=='COLAB1']
    c2 = [e for e in envs if by_role[e['env_tag']]=='COLAB2']
    groups = {'ALL':envs, 'W1_KAGGLE':[e for e in kaggle if e['family']=='W1'], 'W2_ALL':[e for e in envs if e['family']=='W2'],
              'W2_KAGGLE':w2_kaggle, 'W2_COLAB1':c1, 'W2_COLAB2':c2, 'W2_COLAB_COMBINED':c1+c2, 'KAGGLE_COMBINED':kaggle}
    sensitivity = dict(scope='Post-hoc descriptive environment-level analysis; cohorts were assigned deterministically and not randomized. Runtime results are neither causal comparisons nor equivalence tests.',
                       descriptive_ci='Unadjusted paired environment-level t intervals within groups, and unadjusted Welch t intervals between W2 group contrasts.',
                       groups={name:summarize(group,risks,diag,stats) for name,group in groups.items()},
                       w2_runtime_difference_in_paired_contrasts={'COLAB1_minus_KAGGLE':w2_difference(c1,w2_kaggle,risks),
                         'COLAB2_minus_KAGGLE':w2_difference(c2,w2_kaggle,risks), 'ALL_COLAB_minus_KAGGLE':w2_difference(c1+c2,w2_kaggle,risks),
                         'COLAB2_minus_COLAB1':w2_difference(c2,c1,risks)}, per_env=diag)
    if {f:sum(e['family']==f for e in kaggle) for f in ('W1','W2')}=={'W1':32,'W2':16}:
        s = stats.analyse(kaggle, expected={'W1':32,'W2':16}, binding='AMD1')
        sensitivity['kaggle_subset_frozen_rules_exploratory']={k:s[k] for k in ('PD_H123','PD_H4_AMD1','PD_H4_GR04','classification','UPDATE_VALUE_CLAIM')}
    write(args.output/(PREFIX+'RUNTIME_SENSITIVITY.json'), portable(sensitivity))
    write(args.output/(PREFIX+'RESOURCE_ACCOUNTING.json'), portable(resources(read(args.scratch/'controls.json'),integrity,
                                                           time.process_time()-cpu,time.monotonic()-wall)))


if __name__ == '__main__':
    main()
