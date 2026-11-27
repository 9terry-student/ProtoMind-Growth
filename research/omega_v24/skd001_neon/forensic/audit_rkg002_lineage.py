"""Limited lineage & provenance audit of RKG-002 (read-only on RKG-002 artifacts)."""
import datetime
import hashlib
import json
import pathlib
import statistics

RKG002_ROOT = pathlib.Path(r'g:\내 드라이브\ProtoMind-Archive\omega_v23_rkg_followup_neon')
OUT_DIR = pathlib.Path(r'g:\내 드라이브\ProtoMind-Archive\omega_v24_skd_neon\forensic')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def iso(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts).isoformat(timespec='seconds')


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    audit = {
        'audit_time_local': datetime.datetime.now().isoformat(timespec='seconds'),
        'rkg002_root': str(RKG002_ROOT),
        'check_1_json_reuse_and_sham_lineage': {},
        'check_2_monolithic_win_counts': {},
        'check_3_param_flops_experience_budget': {},
        'check_4_negative_nll_relative_metric_bug': {},
    }

    # --- Check 1: Source & Job JSON timestamps + embedded fields ---
    src_mtimes = {}
    for p in sorted((RKG002_ROOT / 'src').glob('*.py')):
        src_mtimes[p.name] = {
            'mtime': p.stat().st_mtime,
            'mtime_iso': iso(p.stat().st_mtime),
            'size': p.stat().st_size,
            'sha256': sha256_file(p),
        }

    jobs_dir = RKG002_ROOT / 'cpu_dev_results' / 'rkg002_dev1' / 'jobs'
    jfiles = sorted(jobs_dir.glob('*.json'))
    job_records = []
    for jf in jfiles:
        d = json.loads(jf.read_text(encoding='utf-8'))
        st = jf.stat()
        job_records.append({
            'file': jf.name,
            'mtime': st.st_mtime,
            'mtime_iso': iso(st.st_mtime),
            'exp_group': d.get('exp_group'),
            'arm': d.get('arm'),
            'family': d.get('family'),
            'root': d.get('root'),
            'engine_id': d.get('engine_id'),
            'has_source_hash': ('source_sha256' in d or 'core_sha256' in d),
            'data': d,
        })

    job_records_sorted = sorted(job_records, key=lambda r: r['mtime'])
    core_mt = src_mtimes['omega_v23_rpc_core.py']['mtime']
    int_mt = src_mtimes['rkg_interventions_v23_next.py']['mtime']
    runner_mt = src_mtimes['run_cpu_dev_rkg002.py']['mtime']
    mech_p = RKG002_ROOT / 'reports' / 'v23_rpc_mech_verification_cpu.json'
    mech_mt = mech_p.stat().st_mtime if mech_p.exists() else None
    sum_p = RKG002_ROOT / 'cpu_dev_results' / 'rkg002_dev1' / 'summary_rkg002_dev1.json'
    sum_mt = sum_p.stat().st_mtime if sum_p.exists() else None

    gaps = []
    for i in range(1, len(job_records_sorted)):
        dt = job_records_sorted[i]['mtime'] - job_records_sorted[i - 1]['mtime']
        if dt > 60.0:
            gaps.append({
                'gap_sec': round(dt, 2),
                'before_file': job_records_sorted[i - 1]['file'],
                'before_iso': job_records_sorted[i - 1]['mtime_iso'],
                'after_file': job_records_sorted[i]['file'],
                'after_iso': job_records_sorted[i]['mtime_iso'],
            })

    older_than_core = [r['file'] for r in job_records_sorted if r['mtime'] < core_mt]
    older_than_int = [r['file'] for r in job_records_sorted if r['mtime'] < int_mt]
    older_than_runner = [r['file'] for r in job_records_sorted if r['mtime'] < runner_mt]
    older_than_mech = [r['file'] for r in job_records_sorted if mech_mt and r['mtime'] < mech_mt]

    # Check Sham parity / fields inside ExpA jobs
    sham_check_rows = []
    for r in job_records:
        d = r['data']
        rkg = d.get('rkg_interventions')
        if rkg and isinstance(rkg, dict):
            modes = list(rkg.get('modes', {}).keys())
            sham_m = rkg.get('modes', {}).get('InfoDestroyed_Sham', {})
            sham_check_rows.append({
                'file': r['file'],
                'arm': r['arm'],
                'root': r['root'],
                'mtime_iso': r['mtime_iso'],
                'modes': modes,
                'sham_auc': sham_m.get('AUC_learn'),
                'sham_b0_diff_from_normal': rkg.get('b0_inference_diff_normal_vs_sham'),
                'restored_b0_to_b4_max_diff': rkg.get('restored_vs_blocked_b0_to_b4_max_diff'),
            })

    audit['check_1_json_reuse_and_sham_lineage'] = {
        'run_cpu_dev_rkg002_lines_151_152_checks_source_hash': False,
        'job_json_contains_source_hash': any(r['has_source_hash'] for r in job_records),
        'n_job_jsons': len(job_records),
        'src_mtimes': src_mtimes,
        'mech_verification_mtime_iso': iso(mech_mt) if mech_mt else None,
        'summary_mtime_iso': iso(sum_mt) if sum_mt else None,
        'earliest_job_json': {'file': job_records_sorted[0]['file'], 'mtime_iso': job_records_sorted[0]['mtime_iso']},
        'latest_job_json': {'file': job_records_sorted[-1]['file'], 'mtime_iso': job_records_sorted[-1]['mtime_iso']},
        'total_wall_span_sec': round(job_records_sorted[-1]['mtime'] - job_records_sorted[0]['mtime'], 2),
        'gaps_over_60s': gaps,
        'n_jobs_older_than_core_py': len(older_than_core),
        'n_jobs_older_than_interventions_py': len(older_than_int),
        'n_jobs_older_than_runner_py': len(older_than_runner),
        'n_jobs_older_than_mech_verify': len(older_than_mech),
        'older_than_core_sample': older_than_core[:10],
        'older_than_mech_sample': older_than_mech[:10],
        'n_rkg_probe_jobs': len(sham_check_rows),
        'sham_b0_max_diff_from_normal': max((x['sham_b0_diff_from_normal'] for x in sham_check_rows if x['sham_b0_diff_from_normal'] is not None), default=None),
        'lineage_verdict': (
            'MIXED_PROVENANCE_CONFIRMED' if (older_than_core or older_than_int)
            else ('ALL_JOBS_NEWER_THAN_FINAL_SRC_AND_MECH_VERIFY_BUT_NO_IN_FILE_SOURCE_HASH'
                  if not older_than_mech else 'ALL_JOBS_NEWER_THAN_SRC_SOME_OLDER_THAN_MECH')
        ),
    }

    # --- Check 2: Monolithic vs Legacy B3 & Unified RPC per-root win counts ---
    expa_by_arm_root = {}
    expc_by_arm_root = {}
    exp_groups_seen = sorted({str(r['exp_group']) for r in job_records})
    for r in job_records:
        d = r['data']
        exp = d.get('exp_group')
        arm = d.get('arm')
        root = int(d.get('root'))
        if exp == 'ExpA_RKG_Curriculum':
            rkg = d.get('rkg_interventions') or {}
            norm = rkg.get('modes', {}).get('Normal', {})
            auc = norm.get('AUC_learn')
            bal = (d.get('eval_end') or {}).get('eval_loss')
            params = d.get('params') or {}
            macs = d.get('macs') or {}
            expa_by_arm_root.setdefault(arm, {})[root] = {
                'auc_learn': auc,
                'balanced_end_loss': bal,
                'active_params': params.get('active_params') if isinstance(params, dict) else params,
                'total_params': params.get('total_params') if isinstance(params, dict) else None,
                'params_raw': params,
                'macs_raw': macs,
                'wall_sec': d.get('wall_seconds'),
            }
        elif exp and 'CoupledE3' in exp or d.get('family') == 'coupled_e3':
            ev_end = d.get('eval_end') or {}
            params = d.get('params') or {}
            expc_by_arm_root.setdefault(arm, {})[root] = {
                'end_loss': ev_end.get('eval_loss'),
                'active_params': params.get('active_params') if isinstance(params, dict) else params,
                'wall_sec': d.get('wall_seconds'),
            }

    roots = sorted(expa_by_arm_root.get('C0_Replay_Monolithic', {}).keys())
    c0_expa = expa_by_arm_root.get('C0_Replay_Monolithic', {})
    win_table = {}
    for arm, rmap in sorted(expa_by_arm_root.items()):
        if arm == 'C0_Replay_Monolithic':
            continue
        auc_wins = 0
        bal_wins = 0
        per_root = {}
        for rt in roots:
            c0_a = c0_expa[rt]['auc_learn']
            ar_a = rmap[rt]['auc_learn']
            c0_b = c0_expa[rt]['balanced_end_loss']
            ar_b = rmap[rt]['balanced_end_loss']
            w_auc = ar_a < c0_a
            w_bal = ar_b < c0_b
            auc_wins += int(w_auc)
            bal_wins += int(w_bal)
            per_root[rt] = {
                'arm_auc': ar_a, 'c0_auc': c0_a, 'diff_arm_minus_c0_auc': round(ar_a - c0_a, 6), 'arm_beats_c0_auc': w_auc,
                'arm_bal': ar_b, 'c0_bal': c0_b, 'diff_arm_minus_c0_bal': round(ar_b - c0_b, 6), 'arm_beats_c0_bal': w_bal,
            }
        win_table[arm] = {
            'auc_wins_vs_c0': f'{auc_wins}/{len(roots)}',
            'balanced_end_wins_vs_c0': f'{bal_wins}/{len(roots)}',
            'per_root': per_root,
        }

    # Also check ExpC wins vs C0
    expc_wins = {}
    c0_expc = expc_by_arm_root.get('C0_Replay_Monolithic', {})
    c_roots = sorted(c0_expc.keys())
    for arm, rmap in sorted(expc_by_arm_root.items()):
        if arm == 'C0_Replay_Monolithic':
            continue
        wins = sum(1 for rt in c_roots if rmap[rt]['end_loss'] < c0_expc[rt]['end_loss'])
        expc_wins[arm] = {
            'end_loss_wins_vs_c0': f'{wins}/{len(c_roots)}',
            'per_root': {
                rt: {
                    'arm_end': rmap[rt]['end_loss'],
                    'c0_end': c0_expc[rt]['end_loss'],
                    'diff': round(rmap[rt]['end_loss'] - c0_expc[rt]['end_loss'], 6),
                } for rt in c_roots
            },
        }

    audit['check_2_monolithic_win_counts'] = {
        'expa_vs_c0_monolithic': win_table,
        'expc_vs_c0_monolithic': expc_wins,
    }

    # --- Check 3: Active params vs Max param budget vs Wall time vs Experience ---
    summary_data = json.loads(sum_p.read_text(encoding='utf-8')) if sum_p.exists() else {}
    param_table = {}
    for arm, rmap in sorted(expa_by_arm_root.items()):
        aps = [v['active_params'] for v in rmap.values() if v['active_params'] is not None]
        wts = [v['wall_sec'] for v in rmap.values() if v['wall_sec'] is not None]
        param_table[arm] = {
            'mean_active_params_expa': round(statistics.mean(aps), 2) if aps else None,
            'per_root_active_params': {rt: v['active_params'] for rt, v in rmap.items()},
            'mean_wall_sec_expa': round(statistics.mean(wts), 2) if wts else None,
        }
    # Check what fields exist inside one ExpA job JSON for param/FLOPs/experience accounting
    sample_expa = next(r['data'] for r in job_records if r['exp_group'] == 'ExpA_RKG_Curriculum' and r['arm'] == 'M_Unified_RPC')
    sample_c0 = next(r['data'] for r in job_records if r['exp_group'] == 'ExpA_RKG_Curriculum' and r['arm'] == 'C0_Replay_Monolithic')
    audit['check_3_param_flops_experience_budget'] = {
        'exp_groups_seen': exp_groups_seen,
        'expa_param_and_wall_table': param_table,
        'sample_m_unified_params': sample_expa.get('params'),
        'sample_m_unified_macs': sample_expa.get('macs'),
        'sample_c0_params': sample_c0.get('params'),
        'sample_c0_macs': sample_c0.get('macs'),
        'summary_keys': list(summary_data.keys()),
        'explicit_train_flops_logged_in_rkg002': any('train_flop' in str(k).lower() for k in (sample_expa.get('macs') or {}).keys()),
        'explicit_eval_flops_logged_in_rkg002': any('eval_flop' in str(k).lower() for k in (sample_expa.get('macs') or {}).keys()),
        'note': (
            'RKG-002 matched upper-bound capacity (C0=18,452 vs M_upper=17,344), NOT realized active params '
            '(M_Unified_RPC averaged 11,071 active params in ExpA vs C0=18,452), and logged per-step forward MACs '
            'without separating cumulative training FLOPs, evaluation FLOPs, or active experience steps.'
        ),
    }

    # --- Check 4: Negative NLL relative improvement formula check ---
    rel_examples = {}
    for arm in ['M_Unified_RPC', 'A_Provisional_Only', 'L_Legacy_B3_RKOA', 'L_Legacy_C3_CKP_EBRD']:
        rows = sorted(
            [r['data'] for r in job_records if r['exp_group'] == 'ExpA_RKG_Curriculum' and r['arm'] == arm],
            key=lambda x: int(x['root'])
        )
        norm_vals = [d['rkg_interventions']['modes']['Normal']['AUC_learn'] for d in rows]
        blk_vals = [d['rkg_interventions']['modes']['Acq_Blocked']['AUC_learn'] for d in rows]
        shm_vals = [d['rkg_interventions']['modes']['InfoDestroyed_Sham']['AUC_learn'] for d in rows]
        mean_n = statistics.mean(norm_vals)
        mean_b = statistics.mean(blk_vals)
        mean_s = statistics.mean(shm_vals)
        # Buggy relative formula when baseline < 0: (baseline - normal) / baseline FLIPS SIGN!
        buggy_rel_vs_blk = (mean_b - mean_n) / mean_b if mean_b != 0 else None
        abs_paired_vs_blk = [b - n for b, n in zip(blk_vals, norm_vals)]  # positive = Normal better (lower NLL)
        abs_paired_vs_shm = [s - n for s, n in zip(shm_vals, norm_vals)]
        rel_examples[arm] = {
            'mean_normal_auc': round(mean_n, 6),
            'mean_blocked_auc': round(mean_b, 6),
            'mean_sham_auc': round(mean_s, 6),
            'abs_paired_gain_vs_blocked_mean': round(statistics.mean(abs_paired_vs_blk), 6),
            'abs_paired_gain_vs_sham_mean': round(statistics.mean(abs_paired_vs_shm), 6),
            'abs_paired_gain_vs_blocked_per_root': [round(x, 6) for x in abs_paired_vs_blk],
            'abs_paired_gain_vs_sham_per_root': [round(x, 6) for x in abs_paired_vs_shm],
            'buggy_signed_rel_if_divided_by_neg_baseline': round(buggy_rel_vs_blk, 6) if buggy_rel_vs_blk is not None else None,
        }
    audit['check_4_negative_nll_relative_metric_bug'] = {
        'explanation': (
            'Gaussian NLL = 0.5*(log(2*pi*sigma^2) + err^2/sigma^2) is unbounded below and becomes negative '
            'when sigma < 1/sqrt(2*pi). Therefore (baseline - normal)/baseline flips sign and explodes near 0, '
            'and even (baseline - normal)/|baseline| is shift-dependent (scale-invariant only in nats differences). '
            'Proper metric for Gaussian NLL is absolute paired difference Delta_NLL = NLL_control - NLL_normal (in nats, '
            'positive = Normal better) plus standardized paired effect size (Cohen dz) and dimensionless R^2 / MSE.'
        ),
        'arm_comparisons': rel_examples,
    }

    out_path = OUT_DIR / 'rkg002_lineage_audit.json'
    out_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Wrote {out_path}')
    print(json.dumps({
        'check1_verdict': audit['check_1_json_reuse_and_sham_lineage']['lineage_verdict'],
        'earliest_job': audit['check_1_json_reuse_and_sham_lineage']['earliest_job_json'],
        'latest_job': audit['check_1_json_reuse_and_sham_lineage']['latest_job_json'],
        'core_mtime': audit['check_1_json_reuse_and_sham_lineage']['src_mtimes']['omega_v23_rpc_core.py']['mtime_iso'],
        'int_mtime': audit['check_1_json_reuse_and_sham_lineage']['src_mtimes']['rkg_interventions_v23_next.py']['mtime_iso'],
        'mech_mtime': audit['check_1_json_reuse_and_sham_lineage']['mech_verification_mtime_iso'],
        'older_than_core': audit['check_1_json_reuse_and_sham_lineage']['n_jobs_older_than_core_py'],
        'older_than_int': audit['check_1_json_reuse_and_sham_lineage']['n_jobs_older_than_interventions_py'],
        'older_than_mech': audit['check_1_json_reuse_and_sham_lineage']['n_jobs_older_than_mech_verify'],
        'gaps': audit['check_1_json_reuse_and_sham_lineage']['gaps_over_60s'],
        'expa_wins_vs_c0': {k: (v['auc_wins_vs_c0'], v['balanced_end_wins_vs_c0']) for k, v in win_table.items()},
        'expc_wins_vs_c0': {k: v['end_loss_wins_vs_c0'] for k, v in expc_wins.items()},
        'active_params_expa': {k: v['mean_active_params_expa'] for k, v in param_table.items()},
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
