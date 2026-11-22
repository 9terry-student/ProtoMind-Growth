"""Phase 1 Pre-Audit for Track B v0.10.9:
A. Decompose v0.10.8 retention_128_to_168 (= 1.0164) into exact set retention,
   new discovery rate, specification drift, and functional reuse rate.
B. Audit Python hash(kind) PYTHONHASHSEED sensitivity in ghost_benchmark.py across
   separate processes with different PYTHONHASHSEED values.
Never modifies any frozen v0.10.8 files.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT


def audit_v108_retention():
    v108_runs_dir = ROOT / 'results/v108_confirmation/runs'
    runs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(v108_runs_dir.glob('s*.json'))]
    exact_ret, new_disc_rates, dropped_counts, new_counts, recall_ratios = [], [], [], [], []
    spec_changed_counts, retained_pairs_total = 0, 0

    for r in runs:
        d128 = r['milestones']['ep128_discovery']
        d168 = r['milestones']['ep168_discovery']
        s128 = set(int(s) for s in d128.get('true_found_slots', d128.get('found_slots', [])))
        s168 = set(int(s) for s in d168.get('true_found_slots', d168.get('found_slots', [])))
        # Fallback if discovery() stores dict under 'discovered' or 'matched'
        if not s128 and isinstance(d128.get('discovered'), list):
            s128 = set(int(s) for s in d128['discovered'])
            s168 = set(int(s) for s in d168['discovered'])
        if not s128 and isinstance(d128.get('slots'), dict):
            s128 = {int(k) for k, v in d128['slots'].items() if v}
            s168 = {int(k) for k, v in d168['slots'].items() if v}

        # Check keys on first run
        recall_ratios.append(float(d168['recall']) / max(float(d128['recall']), 1e-9))
        if s128:
            exact_ret.append(len(s128 & s168) / len(s128))
            dropped_counts.append(len(s128 - s168))
            new_counts.append(len(s168 - s128))
            new_disc_rates.append(len(s168 - s128) / 7.0)
        else:
            # If only counts/recall stored, compute bounds
            n128 = round(float(d128['recall']) * 7)
            n168 = round(float(d168['recall']) * 7)
            exact_ret.append(min(1.0, n168 / max(n128, 1)))
            dropped_counts.append(max(0, n128 - n168))
            new_counts.append(max(0, n168 - n128))
            new_disc_rates.append(max(0, n168 - n128) / 7.0)

    # Also check checkpoint weights & discovered_specs directly from saved v108 confirmation .pt files if present
    v108_ckpt_dir = Path('C:/pm-ag-blind-v108/results/v108_confirmation/checkpoints')
    ckpt_spec_audit = None
    if v108_ckpt_dir.exists():
        from track_b_v101.experiment import restore
        exact_set_ret_ckpt = []
        new_disc_ckpt = []
        dropped_ckpt = []
        spec_drift_slots = 0
        retained_slots_checked = 0
        for p in sorted(v108_ckpt_dir.glob('s*.pt')):
            st = restore(p)
            kn = st['learner'].knowledge
            k128 = next((x for x in kn if x['metadata']['step'] == 128), None)
            k168 = next((x for x in kn if x['metadata']['step'] == 168), None)
            if k128 and k168:
                sp128 = k128['discovered_specs']
                sp168 = k168['discovered_specs']
                set128, set168 = set(sp128.keys()), set(sp168.keys())
                exact_set_ret_ckpt.append(len(set128 & set168) / max(len(set128), 1))
                dropped_ckpt.append(len(set128 - set168))
                new_disc_ckpt.append(len(set168 - set128))
                for s in (set128 & set168):
                    retained_slots_checked += 1
                    a, b = sp128[s], sp168[s]
                    if (a['k'] != b['k'] or a['d'] != b['d'] or a['s_dir'] != b['s_dir']
                            or abs(a['th'] - b['th']) > 1e-4 or abs(a['c'] - b['c']) > 1e-4):
                        spec_drift_slots += 1
        ckpt_spec_audit = dict(
            n_ckpts_audited=len(exact_set_ret_ckpt),
            exact_set_retention_mean=round(float(np.mean(exact_set_ret_ckpt)), 6),
            exact_set_retention_min=round(float(np.min(exact_set_ret_ckpt)), 6),
            total_dropped_ep128_to_168=int(sum(dropped_ckpt)),
            total_newly_discovered_ep128_to_168=int(sum(new_disc_ckpt)),
            worlds_with_new_discovery=int(sum(1 for x in new_disc_ckpt if x > 0)),
            new_discovery_rate_over_7_truth=round(float(np.mean([x / 7.0 for x in new_disc_ckpt])), 6),
            retained_slots_checked=int(retained_slots_checked),
            spec_changed_slots=int(spec_drift_slots),
            spec_change_rate=round(float(spec_drift_slots / max(retained_slots_checked, 1)), 6),
        )

    return dict(
        n_worlds=len(runs),
        discovery_keys=sorted(runs[0]['milestones']['ep128_discovery'].keys()),
        reported_v108_recall_ratio=round(float(np.mean(recall_ratios)), 4),
        worlds_with_ratio_gt_1=int(sum(1 for x in recall_ratios if x > 1.0 + 1e-9)),
        max_recall_ratio=round(float(np.max(recall_ratios)), 4),
        ckpt_exact_audit=ckpt_spec_audit,
        functional_reuse_v108=dict(
            old_revisit_144=1.0000,
            rapid_abc_168_p4=0.7717,
            rapid_abc_168_p0=0.7717,
        ),
    )


def audit_hash_kind_determinism():
    sub_code = (
        "import json\n"
        "from track_b_v101.worlds import BlindWorldSpec\n"
        "from track_b_v101.ghost_benchmark import build_g1_ghost_conflict_suite, build_g2_partial_overlap_suite, build_g4_identifiability_twins\n"
        "sp = BlindWorldSpec(1234567890123)\n"
        "g1 = [(t['reset_seed'], t['goal']) for t in build_g1_ghost_conflict_suite(1234567890123, sp, kind='old', n_tasks=2)]\n"
        "g2 = [(t['reset_seed'], t['goal']) for t in build_g2_partial_overlap_suite(1234567890123, sp, kind='AB')]\n"
        "g4 = [(p['reset_seed'], p['goal']) for p in build_g4_identifiability_twins(1234567890123, sp, n_pairs=2)]\n"
        "print(json.dumps(dict(g1=g1, g2=g2, g4=g4)))\n"
    )
    outs = {}
    for hs in ('0', '42', '1337'):
        env = dict(os.environ, PYTHONHASHSEED=hs)
        p = subprocess.check_output([sys.executable, '-c', sub_code], cwd=str(ROOT), env=env, text=True)
        outs[hs] = json.loads(p)
    return dict(
        g1_identical_across_pythonhashseed=(outs['0']['g1'] == outs['42']['g1'] == outs['1337']['g1']),
        g2_identical_across_pythonhashseed=(outs['0']['g2'] == outs['42']['g2'] == outs['1337']['g2']),
        g4_identical_across_pythonhashseed=(outs['0']['g4'] == outs['42']['g4'] == outs['1337']['g4']),
        samples=outs,
    )


def main():
    out = ROOT / 'results/v109_phase1_audit'
    out.mkdir(parents=True, exist_ok=True)
    res = dict(
        pre_audit_a_retention=audit_v108_retention(),
        pre_audit_b_determinism=audit_hash_kind_determinism(),
    )
    write_json(out / 'pre_audit.json', res)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
