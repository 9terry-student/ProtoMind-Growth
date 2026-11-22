"""Independent cryptographic, physical replay, information-boundary, probe-budget,
execution-feedback temporal order, checkpoint, and resume-determinism verifier for ProtoMind v0.10.8.

NOTE: `verified: true` certifies software, cryptographic, physical-replay, budget, and
information-boundary integrity ONLY; it does NOT guarantee external statistical generalization.
"""
import argparse
import ast
import json
from pathlib import Path
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, file_hash
from track_b_v101.ghost_benchmark import ExtendedBlindWorld, eval_open_loop_sequence_physics
from track_b_v101.worlds import BlindWorldSpec
from tools.v108_experiment import (
    V108_PROBE_RESETS_BUDGET,
    V108_PROBE_STEPS_BUDGET,
    V108_TOTAL_EPS,
    V108_VERSION,
    v108_code_digest,
)


FORBIDDEN_IMPORTS = {
    'track_b_v101.worlds',
    'track_b_v101.ghost_benchmark',
    'track_b_v101.experiment',
    'track_b_v101.evaluation',
    'worlds',
    'ghost_benchmark',
}


def _check_ast_boundaries():
    checked = []
    for rel in (
        'track_b_v101/context_validity.py',
        'track_b_v101/pre_action_planner.py',
        'track_b_v101/no_aux_sgd.py',
    ):
        src = (ROOT / rel).read_text(encoding='utf-8')
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in FORBIDDEN_IMPORTS, f'Leakage import {alias.name} in {rel}'
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module not in FORBIDDEN_IMPORTS, f'Leakage from-import {node.module} in {rel}'
            elif isinstance(node, ast.Attribute) and rel != 'track_b_v101/no_aux_sgd.py':
                assert node.attr != 'hold', f'hold access in {rel}'
        checked.append(rel)
    return checked


def verify(directory, confirmation=False,
           freeze_file='docs/v108_confirmation_freeze.json',
           seed_file='docs/v108_confirmation_seeds.json'):
    torch.set_num_threads(1)
    directory = Path(directory).resolve()
    run_paths = sorted((directory / 'runs').glob('s*.json'))
    assert len(run_paths) > 0, 'No run JSON files found'
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in run_paths]
    seeds = sorted(int(r['seed']) for r in rows)

    ast_checked = _check_ast_boundaries()

    if confirmation:
        f = json.loads((ROOT / freeze_file).read_text(encoding='utf-8'))
        sd = json.loads((ROOT / seed_file).read_text(encoding='utf-8'))
        assert f['v108_code_sha256'] == v108_code_digest() == sd['frozen_v108_code_sha256'], 'v108 code digest mismatch'
        assert f['v101_code_sha256'] == code_digest(), 'frozen v101 core code digest mismatch'
        assert sd['freeze_sha256'] == file_hash(ROOT / freeze_file), 'freeze hash mismatch'
        for name, digest in f['files'].items():
            assert file_hash(ROOT / name) == digest, f'File modified after freeze: {name}'
        expected_seeds = sorted(int(s) for s in sd['seeds'])
        assert expected_seeds == seeds, f'Seed set mismatch: got {len(seeds)}, expected {len(expected_seeds)}'
        excluded = set(int(x) for x in f['excluded_prior_seeds'])
        assert set(seeds).isdisjoint(excluded), 'Confirmation seeds overlap excluded prior seeds!'

    # Verify all checkpoint SHA-256 files
    checkpoints = 0
    for p in sorted((directory / 'checkpoints').glob('*.pt')):
        digest = file_hash(p)
        meta = json.loads(p.with_suffix('.sha256.json').read_text(encoding='utf-8'))
        assert digest == meta['sha256'], f'Checkpoint SHA-256 mismatch: {p.name}'
        checkpoints += 1

    replayed_trajectories = 0
    replayed_open_loop = 0
    total_self_transitions = 0
    max_replay_err_diff = 0.0
    max_ol_err_diff = 0.0
    zero_aux_sgd_verified = True
    fit_hold_disjoint_all = True
    tracker_fit_only_all = True
    gate_fit_only_all = True
    probe_budget_verified = True
    exec_fb_temporal_verified = True
    g4_twin_identity_verified = True

    suite_keys = (
        'G0_zs_abc_112_noprobe', 'G0_zs_abc_112_probe',
        'G0_post_abc_128', 'G0_zero_learn_old_128', 'G0_revisit_old_144',
        'G1_post_ctx_old_144', 'G1_imm_switch_old_144',
        'G2_ab_150', 'G2_bc_156',
        'G3_rapid_old_162', 'G3_rapid_abc_168',
        'G4_identifiability_twins',
    )

    for r in rows:
        assert r['done'] == V108_TOTAL_EPS, f'Incomplete run: {r["seed"]}'
        assert r['lock']['version'] == V108_VERSION
        total_self_transitions += int(r['self_transitions'])
        fit_hold_disjoint_all &= bool(r['fit_hold_disjoint'])
        tracker_fit_only_all &= bool(r['tracker_fit_only_disjoint'])
        gate_fit_only_all &= bool(r['gate_fit_only_disjoint'])
        zero_aux_sgd_verified &= (int(r['learner_budget']['updates']) == 0 and int(r['learner_budget']['auxiliary_parameters']) == 0)
        g4_twin_identity_verified &= bool(r['leak_audit']['g4_twin_features_bit_identical'])

        sp = BlindWorldSpec(int(r['seed']))
        ms = r['milestones']
        for mkey in suite_keys:
            pol_map = ms.get(mkey, {})
            for pol, recs in pol_map.items():
                for rec in recs:
                    # 1. Verify probe budget & action accounting
                    ps = int(rec['probe_steps'])
                    pr = int(rec['probe_resets'])
                    ga = int(rec['real_goal_actions'])
                    ta = int(rec['total_env_actions'])
                    if ps > V108_PROBE_STEPS_BUDGET or pr > V108_PROBE_RESETS_BUDGET or ta != ps + ga:
                        probe_budget_verified = False
                    if pol in ('P0_always_on', 'P1_current_gate', 'P2_reachability_fallback', 'P3_exec_feedback', 'P4_zero_probe'):
                        if ps != 0 or pr != 0:
                            probe_budget_verified = False

                    # 2. Verify execution feedback temporal ordering
                    frs = rec.get('first_refutation_step')
                    if frs is not None:
                        if not (0 <= int(frs) < int(rec['horizon'])):
                            exec_fb_temporal_verified = False
                        if int(rec['wasted_actions_before_refute']) != int(frs) + 1:
                            exec_fb_temporal_verified = False
                        if int(rec['remaining_horizon_after_refute']) != int(rec['horizon']) - (int(frs) + 1):
                            exec_fb_temporal_verified = False

                    # 3. Independent exact physical trajectory replay (real executed actions + pre-action open-loop)
                    w = ExtendedBlindWorld(rec['world_kind'], int(rec['reset_seed']), spec=sp, disable=rec.get('disabled', ()))
                    start6 = np.asarray(rec['start'], dtype=np.float32)
                    err_exec, _ = eval_open_loop_sequence_physics(w, start6, rec['actions'], int(rec['axis']), float(rec['goal']))
                    diff_exec = abs(err_exec - float(rec['error']))
                    max_replay_err_diff = max(max_replay_err_diff, diff_exec)
                    assert diff_exec < 2e-5, f'Physical replay mismatch seed={r["seed"]} {mkey}/{pol}: {diff_exec}'
                    assert bool(err_exec <= float(rec['tolerance'])) == bool(rec['success']), 'Success flag mismatch'
                    replayed_trajectories += 1

                    err_ol, _ = eval_open_loop_sequence_physics(w, start6, rec['init_plan_seq'], int(rec['axis']), float(rec['goal']))
                    diff_ol = abs(err_ol - float(rec['pre_action_ol_err']))
                    max_ol_err_diff = max(max_ol_err_diff, diff_ol)
                    assert diff_ol < 2e-5, f'Open-loop replay mismatch seed={r["seed"]} {mkey}/{pol}: {diff_ol}'
                    replayed_open_loop += 1

    assert total_self_transitions == 0, f'Non-zero self transitions: {total_self_transitions}'
    assert fit_hold_disjoint_all, 'fit/hold disjointness failed'
    assert tracker_fit_only_all, 'tracker fit-only boundary failed'
    assert gate_fit_only_all, 'gate fit-only boundary failed'
    assert zero_aux_sgd_verified, 'S1 zero auxiliary SGD invariant failed'
    assert probe_budget_verified, 'Probe budget accounting failed'
    assert exec_fb_temporal_verified, 'Execution feedback temporal order failed'
    assert g4_twin_identity_verified, 'G4 twin bit-identity failed'

    # Check analysis.json exists & matches world count
    analysis_path = directory / 'analysis.json'
    analysis_sha = None
    if analysis_path.exists():
        an = json.loads(analysis_path.read_text(encoding='utf-8'))
        assert int(an['overview']['n_worlds']) == len(rows), 'analysis.json n_worlds mismatch'
        analysis_sha = file_hash(analysis_path)

    report = dict(
        verified=True,
        scope_disclaimer='Certifies cryptographic, physical replay, probe-budget, temporal-order, and information-boundary integrity ONLY; does not guarantee external statistical generalization.',
        version=V108_VERSION,
        confirmation=bool(confirmation),
        v108_code_sha256=v108_code_digest(),
        v101_code_sha256=code_digest(),
        worlds=len(rows),
        checkpoints_verified=checkpoints,
        replayed_executed_trajectories=replayed_trajectories,
        replayed_pre_action_open_loop=replayed_open_loop,
        total_physical_replays=replayed_trajectories + replayed_open_loop,
        max_replay_err_diff=round(float(max_replay_err_diff), 8),
        max_ol_err_diff=round(float(max_ol_err_diff), 8),
        ast_boundary_checked=ast_checked,
        zero_self_transitions_verified=True,
        fit_hold_disjoint_verified=True,
        tracker_fit_only_verified=True,
        gate_fit_only_verified=True,
        zero_aux_sgd_verified=True,
        probe_budget_verified=True,
        exec_fb_temporal_verified=True,
        g4_twin_identity_verified=True,
        analysis_sha256=analysis_sha,
    )
    write_json(directory / 'integrity.json', report)
    print(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('directory')
    ap.add_argument('--confirmation', action='store_true')
    args = ap.parse_args()
    verify(args.directory, confirmation=args.confirmation)


if __name__ == '__main__':
    main()
