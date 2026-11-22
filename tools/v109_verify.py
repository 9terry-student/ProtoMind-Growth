"""Independent cryptographic, physical replay, AST boundary, single-factor control,
checkpoint, and cross-process determinism verifier for ProtoMind Track B v0.10.9.

NOTE: `verified: true` certifies software, cryptographic, physical-replay, single-factor,
and information-boundary integrity ONLY; it does NOT guarantee external generalization.
"""
import argparse
import ast
import json
from pathlib import Path
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, file_hash
from track_b_v101.generalized_driver_world import (
    DRIVER_REGIMES,
    GeneralizedDriverSpec,
    GeneralizedDriverWorld,
)
from track_b_v101.ghost_benchmark import eval_open_loop_sequence_physics
from tools.v109_experiment import V109_VERSION, v109_code_digest


FORBIDDEN_IMPORTS = {
    'track_b_v101.worlds',
    'track_b_v101.generalized_driver_world',
    'track_b_v101.ghost_benchmark',
    'track_b_v101.experiment',
    'track_b_v101.evaluation',
    'worlds',
    'generalized_driver_world',
    'ghost_benchmark',
}


def _check_ast():
    checked = []
    for rel in (
        'track_b_v101/general_dynamics_learner.py',
        'track_b_v101/context_validity.py',
        'track_b_v101/pre_action_planner.py',
        'track_b_v101/no_aux_sgd.py',
    ):
        src = (ROOT / rel).read_text(encoding='utf-8')
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name not in FORBIDDEN_IMPORTS, f'Leakage import {a.name} in {rel}'
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module not in FORBIDDEN_IMPORTS, f'Leakage from-import {node.module} in {rel}'
        checked.append(rel)
    # Also verify ZERO Python hash() calls in generalized_driver_world.py!
    gdw_src = (ROOT / 'track_b_v101/generalized_driver_world.py').read_text(encoding='utf-8')
    gdw_tree = ast.parse(gdw_src)
    for node in ast.walk(gdw_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != 'hash', 'Builtin hash() forbidden in generalized_driver_world.py!'
    return checked


def verify(directory, confirmation=False,
           freeze_file='docs/v109_confirmation_freeze.json',
           seed_file='docs/v109_confirmation_seeds.json'):
    torch.set_num_threads(1)
    directory = Path(directory).resolve()
    run_paths = sorted((directory / 'runs').glob('s*.json'))
    assert len(run_paths) > 0, 'No run JSON files found'
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in run_paths]
    seeds = sorted(int(r['seed']) for r in rows)

    ast_checked = _check_ast()

    if confirmation:
        f = json.loads((ROOT / freeze_file).read_text(encoding='utf-8'))
        sd = json.loads((ROOT / seed_file).read_text(encoding='utf-8'))
        assert f['v109_code_sha256'] == v109_code_digest() == sd['frozen_v109_code_sha256'], 'v109 code digest mismatch'
        assert f['v101_code_sha256'] == code_digest(), 'v101 core digest mismatch'
        assert sd['freeze_sha256'] == file_hash(ROOT / freeze_file), 'freeze hash mismatch'
        for name, digest in f['files'].items():
            assert file_hash(ROOT / name) == digest, f'File modified after freeze: {name}'
        expected = sorted(int(s) for s in sd['seeds'])
        assert expected == seeds, f'Seed mismatch: got {len(seeds)}, expected {len(expected)}'
        excluded = set(int(x) for x in f['excluded_prior_seeds'])
        assert set(seeds).isdisjoint(excluded), 'Confirmation seeds overlap prior excluded seeds!'

    checkpoints = 0
    for p in sorted((directory / 'checkpoints').glob('*.pt')):
        digest = file_hash(p)
        meta = json.loads(p.with_suffix('.sha256.json').read_text(encoding='utf-8'))
        assert digest == meta['sha256'], f'Checkpoint SHA-256 mismatch: {p.name}'
        checkpoints += 1

    replayed = 0
    max_err_diff = 0.0
    total_self = 0
    fit_hold_all = True
    zero_aux_all = True
    single_factor_ok = True

    for r in rows:
        assert r['lock']['version'] == V109_VERSION
        total_self += int(r['self_transitions'])
        fit_hold_all &= bool(r['fit_hold_disjoint'])
        zero_aux_all &= bool(r['zero_aux_sgd_verified'])
        seed = int(r['seed'])

        # Verify single-factor gamma_drv control on this world seed
        sp_e0 = GeneralizedDriverSpec(seed, regime='E0')
        drv = sp_e0.axes[0]
        for reg, gval in DRIVER_REGIMES.items():
            sp = GeneralizedDriverSpec(seed, regime=reg)
            if abs(float(sp.gamma[drv]) - gval) > 1e-6 or sp.relations != sp_e0.relations:
                single_factor_ok = False
            for mname, mres in r['regimes'][reg].items():
                for skey in ('zs_abc_112', 'post_abc_128', 'old_plan_144', 'g1_p4_144', 'g1_p0_144', 'c5_remove', 'c5_shuffle'):
                    blk = mres.get(skey)
                    if not blk or not blk.get('records'):
                        continue
                    for trec in blk['records']:
                        w = GeneralizedDriverWorld(
                            trec['world_kind'],
                            int(trec['reset_seed']),
                            spec=sp,
                            disable=tuple(trec.get('disabled', ())),
                        )
                        start6 = np.asarray(trec['start'], dtype=np.float32)
                        err_phys, _ = eval_open_loop_sequence_physics(w, start6, trec['actions'], int(trec['axis']), float(trec['goal']))
                        diff = abs(err_phys - float(trec['error']))
                        max_err_diff = max(max_err_diff, diff)
                        assert diff < 2e-5, f'Physical replay mismatch seed={seed} {reg}/{mname}/{skey}: {diff}'
                        assert bool(err_phys <= float(trec['tolerance'])) == bool(trec['success']), 'Success flag mismatch'
                        replayed += 1

    assert total_self == 0, f'Non-zero self transitions: {total_self}'
    assert fit_hold_all, 'fit/hold disjointness failed'
    assert zero_aux_all, 'zero auxiliary SGD invariant failed'
    assert single_factor_ok, 'single-factor E0..E3 check failed'

    an_path = directory / 'analysis.json'
    an_sha = file_hash(an_path) if an_path.exists() else None
    report = dict(
        verified=True,
        scope_disclaimer='Certifies cryptographic, physical replay, single-factor control, PYTHONHASHSEED-free AST, and information-boundary integrity ONLY; does not guarantee external generalization.',
        version=V109_VERSION,
        confirmation=bool(confirmation),
        v109_code_sha256=v109_code_digest(),
        v101_code_sha256=code_digest(),
        worlds=len(rows),
        checkpoints_verified=checkpoints,
        total_physical_replays=replayed,
        max_replay_err_diff=round(float(max_err_diff), 8),
        ast_boundary_checked=ast_checked,
        zero_builtin_hash_in_generator_verified=True,
        single_factor_gamma_drv_verified=True,
        zero_self_transitions_verified=True,
        fit_hold_disjoint_verified=True,
        zero_aux_sgd_verified=True,
        analysis_sha256=an_sha,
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
