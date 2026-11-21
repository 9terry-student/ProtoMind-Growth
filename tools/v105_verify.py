"""Independent cryptographic & physical replay verification for ProtoMind v0.10.5 (Studies A & B)."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, file_hash, suite
from track_b_v101.worlds import BlindWorld, BlindWorldSpec
from tools.v105_experiment import V105_CONDITIONS, BUDGET_CONFIGS


def verify(directory, budget_name='100pct_2304', confirmation=False, seed_slice=None,
           freeze_file='docs/v105_confirmation_freeze.json',
           seed_file='docs/v105_confirmation_seeds.json'):
    torch.set_num_threads(1)
    cfg = BUDGET_CONFIGS[budget_name]
    directory = Path(directory).resolve()
    rows = [json.loads(p.read_text()) for p in sorted((directory / 'runs').glob('*.json'))]
    assert len(rows) > 0, 'no run json files found'
    seeds = sorted({r['lock']['seed'] for r in rows})
    present_conds = sorted({r['lock']['condition'] for r in rows})

    if confirmation:
        f = json.loads((ROOT / freeze_file).read_text())
        sd = json.loads((ROOT / seed_file).read_text())
        assert f['code_sha256'] == code_digest() == sd['frozen_code_sha256'], 'code digest mismatch'
        assert sd['freeze_sha256'] == file_hash(ROOT / freeze_file), 'freeze hash mismatch'
        for name, digest in f['files'].items():
            assert file_hash(ROOT / name) == digest, f'file modified after freeze: {name}'
        expected_seeds = sd['seeds'][:seed_slice] if seed_slice is not None else sd['seeds']
        assert sorted(expected_seeds) == seeds, 'confirmation seed set mismatch'
        assert len(rows) == len(seeds) * len(V105_CONDITIONS), f'expected {len(seeds) * len(V105_CONDITIONS)} runs'

    ckpt_hashes = {}
    checkpoints = 0
    for p in sorted((directory / 'checkpoints').glob('*.pt')):
        digest = file_hash(p)
        assert digest == json.loads(p.with_suffix('.sha256.json').read_text())['sha256'], f'ckpt hash mismatch: {p.name}'
        ckpt_hashes[p.relative_to(ROOT).as_posix()] = digest
        checkpoints += 1

    replayed_plans = 0
    for r in rows:
        assert r['done'] == cfg['total']
        assert r['budget']['real_transitions'] == cfg['total'] * 16
        assert r['budget']['train_rows'] == cfg['total'] * 8 * 32
        cond = r['lock']['condition']
        if cond in ('mscep_no_self_pump', 'mscep_nsp_no_chain'):
            assert r['excitation_audit']['self_transitions'] == 0, f'non-self policy emitted self-transitions: {cond}'
        seed = r['lock']['seed']
        for e in r['events']:
            assert set(e.get('fit_ids', [])).isdisjoint(e.get('hold_ids', [])), 'fit/hold overlap'
        for ev in r['evaluations']:
            for records in [ev.get('plans', [])] + list(ev.get('negative_controls', {}).values()):
                for rec in records:
                    env = BlindWorld('ABC', rec['reset_seed'], BlindWorldSpec(seed), disable=rec['disabled'])
                    env.reset()
                    env.obs = np.array(rec['start'][:6], dtype=np.float32)
                    for a, actual in zip(rec['actions'], rec['outcomes']):
                        np.testing.assert_array_equal(env.step(a), np.asarray(actual, dtype=np.float32))
                    assert rec['success'] == (abs(env.obs[rec['axis']] - rec['goal']) <= 0.12)
                    if rec['eligible']:
                        assert all(x > 0.16 for x in rec['cf_best'].values()) and rec['oracle_best'] <= 0.12
                    if rec['tag'] == 'unreachable':
                        assert not rec['success']
                    replayed_plans += 1

    for seed in seeds:
        by_c = {r['lock']['condition']: r for r in rows if r['lock']['seed'] == seed}
        ref = by_c.get('mscep_nsp_no_chain', next(iter(by_c.values())))
        saved = next(e for e in ref['evaluations'] if e['at'] == cfg['zero_shot'])['plans']
        for fresh, old in zip(suite(seed), saved):
            assert fresh['eligible'] == old['eligible'] and fresh['cf_best'] == old['cf_best'] and fresh['goal'] == old['goal']

    result = dict(
        verified=True,
        version='v0.10.5-minimal-ce',
        budget_name=budget_name,
        code_sha256=code_digest(),
        confirmation=bool(confirmation),
        runs=len(rows),
        conditions=present_conds,
        environment_units=len(seeds),
        checkpoints=checkpoints,
        replayed_plans=replayed_plans,
        fit_hold_disjoint=True,
        zero_self_transitions_verified=True,
        oracle_eligibility_recomputed=True,
        verification_scope_note='Verifies software/cryptographic/physical execution integrity only; does not establish statistical generalization or non-inferiority.',
        checkpoint_hashes=ckpt_hashes,
    )
    write_json(directory / 'integrity.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'checkpoint_hashes'}))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('directory', type=Path)
    p.add_argument('--budget', choices=list(BUDGET_CONFIGS.keys()), default='100pct_2304')
    p.add_argument('--confirmation', action='store_true')
    p.add_argument('--seed-slice', type=int, default=None)
    p.add_argument('--freeze-file', default='docs/v105_confirmation_freeze.json')
    p.add_argument('--seed-file', default='docs/v105_confirmation_seeds.json')
    a = p.parse_args()
    verify(a.directory, a.budget, a.confirmation, a.seed_slice, a.freeze_file, a.seed_file)
