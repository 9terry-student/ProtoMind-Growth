"""Independent cryptographic, physical replay, and information-boundary verifier for ProtoMind v0.10.6."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, file_hash, suite
from track_b_v101.worlds import BlindWorld, BlindWorldSpec
from tools.v106_experiment import (
    V106_VERSION,
    STUDY_A_CONDITIONS,
    STUDY_B_ONPOL_CONDITIONS,
    STUDY_D2_CONDITIONS,
    MULTI_SWITCH_TOTAL,
)
from tools.v106_dev_studies import build_old_revisit_suite


def verify(directory, study, confirmation=False, seed_slice=None,
           freeze_file='docs/v106_confirmation_freeze.json',
           seed_file='docs/v106_confirmation_seeds.json'):
    torch.set_num_threads(1)
    directory = Path(directory).resolve()
    rows = [json.loads(p.read_text()) for p in sorted((directory / 'runs').glob('*.json'))]
    assert len(rows) > 0, 'no run json files found'
    seeds = sorted({r['lock']['seed'] for r in rows})
    present_conds = sorted({r['lock']['condition'] for r in rows})

    expected_conds = {
        'a_ctrl': STUDY_A_CONDITIONS,
        'b_onpolicy': STUDY_B_ONPOL_CONDITIONS,
        'd2': STUDY_D2_CONDITIONS,
    }[study]

    if confirmation:
        f = json.loads((ROOT / freeze_file).read_text())
        sd = json.loads((ROOT / seed_file).read_text())
        assert f['code_sha256'] == code_digest() == sd['frozen_code_sha256'], 'code digest mismatch'
        assert sd['freeze_sha256'] == file_hash(ROOT / freeze_file), 'freeze hash mismatch'
        for name, digest in f['files'].items():
            assert file_hash(ROOT / name) == digest, f'file modified after freeze: {name}'
        expected_seeds = sd['seeds'][:seed_slice] if seed_slice is not None else sd['seeds']
        assert sorted(expected_seeds) == seeds, 'confirmation seed set mismatch'
        assert len(rows) == len(seeds) * len(expected_conds), f'expected {len(seeds) * len(expected_conds)} runs, got {len(rows)}'

    ckpt_hashes = {}
    checkpoints = 0
    for p in sorted((directory / 'checkpoints').glob('*.pt')):
        digest = file_hash(p)
        assert digest == json.loads(p.with_suffix('.sha256.json').read_text())['sha256'], f'ckpt hash mismatch: {p.name}'
        ckpt_hashes[p.relative_to(ROOT).as_posix()] = digest
        checkpoints += 1

    replayed_abc_plans = 0
    replayed_old_plans = 0
    stream_hashes_by_seed = {}

    for r in rows:
        seed = r['lock']['seed']
        cond = r['lock']['condition']
        sp = BlindWorldSpec(seed)

        if study in ('a_ctrl', 'b_onpolicy'):
            assert r['done'] == MULTI_SWITCH_TOTAL
            assert r['budget']['real_transitions'] == MULTI_SWITCH_TOTAL * 16
            assert r['budget']['train_rows'] == MULTI_SWITCH_TOTAL * 8 * 32
            assert r['gate_fit_hold_disjoint'] is True, f'gate fit/hold violation: {cond} {seed}'
            assert len(r['gate_history_compact']) == MULTI_SWITCH_TOTAL, 'incomplete gate transition log'
            assert len(r['switch_trace']) >= 10, 'incomplete switch trace'
            if study == 'a_ctrl':
                assert r['stream_self_transitions'] == 0
                stream_hashes_by_seed.setdefault(seed, set()).add(r['experience_sha256'])
            else:
                assert r['self_transitions'] == 0
        else:
            exp_eps = 108 if cond == 'mscep_nsp_no_chain_75pct' else 144
            assert r['done'] == exp_eps
            assert r['budget']['real_transitions'] == exp_eps * 16
            assert r['budget']['train_rows'] == exp_eps * 8 * 32
            assert r['self_transitions'] == 0

        for e in r['events']:
            assert set(e.get('fit_ids', [])).isdisjoint(e.get('hold_ids', [])), 'learner fit/hold overlap'

        for ev in r['evaluations']:
            # Physical replay of ALL ABC plans (main + negative controls + Study C modes)
            abc_batches = [ev.get('plans', [])] + list(ev.get('negative_controls', {}).values()) + list(ev.get('study_c_plans', {}).values())
            for batch in abc_batches:
                for rec in batch:
                    env = BlindWorld('ABC', rec['reset_seed'], sp, disable=rec['disabled'])
                    env.reset()
                    env.obs = np.array(rec['start'][:6], dtype=np.float32)
                    for a, actual in zip(rec['actions'], rec['outcomes']):
                        np.testing.assert_array_equal(env.step(a), np.asarray(actual, dtype=np.float32))
                    assert rec['success'] == (abs(env.obs[rec['axis']] - rec['goal']) <= 0.12)
                    if rec['eligible']:
                        assert all(x > 0.16 for x in rec['cf_best'].values()) and rec['oracle_best'] <= 0.12
                    if rec['tag'] == 'unreachable':
                        assert not rec['success']
                    replayed_abc_plans += 1

            # Physical replay of ALL OLD revisit plans (main + remove_old + Study C modes)
            old_batches = [ev.get('old_goals', []), ev.get('old_goals_remove_old', [])] + list(ev.get('study_c_old_goals', {}).values())
            for batch in old_batches:
                for rec in batch:
                    env = BlindWorld('old', rec['reset_seed'], sp)
                    env.reset()
                    env.obs = np.array(rec['start'][:6], dtype=np.float32)
                    for a, actual in zip(rec['actions'], rec['outcomes']):
                        np.testing.assert_array_equal(env.step(a), np.asarray(actual, dtype=np.float32))
                    assert rec['success'] == (abs(env.obs[rec['axis']] - rec['goal']) <= 0.12)
                    replayed_old_plans += 1

    # Verify identical experience stream across all 4 conditions in Study A Controlled
    identical_streams_verified = None
    if study == 'a_ctrl':
        for seed, shas in stream_hashes_by_seed.items():
            assert len(shas) == 1, f'Study A conditions received different streams on seed {seed}!'
        identical_streams_verified = True

    # Recompute oracle eligibility independently for every seed
    for seed in seeds:
        ref = next(r for r in rows if r['lock']['seed'] == seed)
        zs_ep = 84 if (study == 'd2' and ref['lock']['condition'] == 'mscep_nsp_no_chain_75pct') else 112
        saved_abc = next(e for e in ref['evaluations'] if e['at'] == zs_ep)['plans']
        for fresh, old in zip(suite(seed), saved_abc):
            assert fresh['eligible'] == old['eligible'] and fresh['cf_best'] == old['cf_best'] and fresh['goal'] == old['goal']
        if study in ('a_ctrl', 'b_onpolicy'):
            saved_old = next(e for e in ref['evaluations'] if e['at'] == 144)['old_goals']
            for fresh, old in zip(build_old_revisit_suite(seed, BlindWorldSpec(seed)), saved_old):
                assert fresh['eligible'] == old['eligible'] and fresh['goal'] == old['goal']

    result = dict(
        verified=True,
        version=V106_VERSION,
        study=study,
        code_sha256=code_digest(),
        confirmation=bool(confirmation),
        runs=len(rows),
        conditions=present_conds,
        environment_units=len(seeds),
        checkpoints=checkpoints,
        replayed_abc_plans=replayed_abc_plans,
        replayed_old_plans=replayed_old_plans,
        fit_hold_disjoint=True,
        gate_fit_hold_disjoint=True if study in ('a_ctrl', 'b_onpolicy') else None,
        identical_streams_verified=identical_streams_verified,
        zero_self_transitions_verified=True,
        oracle_eligibility_recomputed=True,
        verification_scope_note='Verifies software/cryptographic/physical replay/fit-hold/stream-identity integrity only; does not establish statistical generalization, non-inferiority, or continual adaptation performance.',
        checkpoint_hashes=ckpt_hashes,
    )
    write_json(directory / 'integrity.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'checkpoint_hashes'}))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('directory', type=Path)
    p.add_argument('--study', choices=['a_ctrl', 'b_onpolicy', 'd2'], required=True)
    p.add_argument('--confirmation', action='store_true')
    p.add_argument('--seed-slice', type=int, default=None)
    p.add_argument('--freeze-file', default='docs/v106_confirmation_freeze.json')
    p.add_argument('--seed-file', default='docs/v106_confirmation_seeds.json')
    a = p.parse_args()
    verify(a.directory, a.study, a.confirmation, a.seed_slice, a.freeze_file, a.seed_file)
