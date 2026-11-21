"""Independent cryptographic, physical replay, budget, and information-boundary verifier for ProtoMind v0.10.7."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, code_digest, file_hash, suite
from track_b_v101.worlds import BlindWorld, BlindWorldSpec
from tools.v106_dev_studies import build_old_revisit_suite
from tools.v107_dev_suite import EXTENDED_TOTAL
from tools.v107_experiment import V107_VERSION, V107_CONDITIONS


def verify(directory, confirmation=False, seed_slice=None,
           freeze_file='docs/v107_confirmation_freeze.json',
           seed_file='docs/v107_confirmation_seeds.json'):
    torch.set_num_threads(1)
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
        assert len(rows) == len(seeds) * len(V107_CONDITIONS), f'expected {len(seeds) * len(V107_CONDITIONS)} runs'

    ckpt_hashes = {}
    checkpoints = 0
    for p in sorted((directory / 'checkpoints').glob('*.pt')):
        digest = file_hash(p)
        assert digest == json.loads(p.with_suffix('.sha256.json').read_text())['sha256'], f'ckpt hash mismatch: {p.name}'
        ckpt_hashes[p.relative_to(ROOT).as_posix()] = digest
        checkpoints += 1

    replayed_abc_plans = 0
    replayed_old_plans = 0
    a0_a1_streams = {}

    for r in rows:
        seed = r['lock']['seed']
        cond = r['lock']['condition']
        sp = BlindWorldSpec(seed)

        assert r['done'] == EXTENDED_TOTAL
        assert r['budget']['real_transitions'] == EXTENDED_TOTAL * 16
        assert r['budget']['train_rows'] == EXTENDED_TOTAL * 8 * 32
        assert r['self_transitions'] == 0, f'self-transitions found in {cond} {seed}'
        assert r['gate_fit_hold_disjoint'] is True, f'gate fit/hold violation: {cond} {seed}'
        assert len(r['gate_history_compact']) == EXTENDED_TOTAL, 'incomplete 208-ep gate history'
        assert len(r['switch_trace']) >= 18, 'incomplete switch trace'

        if cond in ('A0_always_on', 'A1_recent_fit'):
            a0_a1_streams.setdefault(seed, {})[cond] = r['experience_sha256']

        # Verify hard rolling-window probe budget (<=5 probe eps in any 16-ep window) for A3 & A4
        if cond in ('A3_targeted', 'A4_matched_random'):
            peps = [x['ep'] for x in r['probe_stats']['probe_log']]
            assert len(peps) == r['probe_stats']['probe_episodes']
            for i_p, ep_p in enumerate(peps):
                in_win = sum(1 for x in peps[:i_p + 1] if ep_p - x < 16)
                assert in_win <= 5, f'Rolling probe budget violated in {cond} {seed}: {in_win} in 16-ep window at ep {ep_p}'

        for e in r['events']:
            assert set(e.get('fit_ids', [])).isdisjoint(e.get('hold_ids', [])), 'learner fit/hold overlap'

        for ev in r['evaluations']:
            abc_batches = (
                [ev.get('plans', []), ev.get('plans_exec_fb', []), ev.get('plans_open_loop_zs', [])]
                + list(ev.get('negative_controls', {}).values())
                + list(ev.get('study_c_abc', {}).values())
            )
            for batch in abc_batches:
                for rec in batch:
                    env = BlindWorld('ABC', rec['reset_seed'], sp, disable=rec['disabled'])
                    env.reset()
                    env.obs = np.array(rec['start'][:6], dtype=np.float32)
                    for a, actual in zip(rec['actions'], rec['outcomes']):
                        np.testing.assert_array_equal(env.step(a), np.asarray(actual, dtype=np.float32))
                    assert rec['success'] == (abs(env.obs[rec['axis']] - rec['goal']) <= 0.12)
                    if rec['eligible'] and 'cf_best' in rec:
                        assert all(x > 0.16 for x in rec['cf_best'].values()) and rec['oracle_best'] <= 0.12
                    if rec['tag'] == 'unreachable':
                        assert not rec['success']
                    replayed_abc_plans += 1

            old_batches = (
                [ev.get('old_goals', []), ev.get('old_goals_exec_fb', []),
                 ev.get('old_goals_open_loop', []), ev.get('old_goals_remove_old', [])]
                + list(ev.get('study_c_old', {}).values())
            )
            for batch in old_batches:
                for rec in batch:
                    env = BlindWorld('old', rec['reset_seed'], sp)
                    env.reset()
                    env.obs = np.array(rec['start'][:6], dtype=np.float32)
                    for a, actual in zip(rec['actions'], rec['outcomes']):
                        np.testing.assert_array_equal(env.step(a), np.asarray(actual, dtype=np.float32))
                    assert rec['success'] == (abs(env.obs[rec['axis']] - rec['goal']) <= 0.12)
                    replayed_old_plans += 1

    # Verify A0 and A1 received bit-identical experience streams on every seed
    for seed, dmap in a0_a1_streams.items():
        if 'A0_always_on' in dmap and 'A1_recent_fit' in dmap:
            assert dmap['A0_always_on'] == dmap['A1_recent_fit'], f'A0/A1 stream mismatch on {seed}'

    # Recompute oracle eligibility independently for every seed
    for seed in seeds:
        ref = next(r for r in rows if r['lock']['seed'] == seed)
        saved_abc = next(e for e in ref['evaluations'] if e['at'] == 112)['plans']
        for fresh, old in zip(suite(seed), saved_abc):
            assert fresh['eligible'] == old['eligible'] and fresh['cf_best'] == old['cf_best'] and fresh['goal'] == old['goal']
        saved_old = next(e for e in ref['evaluations'] if e['at'] == 144)['old_goals']
        for fresh, old in zip(build_old_revisit_suite(seed, BlindWorldSpec(seed)), saved_old):
            assert fresh['eligible'] == old['eligible'] and fresh['goal'] == old['goal']

    result = dict(
        verified=True,
        version=V107_VERSION,
        code_sha256=code_digest(),
        confirmation=bool(confirmation),
        runs=len(rows),
        conditions=present_conds,
        environment_units=len(seeds),
        checkpoints=checkpoints,
        replayed_abc_plans=replayed_abc_plans,
        replayed_old_plans=replayed_old_plans,
        a0_a1_identical_streams_verified=True,
        fit_hold_disjoint=True,
        gate_fit_hold_disjoint=True,
        rolling_probe_budget_verified=True,
        zero_self_transitions_verified=True,
        oracle_eligibility_recomputed=True,
        verification_scope_note='Verifies software/cryptographic/physical replay/budget/fit-hold/stream-identity integrity only; does not establish statistical generalization, non-inferiority, or continual adaptation performance.',
        checkpoint_hashes=ckpt_hashes,
    )
    write_json(directory / 'integrity.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'checkpoint_hashes'}))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('directory', type=Path)
    p.add_argument('--confirmation', action='store_true')
    p.add_argument('--seed-slice', type=int, default=None)
    p.add_argument('--freeze-file', default='docs/v107_confirmation_freeze.json')
    p.add_argument('--seed-file', default='docs/v107_confirmation_seeds.json')
    a = p.parse_args()
    verify(a.directory, a.confirmation, a.seed_slice, a.freeze_file, a.seed_file)
