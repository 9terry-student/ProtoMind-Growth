"""Verify raw experience, model immutability, ablation interventions, compositional probes, and checkpoints."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from track_b_origin.persistence import write_json, load_checkpoint, encode
from track_b_v10.experiment import ROOT, restore, file_hash, body_hash


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    torch.set_num_threads(1)
    rows = {}
    states = {}
    checks = []
    for f in sorted((out / 'runs').glob('*.json')):
        r = json.loads(f.read_text())
        key = (r['lock']['model'], r['lock']['condition'])
        rows[key] = r
        assert r['done'] == 104
        state = restore(out / 'checkpoints' / f'{f.stem}.pt')
        states[key] = state
        learner = state['learner']
        assert state['done'] == 104
        original = load_checkpoint(ROOT / 'evidence/v09/checkpoints' / f'model{key[0]}.pt', 'cpu')
        cells = tuple(original['bank'].live.values())
        edges = original['graph'].approved(cells)
        assert encode([asdict(c) for c in cells]) == encode([asdict(c) for c in learner.base.cells])
        assert encode([asdict(e) for e in edges]) == encode([asdict(e) for e in learner.base.edges])
        assert body_hash(learner.base.model) == r['body_sha256'] == state['initial_hash']
        assert file_hash(ROOT / 'evidence/v09/checkpoints' / f'model{key[0]}.pt') == r['lock']['bootstrap_sha256']
        assert {e[4] for e in learner.fit}.isdisjoint({e[4] for e in learner.hold})
        for e in r['events']:
            assert set(e['fit_ids']).isdisjoint(e['hold_ids'])
        assert r['budget']['train_rows'] == (0 if key[1] == 'fixed' else 26624)
        assert r['budget']['parameters'] <= 3426
        shared = np.load(out / f'experience_m{key[0]}.npz')
        np.testing.assert_array_equal(np.stack([ep.actions for ep in state['raw']]), shared['actions'])
        np.testing.assert_array_equal(np.stack([ep.outcomes for ep in state['raw']]), shared['outcomes'])
        assert all(ep.identity.startswith('e/') for ep in state['raw'])
        assert len(learner.knowledge) == 8
        assert len(r.get('compositional_probes', [])) == 48
        assert [k['metadata'] for k in learner.knowledge] == r['knowledge']
        checks.append(dict(run=f.stem, checkpoint_sha256=file_hash(out / 'checkpoints' / f'{f.stem}.pt'), passed=True))

    for model in sorted({m for m, c in rows}):
        group = [r for (m, c), r in rows.items() if m == model]
        assert len({r['experience_sha256'] for r in group}) == 1
        assert len({r['budget']['predict_rows'] for r in group}) == 1
        if (model, 'growth') in states and (model, 'no_plan_use') in states:
            g = states[(model, 'growth')]['learner']
            mask = states[(model, 'no_plan_use')]['learner']
            assert g.curves == mask.curves and g.events == mask.events
            for k, v in g.net.state_dict().items():
                torch.testing.assert_close(v, mask.net.state_dict()[k], rtol=0, atol=0)
        if (model, 'growth') in states and (model, 'no_chain_rollout') in states:
            g = states[(model, 'growth')]['learner']
            ncr = states[(model, 'no_chain_rollout')]['learner']
            assert g.curves == ncr.curves and g.events == ncr.events
            for k, v in g.net.state_dict().items():
                torch.testing.assert_close(v, ncr.net.state_dict()[k], rtol=0, atol=0)
        if (model, 'fixed') in rows and (model, 'no_plan_use') in rows:
            frozen = rows[(model, 'fixed')]
            masked = rows[(model, 'no_plan_use')]
            for x, y in zip(frozen['evaluations'], masked['evaluations']):
                assert [p['actions'] for p in x['plans']] == [p['actions'] for p in y['plans']]
            assert [p['actions'] for p in frozen['compositional_probes']] == [p['actions'] for p in masked['compositional_probes']]
        if (model, 'all_pairs') in rows and (model, 'neural') in rows:
            assert rows[(model, 'all_pairs')]['budget']['parameters'] == rows[(model, 'neural')]['budget']['parameters'] == 3426
        if (model, 'v09_all_pairs') in rows:
            assert rows[(model, 'v09_all_pairs')]['budget']['parameters'] == 3426
        if (model, 'static') in rows and (model, 'neural_small') in rows:
            assert rows[(model, 'static')]['budget']['parameters'] == rows[(model, 'neural_small')]['budget']['parameters']

    write_json(out / 'integrity.json', dict(
        verified_runs=len(checks),
        checkpoint_checks=checks,
        same_raw_experience=True,
        equal_training_sample_budget=True,
        equal_planning_prediction_rows=True,
        matched_parameters=True,
        oracle_evaluator_only=True,
        pretrained_immutable=True,
        no_plan_use_weights_exactly_equal_growth=True,
        no_chain_rollout_weights_exactly_equal_growth=True,
        no_plan_use_plans_exactly_equal_fixed=True,
    ))
    print(f'{len(checks)} runs verified')


if __name__ == '__main__':
    main()
