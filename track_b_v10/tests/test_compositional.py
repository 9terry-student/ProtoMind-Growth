import ast
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
import torch
from track_b_origin.representation import initial
from track_b_v05.environment import RelationWorld
from track_b_v10.experiment import make, save, restore, body_hash
from track_b_v10.learner import CONDITIONS, Dense, Sparse
from track_b_v10.worlds import (
    World, collect, sequences, oracle, tasks, tasks_v09,
    multi_instance_compositions,
)
from track_b_v10.planner import choose


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


@pytest.mark.parametrize('condition', CONDITIONS)
def test_observation_updates_and_preserves_inherited_weights(condition):
    learner = make(condition, 0, 123)
    before = body_hash(learner.base.model)
    for i in range(5):
        learner.observe(collect('AB', 700 + i, i))
    assert body_hash(learner.base.model) == before
    assert learner.train_rows == (0 if condition == 'fixed' else 5 * 8 * 32)
    assert {r[4] for r in learner.fit}.isdisjoint(r[4] for r in learner.hold)
    assert learner.curves[0]['mse'] > 0
    if condition != 'fixed':
        assert any(torch.any(p != 0) for p in learner.net.parameters())


def test_capacity_matches_and_static_has_no_growth():
    for i in range(5):
        neural = make('neural', i, 123)
        all_pairs = make('all_pairs', i, 123)
        v09_all_pairs = make('v09_all_pairs', i, 123)
        small = make('neural_small', i, 123)
        static = make('static', i, 123)
        assert neural.budget()['parameters'] == all_pairs.budget()['parameters'] == v09_all_pairs.budget()['parameters'] == 3426
        assert small.budget()['parameters'] == static.budget()['parameters']


@pytest.mark.parametrize('kind', ['AB', 'reverse', 'A2', 'B2', 'A2B2'])
def test_vectorized_oracle_matches_scalar_branches(kind):
    env = World(kind, 42)
    start = initial(env.reset())
    seq = sequences(3)
    obs = np.repeat(start[None, :6], len(seq), axis=0)
    prev = np.full(len(seq), -1)
    for a in seq.T:
        obs = env.transition(obs, a, prev)
        prev = a
    actual = []
    for actions in seq:
        branch = deepcopy(env)
        for a in actions:
            result = branch.step(a)
        actual.append(result)
    np.testing.assert_array_equal(obs, np.stack(actual))
    stats = oracle(env, start, 3, 2, 0.7)
    assert stats['best'] == pytest.approx(float(np.abs(np.stack(actual)[:, 2] - 0.7).min()))


def test_preserved_environment_regression_equivalence():
    for mode, kind in ((1.0, 'old'), (0.55, 'shift')):
        old = RelationWorld(53, mode)
        new = World(kind, 53)
        np.testing.assert_array_equal(old.reset(), new.reset())
        for a in [0, 2, 1, 3, 4] * 5:
            np.testing.assert_allclose(old.step(a), new.step(a), atol=2e-7, rtol=2e-7)


def test_v10_tasks_have_zero_unreachable_fallbacks():
    for kind in ('old', 'shift', 'A', 'B', 'AB'):
        rows = list(tasks(kind, 1000))
        assert len(rows) >= 7
        for env, start, h, axis, goal, tol, stratum in rows:
            stats = oracle(env, start, h, axis, goal)
            if stratum in ('unreachable', 'comp_negative_control'):
                assert stats['best'] > tol
            else:
                assert stats['best'] <= tol
    mi = multi_instance_compositions(1000, instances=3)
    assert len(mi) == 24
    for kind, tag, inst, env, start, h, axis, goal, tol, stats in mi:
        if tag.startswith('neg_control_'):
            assert stats['best'] > tol
        else:
            assert stats['best'] <= tol


def test_growth_requires_independent_observed_gain_and_allocates_real_parameters():
    learner = make('growth', 0, 9)
    s = 13 if '13' not in learner.net.blocks else next(s for s in range(5, 30) if str(s) not in learner.net.blocks)
    for i in range(16):
        learner.observe(collect('A', 2000 + i, i))
    assert str(s) in learner.net.blocks
    event = next(e for e in learner.events if e['slot'] == s and e['approved'])
    assert set(event['fit_ids']).isdisjoint(event['hold_ids'])

    # Adversarial hold-out control: zeroing hold-out residuals prevents slot approval
    control = make('growth', 0, 9)
    rng = np.random.default_rng(4)
    slot_ctrl = next(k for k in range(5, 30) if str(k) not in control.net.blocks)
    def row(n, ident, zero_y=False):
        x = rng.uniform(-0.5, 0.5, (n, 28)).astype(np.float32)
        r = np.zeros((n, 30), np.float32)
        r[:, slot_ctrl] = 1
        y = np.zeros((n, 6), np.float32)
        if not zero_y:
            y[:, 3] = 0.5 * np.maximum(x[:, 1], 0.0)
        return x, np.zeros(n, dtype=int), y, r, ident
    control.fit = [row(8, f'fit/{j}', False) for j in range(2)]
    control.hold = [row(4, f'hold/{j}', True) for j in range(2)]
    control.grow()
    assert str(slot_ctrl) not in control.net.blocks


@pytest.mark.parametrize('condition', ['neural', 'growth', 'no_preserve', 'no_cond_fit', 'no_chain_rollout', 'v09_growth'])
def test_checkpoint_continuation_is_exact(condition, tmp_path):
    full = make(condition, 0, 432)
    part = make(condition, 0, 432)
    eps = [collect('A', 800 + i, i) for i in range(8)] + [collect('B', 900 + i, 8 + i) for i in range(8)]
    for e in eps:
        full.observe(e)
    for e in eps[:7]:
        part.observe(e)
    path = tmp_path / 'checkpoint.pt'
    save(path, {'learner': part})
    resumed = restore(path)['learner']
    for e in eps[7:]:
        resumed.observe(e)
    assert full.events == resumed.events and full.curves == resumed.curves
    assert full.rng.bit_generator.state == resumed.rng.bit_generator.state
    for k, v in full.net.state_dict().items():
        torch.testing.assert_close(v, resumed.net.state_dict()[k], rtol=0, atol=0)
    data = bytearray(path.read_bytes())
    data[-8] ^= 1
    path.write_bytes(data)
    with pytest.raises(AssertionError, match='digest'):
        restore(path)


def test_compositional_rollout_propagates_intermediate_state_shifts():
    from track_b_origin.representation import advance
    g = make('growth', 0, 77)
    nc = make('no_chain_rollout', 0, 77)
    for i in range(8):
        ep = collect('A', 3000 + i, i)
        g.observe(ep)
        nc.observe(ep)
    for i in range(8):
        ep = collect('B', 4000 + i, 8 + i)
        g.observe(ep)
        nc.observe(ep)
    for k, v in g.net.state_dict().items():
        torch.testing.assert_close(v, nc.net.state_dict()[k], rtol=0, atol=0)
    assert g.use_chain_rollout is True and nc.use_chain_rollout is False
    env = World('AB', 555)
    start = initial(env.reset())
    start[0] = 0.65
    seq = np.array([[1, 3, 4]], dtype=int)
    pred_g = g.rollout_sequences(start, seq)
    h = np.repeat(start[None], len(seq), axis=0)
    s = np.full(len(seq), -1)
    for a in seq.T:
        pred_nc, s = nc.predict(h, a, s, planning=True)
        h = advance(h, a, pred_nc)
    assert not np.allclose(pred_g[:, 2], pred_nc[:, 2])


def test_no_plan_use_and_no_chain_rollout_share_exact_weights_with_growth():
    g = make('growth', 0, 12)
    npu = make('no_plan_use', 0, 12)
    ncr = make('no_chain_rollout', 0, 12)
    fix = make('fixed', 0, 12)
    for i in range(8):
        ep = collect('AB', 5000 + i, i)
        g.observe(ep)
        npu.observe(ep)
        ncr.observe(ep)
        fix.observe(ep)
    for k, v in g.net.state_dict().items():
        torch.testing.assert_close(v, npu.net.state_dict()[k], rtol=0, atol=0)
        torch.testing.assert_close(v, ncr.net.state_dict()[k], rtol=0, atol=0)
    env = World('AB', 99)
    start = initial(env.reset())
    a_npu = choose(npu, start, 4, 2, 1.5, source=-1)
    a_fix = choose(fix, start, 4, 2, 1.5, source=-1)
    assert a_npu == a_fix


def test_learner_and_planner_do_not_import_evaluator_or_simulator():
    root = Path(__file__).resolve().parents[1]
    for name in ('learner.py', 'planner.py'):
        tree = ast.parse((root / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not any(s in (node.module or '') for s in ('worlds', 'experiment', 'evaluation', 'environment'))
        functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for fn in functions:
            assert not {'kind', 'oracle', 'regime', 'reachable'} & {a.arg for a in fn.args.args}
