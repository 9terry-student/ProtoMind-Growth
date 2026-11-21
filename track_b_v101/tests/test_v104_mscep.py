"""Unit tests for v0.10.4 Self-Pump-Free Multi-Step Causal Excitation & 1-factor ablations."""
from copy import deepcopy
import numpy as np
import pytest
import torch

from track_b_origin.representation import initial
from track_b_v05.environment import Episode
from track_b_v101.experiment import make
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


@pytest.mark.parametrize('policy', [
    'mscep_no_self_pump', 'mscep_nsp_no_chain', 'mscep_nsp_no_surprise', 'mscep_nsp_one_sided',
])
def test_non_self_policies_emit_zero_self_transitions(policy):
    seed = 2026112104000109
    sp = BlindWorldSpec(seed)
    learner = make('growth', 0, seed + 7)
    explorer = CausalExcitationExplorer(policy=policy, seed=seed)
    kinds = ['old'] * 16 + ['A'] * 8 + ['B'] * 8
    for idx, k in enumerate(kinds):
        env = BlindWorld(k, seed + 1000 + idx * 53, spec=sp)
        obs = env.reset()
        start = initial(obs)
        explorer.begin_episode(learner, obs, idx, length=16)
        actions = []
        outs = []
        prev = -1
        for t in range(16):
            a = explorer.choose_action(learner, obs, prev, t, length=16)
            if t > 0:
                assert a != prev, f'{policy} emitted self-transition at ep {idx}, t={t}'
            actions.append(a)
            explorer.record_transition(prev, a, obs)
            obs = env.step(a)
            outs.append(obs)
            prev = a
        learner.observe(Episode(f'e/{idx}', start, np.asarray(actions, dtype=np.int64), np.stack(outs)))


@pytest.mark.parametrize('policy', ['mscep_nsp_no_chain', 'mscep_nsp_no_surprise', 'mscep_nsp_one_sided'])
def test_v104_ablations_zero_hold_leakage(policy):
    seed = 2026112104000211
    sp = BlindWorldSpec(seed)
    g1 = make('growth', 1, seed + 7)
    for i in range(16):
        g1.observe(collect_blind('old', seed + 1000 + i * 53, i, sp, length=16))
    g2 = deepcopy(g1)
    g2.hold = []

    e1 = CausalExcitationExplorer(policy=policy, seed=seed)
    e2 = CausalExcitationExplorer(policy=policy, seed=seed)
    env1 = BlindWorld('A', seed + 7777, spec=sp)
    env2 = BlindWorld('A', seed + 7777, spec=sp)
    o1, o2 = env1.reset(), env2.reset()
    e1.begin_episode(g1, o1, 16, length=16)
    e2.begin_episode(g2, o2, 16, length=16)
    if policy == 'mscep_nsp_one_sided':
        assert float(np.max(np.abs(e1.neg_def))) == 0.0
        assert float(np.max(e1.pos_def)) > 0.0
    if policy == 'mscep_nsp_no_chain':
        assert e1.live_relations == {}
    p1 = p2 = -1
    for t in range(16):
        a1 = e1.choose_action(g1, o1, p1, t, length=16)
        a2 = e2.choose_action(g2, o2, p2, t, length=16)
        assert a1 == a2
        e1.record_transition(p1, a1, o1)
        e2.record_transition(p2, a2, o2)
        o1, o2 = env1.step(a1), env2.step(a2)
        p1, p2 = a1, a2
