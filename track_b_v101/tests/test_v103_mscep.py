"""Unit tests for v0.10.3 Blind Multi-Step Causal Excitation Planner (MSCEP)."""
import ast
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
import torch

from track_b_origin.representation import initial
from track_b_v05.environment import Episode
from track_b_v101.experiment import make, save, restore, body_hash
from track_b_v101.explorer import CausalExcitationExplorer, POLICIES
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def test_explorer_ast_blind_boundary():
    path = Path(__file__).resolve().parents[1] / 'explorer.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not any(s in (node.module or '') for s in ('worlds', 'experiment', 'evaluation', 'environment'))
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(s in alias.name for s in ('worlds', 'experiment', 'evaluation', 'environment'))
        if isinstance(node, ast.FunctionDef):
            assert not {'kind', 'oracle', 'regime', 'spec', 'truth', 'world'} & {a.arg for a in node.args.args}


@pytest.mark.parametrize('policy', ['mscep_t1_only', 'mscep_no_self_pump', 'mscep_no_chain', 'mscep_no_surprise', 'mscep_full'])
def test_explorer_zero_hold_leakage(policy):
    """Mutating learner.hold must not change a single action selected by any MSCEP policy."""
    seed = 2026112103000107
    sp = BlindWorldSpec(seed)
    g1 = make('growth', 0, seed + 7)
    for i in range(16):
        g1.observe(collect_blind('old', seed + 1000 + i * 53, i, sp, length=16))
    g2 = deepcopy(g1)
    # Completely wipe learner.hold on g2
    g2.hold = []

    exp1 = CausalExcitationExplorer(policy=policy, seed=seed)
    exp2 = CausalExcitationExplorer(policy=policy, seed=seed)
    env1 = BlindWorld('A', seed + 9999, spec=sp)
    env2 = BlindWorld('A', seed + 9999, spec=sp)
    obs1 = env1.reset()
    obs2 = env2.reset()
    exp1.begin_episode(g1, obs1, 16, length=16)
    exp2.begin_episode(g2, obs2, 16, length=16)
    prev1 = prev2 = -1
    acts1, acts2 = [], []
    for t in range(16):
        a1 = exp1.choose_action(g1, obs1, prev1, t, length=16)
        a2 = exp2.choose_action(g2, obs2, prev2, t, length=16)
        assert a1 == a2
        acts1.append(a1)
        acts2.append(a2)
        exp1.record_transition(prev1, a1, obs1)
        exp2.record_transition(prev2, a2, obs2)
        obs1 = env1.step(a1)
        obs2 = env2.step(a2)
        prev1, prev2 = a1, a2
    assert acts1 == acts2


def test_mscep_exact_determinism_and_resume(tmp_path):
    seed = 2026112103000211
    sp = BlindWorldSpec(seed)

    def step_ep(kind, ep_idx, learner, explorer):
        env = BlindWorld(kind, seed + 1000 + ep_idx * 53, spec=sp)
        obs = env.reset()
        start = initial(obs)
        explorer.begin_episode(learner, obs, ep_idx, length=16)
        actions, outs = [], []
        prev = -1
        for t in range(16):
            a = explorer.choose_action(learner, obs, prev, t, length=16)
            actions.append(a)
            explorer.record_transition(prev, a, obs)
            obs = env.step(a)
            outs.append(obs)
            prev = a
        ep = Episode(f'e/{ep_idx}', start, np.asarray(actions, dtype=np.int64), np.stack(outs))
        learner.observe(ep)
        return ep

    full_l = make('growth', 1, seed + 7)
    full_e = CausalExcitationExplorer(policy='mscep_full', seed=seed)
    part_l = make('growth', 1, seed + 7)
    part_e = CausalExcitationExplorer(policy='mscep_full', seed=seed)
    kinds = ['old'] * 16 + ['A'] * 12

    full_eps = [step_ep(k, i, full_l, full_e) for i, k in enumerate(kinds)]
    for i in range(18):
        step_ep(kinds[i], i, part_l, part_e)

    ckpt = tmp_path / 'mscep_resume.pt'
    save(ckpt, dict(learner=part_l, explorer=part_e))
    restored = restore(ckpt)
    res_l, res_e = restored['learner'], restored['explorer']
    for i in range(18, len(kinds)):
        ep_r = step_ep(kinds[i], i, res_l, res_e)
        np.testing.assert_array_equal(ep_r.actions, full_eps[i].actions)
        np.testing.assert_array_equal(ep_r.outcomes, full_eps[i].outcomes)
    assert full_l.events == res_l.events
    assert full_l.discovered_specs == res_l.discovered_specs
    assert body_hash(full_l.base.model) == body_hash(res_l.base.model)


def test_mscep_expands_intermediate_excitation_over_random():
    """Verify MSCEP achieves strictly wider intermediate-axis tail excitation on a blind world."""
    seed = 2026112103000839
    sp = BlindWorldSpec(seed)
    u1_axis = sp.axes[3]
    r_bmid = sp.relations['B_mid']
    slot = r_bmid['slot']

    def collect_phase_b_span(policy):
        learner = make('growth', 0, seed + 7)
        explorer = CausalExcitationExplorer(policy=policy, seed=seed)
        u_vals = []
        kinds = ['old'] * 16 + ['B'] * 24
        for idx, k in enumerate(kinds):
            env = BlindWorld(k, seed + 1000 + idx * 53, spec=sp)
            obs = env.reset()
            start = initial(obs)
            explorer.begin_episode(learner, obs, idx, length=16)
            actions, outs = [], []
            prev = -1
            for t in range(16):
                a = explorer.choose_action(learner, obs, prev, t, length=16)
                if k == 'B' and prev >= 0 and (5 + 5 * prev + a) == slot:
                    u_vals.append(float(obs[u1_axis]))
                actions.append(a)
                explorer.record_transition(prev, a, obs)
                obs = env.step(a)
                outs.append(obs)
                prev = a
            ep = Episode(f'e/{idx}', start, np.asarray(actions, dtype=np.int64), np.stack(outs))
            learner.observe(ep)
        return float(np.ptp(u_vals)) if u_vals else 0.0

    span_rand = collect_phase_b_span('passive_random')
    span_mscep = collect_phase_b_span('mscep_full')
    assert span_mscep > span_rand + 0.10
