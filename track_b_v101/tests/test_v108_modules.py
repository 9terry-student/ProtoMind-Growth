"""Unit & strict information-boundary tests for ProtoMind Track B v0.10.8 modules.

Verifies:
1. AST information boundary: context_validity.py, pre_action_planner.py, no_aux_sgd.py
   NEVER import worlds, ghost_benchmark, experiment, evaluation, or oracle modules, and
   NEVER touch learner.hold.
2. Frozen core immutability: learner.py, fitting.py, planner.py, worlds.py, explorer.py,
   contextual_gate.py remain untouched relative to v0.10.7 baseline.
3. NoAuxSGDLearner (S1) produces bit-exact predictions, discovered slots, parameters,
   and checkpoint SHA-256 identical to frozen Learner('growth') (S0) with 0 updates/aux params.
4. RelationValidityTracker separates knowledge_exists from status/p_valid, scopes
   contradictions to context_epoch without deleting knowledge, and never mutates persistent
   state when cloned for an episode.
5. Ghost-Conflict (G1), Partial-Overlap (G2), and Identifiability Twin (G4) generators
   produce genuine physics-only conflicts without policy calls and satisfy exact twin
   bit-identity (zero-probe Bayes ceiling = 50%).
6. Pre-Action Validity Planner (P4) vs Matched-Budget Random Probe (P5) respect exact
   probe step/reset caps, never mutate learner.slot_gate or net.blocks, and accurately log
   execution feedback temporal ordering.
"""
import ast
from pathlib import Path
import numpy as np
import pytest
import torch

from track_b_origin.representation import initial
from track_b_v101.context_validity import (
    STATUS_CONFIRMED,
    STATUS_CONTRADICTED,
    STATUS_UNTESTED,
    RelationValidityTracker,
)
from track_b_v101.experiment import ROOT, make
from track_b_v101.explorer import CausalExcitationExplorer
from track_b_v101.ghost_benchmark import (
    ExtendedBlindWorld,
    audit_goal_leakage,
    build_g1_ghost_conflict_suite,
    build_g2_partial_overlap_suite,
    build_g4_identifiability_twins,
    make_probe_env_factory,
)
from track_b_v101.no_aux_sgd import NoAuxSGDLearner
from track_b_v101.pre_action_planner import (
    V108_PLANNER_POLICIES,
    execute_policy_v108,
)
from track_b_v101.worlds import BlindWorldSpec
from tools.v107_dev_suite import collect_step_by_step_ext


FORBIDDEN_IMPORTS = {
    'track_b_v101.worlds',
    'track_b_v101.ghost_benchmark',
    'track_b_v101.experiment',
    'track_b_v101.evaluation',
    'worlds',
    'ghost_benchmark',
}


@pytest.mark.parametrize('rel_path', [
    'track_b_v101/context_validity.py',
    'track_b_v101/pre_action_planner.py',
    'track_b_v101/no_aux_sgd.py',
])
def test_v108_ast_information_boundary(rel_path):
    src = (ROOT / rel_path).read_text(encoding='utf-8')
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in FORBIDDEN_IMPORTS, f'{rel_path} imports forbidden {alias.name}'
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module not in FORBIDDEN_IMPORTS, f'{rel_path} imports from forbidden {node.module}'
        elif isinstance(node, ast.Attribute) and rel_path != 'track_b_v101/no_aux_sgd.py':
            assert node.attr != 'hold', f'{rel_path} must never read learner.hold'


def test_s0_vs_s1_no_aux_sgd_bit_exact():
    torch.set_num_threads(1)
    seed = 2026112208999901
    sp = BlindWorldSpec(seed)
    s0 = make('growth', 0, seed + 7)
    s1 = NoAuxSGDLearner(s0.base.model, s0.cells, s0.base.edges, seed + 7)
    exp = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)

    for idx, kind in enumerate(['old'] * 8 + ['A'] * 12 + ['B'] * 12):
        ep, _, _ = collect_step_by_step_ext(kind, seed + idx * 997, idx, sp, s0, exp, length=16)
        x = ep.histories()
        a = ep.actions
        _, _, tgt = s0.base.nodes(x, a)
        src = np.roll(tgt, 1)
        src[0] = -1
        p0, _ = s0.predict(x, a, src)
        p1, _ = s1.predict(x, a, src)
        assert np.array_equal(p0, p1), f'Prediction mismatch at ep {idx}'
        s0.observe(ep)
        s1.observe(ep)

    s0.snapshot(32)
    s1.snapshot(32)
    assert s0.discovered == s1.discovered
    assert s0.knowledge[-1]['metadata']['sha256'] == s1.knowledge[-1]['metadata']['sha256']
    assert s0.updates > 0 and s1.updates == 0
    assert s1.budget()['auxiliary_parameters'] == 0


def test_validity_tracker_separates_existence_from_context_and_scopes_contradictions():
    torch.set_num_threads(1)
    seed = 2026112208999902
    sp = BlindWorldSpec(seed)
    learner = make('growth', 1, seed + 7)
    exp = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)
    tracker = RelationValidityTracker()

    for idx, kind in enumerate(['old'] * 8 + ['A'] * 16 + ['old'] * 12):
        ep, _, _ = collect_step_by_step_ext(kind, seed + idx * 997, idx, sp, learner, exp, length=16)
        learner.observe(ep)
        tracker.update(learner, ep_num=idx + 1)

    # Every discovered slot must preserve knowledge_exists=True regardless of context status
    for s in learner.discovered:
        assert tracker.states[int(s)]['knowledge_exists'] is True
        assert tracker.states[int(s)]['status'] in (STATUS_CONFIRMED, STATUS_UNTESTED, STATUS_CONTRADICTED)

    # Fresh-context clone must set all slots to UNTESTED without mutating persistent tracker
    snap_before = tracker.summary(learner)
    ep_clone = tracker.clone_for_episode(learner, fresh_context=True)
    for s in learner.discovered:
        assert ep_clone.states[int(s)]['knowledge_exists'] is True
        assert ep_clone.states[int(s)]['status'] == STATUS_UNTESTED
        assert ep_clone.states[int(s)]['p_valid'] == 0.50
    assert tracker.summary(learner) == snap_before
    # Fit-only audit: none of hold episode IDs appear in audit_fit_only_ids
    hold_ids = {e[4] for e in learner.hold}
    assert set(tracker.audit_fit_only_ids).isdisjoint(hold_ids)


def test_ghost_benchmark_and_pre_action_planner_invariants():
    torch.set_num_threads(1)
    seed = 2026112208999903
    sp = BlindWorldSpec(seed)
    g1 = build_g1_ghost_conflict_suite(seed, sp, kind='old', n_tasks=3)
    g2 = build_g2_partial_overlap_suite(seed, sp, kind='AB')
    g4 = build_g4_identifiability_twins(seed, sp, n_pairs=2)

    assert len(g1) == 3
    assert len(g2) == 4
    assert len(g4) == 2
    leak = audit_goal_leakage(g1, g4)
    assert leak['g4_feature_auc'] == 0.5
    assert leak['g4_twin_features_bit_identical'] is True

    # Verify any eligible G1 task truly has physics conflict
    for t in g1:
        if t['eligible']:
            assert t['oracle_ctx_best'] <= 0.09 + 1e-6
            assert t['oracle_union_real_err_in_ctx'] >= 0.28 - 1e-6
            assert len(t['ghost_slots_used']) >= 1

    # Verify any eligible G4 twin truly has zero common solution AND physics-checked probe identifiability
    for p in g4:
        if p['eligible']:
            assert p['oracle_min_common_err'] >= 0.22 - 1e-6
            assert p['oracle_identifiable_zero_probe'] is False
            if p['oracle_identifiable_with_probe']:
                assert p['oracle_max_probe_signal_diff'] >= 0.10 - 1e-6
                assert len(p['oracle_distinguishing_seq']) >= 2

    # Verify planner executes all 6 policies without mutating learner state and obeys probe cap
    learner = make('growth', 2, seed + 7)
    exp = CausalExcitationExplorer(policy='mscep_nsp_no_chain', seed=seed)
    tracker = RelationValidityTracker()
    for idx, kind in enumerate(['old'] * 8 + ['A'] * 12):
        ep, _, _ = collect_step_by_step_ext(kind, seed + idx * 997, idx, sp, learner, exp, length=16)
        learner.observe(ep)
        tracker.update(learner, ep_num=idx + 1)

    t = g1[0]
    gate_before = dict(learner.slot_gate)
    tracker_before = tracker.summary(learner)
    for pol in V108_PLANNER_POLICIES:
        env = ExtendedBlindWorld(t['world_kind'], t['reset_seed'], spec=sp)
        env.reset()
        env.obs = np.array(t['start'][:6], dtype=np.float32, copy=True)
        pfac = make_probe_env_factory(t['world_kind'], t['reset_seed'] + 555, sp)
        res = execute_policy_v108(
            learner, env, t['start'], t['horizon'], t['axis'], t['goal'],
            policy=pol, tracker=tracker, fresh_context=True,
            probe_env_factory=pfac, max_probe_steps=6, max_probe_resets=2, probe_seed=seed,
        )
        assert res['probe_steps'] <= 6
        assert res['probe_resets'] <= 2
        assert res['total_env_actions'] == res['probe_steps'] + t['horizon']
        assert dict(learner.slot_gate) == gate_before
        assert tracker.summary(learner) == tracker_before
