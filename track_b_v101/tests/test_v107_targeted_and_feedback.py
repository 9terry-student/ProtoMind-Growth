"""Safety & contract unit tests for Track B v0.10.7 TargetedContextVerifier & ExecutionFeedbackPlanner (Section 9 checks 1-10)."""
import ast
from pathlib import Path
import tempfile
import numpy as np
import torch

from track_b_origin.representation import initial
from track_b_v101.contextual_gate import BlindContextualGate
from track_b_v101.exec_feedback_planner import execute_with_feedback_planner
from track_b_v101.experiment import ROOT, make, save, restore
from track_b_v101.targeted_verifier import TargetedContextVerifier, TargetedVerifierExplorer
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind
from tools.v104_experiment import _collect_step_by_step


def _train_base(seed=2026112207999001):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    learner = make('growth', 0, seed + 7)
    for n in range(16):
        learner.observe(collect_blind('old', seed + 100 + n * 53, n, sp, length=16))
    for n in range(16, 36):
        learner.observe(collect_blind('A', seed + 100 + n * 53, n, sp, length=16))
    return sp, learner


def test_01_blind_import_boundaries():
    banned = {'worlds', 'experiment', 'oracle', 'v104_experiment', 'v105_experiment', 'v106_experiment'}
    for rel in ('track_b_v101/targeted_verifier.py', 'track_b_v101/exec_feedback_planner.py'):
        tree = ast.parse((ROOT / rel).read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(b in alias.name for b in banned), f'{rel}: banned import {alias.name}'
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ''
                assert not any(b in mod for b in banned), f'{rel}: banned import from {mod}'


def test_02_targeted_verifier_budget_zero_self_and_reactivation():
    sp, learner = _train_base()
    s_a = sp.slot_A
    r_a = sp.relations['A']
    if s_a not in learner.discovered:
        learner.discovered[s_a] = 36
        learner.net.add(s_a)
        w = learner._make_hinge_block(r_a['k'], r_a['d'], r_a['s_dir'], r_a['th'], r_a['c'])
        with torch.no_grad():
            learner.net.blocks[str(s_a)].copy_(torch.as_tensor(w))
        learner.discovered_specs[s_a] = dict(k=r_a['k'], d=r_a['d'], s_dir=r_a['s_dir'], th=r_a['th'], c=r_a['c'])
    learner.slot_gate[s_a] = 1.0

    gate = BlindContextualGate(mode='blind_recent_fit', recent_n=4, decay=0.40, act_thresh=0.05, min_energy=0.003, cadence=1)
    verifier = TargetedContextVerifier(gate=gate, stale_fit_eps_off=4, stale_fit_eps_on=6, max_ep_targets=2, window_eps=16, max_probes_per_window=5, seed=sp.seed)
    exp = TargetedVerifierExplorer(verifier=verifier, mode='targeted', seed=sp.seed, max_steered_steps_per_ep=4)

    # Force slot_A OFF and mark stale -> return to 'A' regime -> must verify and reactivate!
    learner.slot_gate[s_a] = 0.0
    gate._last_gates[s_a] = 0.0
    verifier.last_active_fit_len[s_a] = 0
    verifier.needs_verify.add(s_a)

    self_cnt = 0
    for n in range(36, 52):
        ep, _, _ = _collect_step_by_step('A', sp.seed + 100 + n * 53, n, sp, learner, exp, length=16)
        self_cnt += int(np.sum(ep.actions[1:] == ep.actions[:-1]))
        learner.observe(ep)
        gate.update(learner, ep_num=n + 1)
        verifier.observe_after_update(learner, ep_num=n + 1)

    # Check 6: strictly zero self-transitions & rolling-window probe budget respected (<=5 per 16-ep window)
    assert self_cnt == 0, f'TargetedVerifierExplorer emitted {self_cnt} self-transitions!'
    assert verifier.probe_episodes <= 5, f'Exceeded rolling window budget: {verifier.probe_episodes}'
    # Check 4: OFF slot_A was re-verified and reactivated in 'A' regime
    assert learner.slot_gate[s_a] == 1.0, 'Targeted verifier failed to reactivate OFF slot_A in A regime'
    # Check 2: relation weights & specs intact
    assert float(learner.net.blocks[str(s_a)].detach().norm()) > 1e-3
    assert s_a in learner.discovered_specs
    # Fit/hold disjointness
    hold_ids = {e[4] for e in learner.hold}
    for used_ids in gate.audit_fit_only_ids:
        assert set(used_ids).isdisjoint(hold_ids)


def test_03_checkpoint_roundtrip_preserves_gate_and_verifier():
    sp, learner = _train_base(seed=2026112207999003)
    gate = BlindContextualGate(mode='blind_recent_fit', recent_n=4, decay=0.40, act_thresh=0.05, min_energy=0.003, cadence=1)
    verifier = TargetedContextVerifier(gate=gate, stale_fit_eps_off=5, stale_fit_eps_on=7, seed=sp.seed)
    for n in range(36, 44):
        ep = collect_blind('old', sp.seed + 100 + n * 53, n, sp, length=16)
        learner.observe(ep)
        gate.update(learner, ep_num=n + 1)
        verifier.observe_after_update(learner, ep_num=n + 1)

    gates_before = dict(learner.slot_gate)
    needs_before = set(verifier.needs_verify)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'v107_ckpt.pt'
        save(p, dict(learner=learner, gate=gate, verifier=verifier))
        loaded = restore(p)
        assert dict(loaded['learner'].slot_gate) == gates_before
        assert set(loaded['verifier'].needs_verify) == needs_before


def test_04_execution_feedback_planner_causal_no_future_leak_and_no_mutation():
    sp, learner = _train_base(seed=2026112207999004)
    # Register a synthetic phantom slot_B on z1 so we can directly test online refutation in 'old'
    s_b = sp.slot_B
    r_b = sp.relations['B']
    learner.discovered[s_b] = 36
    learner.net.add(s_b)
    w_b = learner._make_hinge_block(r_b['k'], r_b['d'], r_b['s_dir'], r_b['th'], r_b['c'])
    with torch.no_grad():
        learner.net.blocks[str(s_b)].copy_(torch.as_tensor(w_b))
    learner.discovered_specs[s_b] = dict(k=r_b['k'], d=r_b['d'], s_dir=r_b['s_dir'], th=r_b['th'], c=r_b['c'])
    learner.slot_gate[s_b] = 1.0

    # Snapshot learner state to assert ZERO mutation during evaluation (Check 9)
    gate_snap = dict(learner.slot_gate)
    fit_len_snap = len(learner.fit)
    hold_len_snap = len(learner.hold)
    w_snap = {k: v.detach().clone() for k, v in learner.net.blocks.items()}

    # Spy env verifying step() is called strictly once per action (no peeking/rollbacks!)
    class _SpyEnv:
        def __init__(self, inner):
            self.inner = inner
            self.step_calls = 0

        def step(self, a):
            self.step_calls += 1
            return self.inner.step(a)

    for mode in ('C0_open_loop_zs', 'C0_always_on', 'C1_apply_nonplan_gate', 'C2_reachability_fallback', 'C3_exec_feedback'):
        env_raw = BlindWorld('old', sp.seed + 5555, spec=sp)
        start = initial(env_raw.reset())
        spy = _SpyEnv(env_raw)
        res = execute_with_feedback_planner(learner, spy, start, horizon=4, axis=sp.axes[2], goal=0.25, mode=mode)
        # Check 7 & 8: exact 1 step per horizon, no peeking, accurate action/replan counts
        assert spy.step_calls == 4
        assert res['real_actions'] == 4
        assert len(res['actions']) == 4 and len(res['outcomes']) == 4
        if mode == 'C0_open_loop_zs':
            assert res['open_loop'] is True and res['replan_count'] == 1
        else:
            assert res['open_loop'] is False and res['replan_count'] == 4

    # Check 9: zero mutation of learner during evaluation
    assert dict(learner.slot_gate) == gate_snap
    assert len(learner.fit) == fit_len_snap and len(learner.hold) == hold_len_snap
    for k, v in w_snap.items():
        torch.testing.assert_close(learner.net.blocks[k].detach(), v)
