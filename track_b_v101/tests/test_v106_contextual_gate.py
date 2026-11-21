"""Safety & contract unit tests for Track B v0.10.6 BlindContextualGate (Section 8 checks 1-10)."""
import ast
from pathlib import Path
import tempfile
import numpy as np
import torch

from track_b_v101.contextual_gate import (
    BlindContextualGate,
    ContextProbeExplorer,
    choose_with_gate,
    rollout_sequences_gated,
)
from track_b_v101.experiment import ROOT, make, save, restore
from track_b_v101.worlds import BlindWorldSpec, collect_blind


def _make_trained_pair(seed=2026112206999001):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    learner = make('growth', 0, seed + 7)
    # Run 16 'old' + 16 'A' episodes so slot_old and slot_A can be discovered cleanly
    for n in range(16):
        ep = collect_blind('old', seed + 100 + n * 53, n, sp, length=16)
        learner.observe(ep)
    for n in range(16, 36):
        ep = collect_blind('A', seed + 100 + n * 53, n, sp, length=16)
        learner.observe(ep)
    return sp, learner


def test_01_blind_import_boundary():
    src = (ROOT / 'track_b_v101/contextual_gate.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    banned = {'worlds', 'experiment', 'oracle', 'v104_experiment', 'v105_experiment'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(b in alias.name for b in banned), f'banned import: {alias.name}'
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            assert not any(b in mod for b in banned), f'banned import from: {mod}'


def test_02_zero_relations_compatible():
    torch.set_num_threads(1)
    seed = 2026112206999002
    sp = BlindWorldSpec(seed)
    l0 = make('growth', 0, seed + 7)
    l1 = make('growth', 0, seed + 7)
    gate = BlindContextualGate(mode='blind_recent_fit', seed=seed)
    for n in range(4):
        ep = collect_blind('old', seed + 50 + n * 17, n, sp, length=16)
        l0.observe(ep)
        l1.observe(ep)
        gate.update(l1, ep_num=n + 1)
    assert len(l1.discovered) == 0
    ep_test = collect_blind('old', seed + 999, 99, sp, length=16)
    x, a = ep_test.histories(), ep_test.actions
    p0, _ = l0.predict(x, a, np.full(len(a), -1))
    p1, _ = l1.predict(x, a, np.full(len(a), -1))
    np.testing.assert_allclose(p0, p1, atol=1e-7)


def test_03_gate_off_preserves_weights_and_reactivates_and_fit_hold_disjoint():
    sp, learner = _make_trained_pair()
    gate = BlindContextualGate(mode='blind_recent_fit', recent_n=8, decay=0.60, seed=11)

    # Ensure at least one non-old discovered slot (slot_A) exists; if not, register synthetic slot
    s_a = sp.slot_A
    if s_a not in learner.discovered:
        r = sp.relations['A']
        learner.discovered[s_a] = 36
        learner.net.add(s_a)
        w = learner._make_hinge_block(r['k'], r['d'], r['s_dir'], r['th'], r['c'])
        with torch.no_grad():
            learner.net.blocks[str(s_a)].copy_(torch.as_tensor(w))
        learner.discovered_specs[s_a] = dict(k=r['k'], d=r['d'], s_dir=r['s_dir'], th=r['th'], c=r['c'])
        learner.slot_gate[s_a] = 1.0

    w_before = {k: v.detach().clone() for k, v in learner.net.blocks.items()}
    specs_before = {k: dict(v) for k, v in learner.discovered_specs.items()}

    # Switch to 'old' for 16 episodes -> slot_A should turn OFF while weights remain intact
    for n in range(36, 52):
        ep = collect_blind('old', sp.seed + 100 + n * 53, n, sp, length=16)
        learner.observe(ep)
        gate.update(learner, ep_num=n + 1)

    # Safety check 1: weights & specs NOT erased, and slot_A turned OFF during 'old'
    assert learner.slot_gate[s_a] == 0.0, 'Gate failed to turn OFF slot_A during old regime'
    assert str(s_a) in learner.net.blocks
    assert float(learner.net.blocks[str(s_a)].detach().norm()) > 1e-3
    assert s_a in learner.discovered_specs
    # Verify fit/hold disjointness (Safety check 8)
    hold_ids = {e[4] for e in learner.hold}
    for used_ids in gate.audit_fit_only_ids:
        assert set(used_ids).isdisjoint(hold_ids), 'Gate read learner.hold!'

    # Safety check 5: manually force slot_A OFF, then return to 'A' regime -> must reactivate
    learner.slot_gate[s_a] = 0.0
    gate._last_gates[s_a] = 0.0
    for n in range(52, 68):
        ep = collect_blind('A', sp.seed + 100 + n * 53, n, sp, length=16)
        learner.observe(ep)
        gate.update(learner, ep_num=n + 1)

    assert learner.slot_gate[s_a] == 1.0, 'Gate failed to reactivate slot_A upon returning to A regime'
    # Weights still intact for previously discovered relation slots (int(k) >= 5)
    for k in w_before:
        if int(k) >= 5:
            assert k in learner.net.blocks
            assert float(learner.net.blocks[k].detach().norm()) > 1e-6


def test_04_numerical_stability_zero_residual_and_small_samples_and_hysteresis():
    torch.set_num_threads(1)
    sp, learner = _make_trained_pair(seed=2026112206999004)
    s_a = sp.slot_A
    r = sp.relations['A']
    if s_a not in learner.discovered:
        learner.discovered[s_a] = 36
        learner.net.add(s_a)
        w = learner._make_hinge_block(r['k'], r['d'], r['s_dir'], r['th'], r['c'])
        with torch.no_grad():
            learner.net.blocks[str(s_a)].copy_(torch.as_tensor(w))
        learner.discovered_specs[s_a] = dict(k=r['k'], d=r['d'], s_dir=r['s_dir'], th=r['th'], c=r['c'])
    learner.slot_gate[s_a] = 1.0

    # Construct synthetic fit episode where true residual is identically 0.0 (inactive)
    ep = collect_blind('old', sp.seed + 7777, 999, sp, length=16)
    x = ep.histories()
    a = ep.actions
    _, _, target = learner.base.nodes(x, a)
    source = np.roll(target, 1)
    source[0] = -1
    base, _, route = learner.prepare(x, a, source)
    # Make y_actual exactly equal to y_node -> residual identically 0.0
    y_node = learner.gamma[None, :] * x[:, :6] + learner._lut_lookup(x[:, :6], a)
    # Force at least 2 transitions to trigger slot_A with strong active state
    w_a = learner.net.blocks[str(s_a)].detach().numpy()
    x_mod = x.copy()
    route_mod = route.copy()
    x_mod[1, r['k']] = r['s_dir'] * (r['th'] + 0.6)
    x_mod[2, r['k']] = r['s_dir'] * (r['th'] + 0.6)
    route_mod[1, s_a] = 1.0
    route_mod[2, s_a] = 1.0
    y_node_mod = learner.gamma[None, :] * x_mod[:, :6] + learner._lut_lookup(x_mod[:, :6], a)
    learner.ep_base['zero_res_ep'] = base
    zero_ep = (x_mod, a, y_node_mod - base, route_mod, 'zero_res_ep')

    gate = BlindContextualGate(mode='blind_recent_fit', recent_n=1, min_energy=0.005)
    # Save original fit and test zero residual
    orig_fit = learner.fit
    try:
        learner.fit = [zero_ep]
        gate.update(learner, ep_num=100)
        assert np.isfinite(learner.slot_gate[s_a])
        assert learner.slot_gate[s_a] == 0.0, 'Zero residual with strong active prediction must turn gate OFF cleanly'

        # Hysteresis deadzone check: residual = 0.40 * pred (between off_alpha=0.25 and on_alpha=0.55)
        pred_mod = learner._eval_block(x_mod, w_a)
        ambig_ep = (x_mod, a, (y_node_mod + 0.40 * pred_mod) - base, route_mod, 'zero_res_ep')
        learner.fit = [ambig_ep]
        # Starting from 0.0 -> should stay 0.0
        learner.slot_gate[s_a] = 0.0
        gate._last_gates[s_a] = 0.0
        gate.update(learner, ep_num=101)
        assert learner.slot_gate[s_a] == 0.0, 'Hysteresis failed: flipped ON in deadzone'
        # Starting from 1.0 -> should stay 1.0
        learner.slot_gate[s_a] = 1.0
        gate._last_gates[s_a] = 1.0
        gate.update(learner, ep_num=102)
        assert learner.slot_gate[s_a] == 1.0, 'Hysteresis failed: flipped OFF in deadzone'

        # Tiny-energy sample check (Safety check 3): pred barely above threshold with tiny energy < min_energy
        gate_strict = BlindContextualGate(mode='blind_recent_fit', recent_n=1, min_energy=50.0)
        learner.slot_gate[s_a] = 1.0
        gate_strict._last_gates[s_a] = 1.0
        learner.fit = [zero_ep]
        gate_strict.update(learner, ep_num=103)
        assert learner.slot_gate[s_a] == 1.0, 'Insufficient energy should not flip gate'
    finally:
        learner.fit = orig_fit


def test_05_planning_scope_and_checkpoint_roundtrip():
    sp, learner = _make_trained_pair(seed=2026112206999005)
    gate = BlindContextualGate(mode='blind_recent_fit', seed=5)
    for n in range(36, 48):
        ep = collect_blind('old', sp.seed + 100 + n * 53, n, sp, length=16)
        learner.observe(ep)
        gate.update(learner, ep_num=n + 1)

    # Safety check 7: planning_gate_mode='always_on' matches learner.rollout_sequences identically
    ep_eval = collect_blind('ABC', sp.seed + 8888, 998, sp, length=8)
    h0 = ep_eval.histories()[0]
    seq = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]], dtype=np.int64)
    p_orig = learner.rollout_sequences(h0, seq, source=-1)
    p_wrap = rollout_sequences_gated(learner, h0, seq, source=-1, gate_override=None)
    np.testing.assert_allclose(p_orig, p_wrap, atol=1e-7)
    a_always, fb = choose_with_gate(learner, h0, 3, 2, 0.5, source=-1, planning_gate_mode='always_on')
    assert 0 <= a_always < 5 and not fb

    # Safety check 9: checkpoint save/restore preserves slot_gate and predictions bit-for-bit
    x, a = ep_eval.histories(), ep_eval.actions
    _, targets = learner.predict(x, a, np.full(len(a), -1))
    source = np.roll(targets, 1)
    source[0] = -1
    pred_before, _ = learner.predict(x, a, source)
    gates_before = dict(learner.slot_gate)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / 'test_gate_ckpt.pt'
        save(ckpt, dict(learner=learner, gate_state=gate.get_state()))
        loaded = restore(ckpt)
        l_restored = loaded['learner']
        assert dict(l_restored.slot_gate) == gates_before
        pred_after, _ = l_restored.predict(x, a, source)
        np.testing.assert_allclose(pred_before, pred_after, atol=1e-7)


def test_06_context_probe_explorer_zero_self_and_blind():
    from tools.v104_experiment import _collect_step_by_step
    sp, learner = _make_trained_pair(seed=2026112206999006)
    gate = BlindContextualGate(mode='blind_recent_fit', recent_n=4, decay=0.40, act_thresh=0.05, min_energy=0.003, cadence=1)
    exp = ContextProbeExplorer(gate, seed=sp.seed)
    self_cnt = 0
    for n in range(36, 48):
        ep, _, _ = _collect_step_by_step('old', sp.seed + 100 + n * 53, n, sp, learner, exp, length=16)
        self_cnt += int(np.sum(ep.actions[1:] == ep.actions[:-1]))
        learner.observe(ep)
        gate.update(learner, ep_num=n + 1)
    assert self_cnt == 0, f'ContextProbeExplorer emitted {self_cnt} self-transitions!'
    hold_ids = {e[4] for e in learner.hold}
    for used_ids in gate.audit_fit_only_ids:
        assert set(used_ids).isdisjoint(hold_ids)

