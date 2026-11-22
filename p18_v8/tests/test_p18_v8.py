"""Unit, stabilization, subprocess-IPC, and E2 measurement contract tests for P18-v8."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from p18_self_inquiry.worlds import ProceduralInquiryWorld, canonical_digest
from p18_v7.adversarial_nulls import AdversarialNullWorld
from p18_v8.core_v8_1 import SelfInquiryCoreV8, deliver_question_v8
from p18_v8.core_worker_ipc_v8 import SubprocessCoreClientV8
from p18_v8.e2_contract import (
    E2_CONTROL_ARMS,
    E2_PROVENANCE_TAGS,
    E2_STATUS,
    E2_WORLD_KINDS,
    E2MultiVarWorld,
    compute_best_oracle_1d_ceiling,
    get_e2_measurement_contract,
)
from p18_v8.runner_v8 import audit_v8_core_no_leakage

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_DIRECTIVE_KEYS = {"needed_sides", "focus_sensor", "focus_cut", "interventions", "recommended_action"}


def test_v8_static_ast_no_leakage() -> None:
    audit = audit_v8_core_no_leakage(REPO_ROOT / "p18_v8/core_v8_1.py")
    assert audit["clean"], f"AST leakage violation: {audit['violations']}"


def test_v8_local_cut_calibration_fixes_boundary_without_incrementing_revision() -> None:
    """An active rule with slight initial cut error calibrates in-place without spurious CONTESTED/revision."""
    c = SelfInquiryCoreV8(width=6, actions=6)
    # Seed 10 clean historical points from true law: y[1] = 0.85 * x[1] + (+0.5 if x[0] >= 0.15 else -0.5)
    for step, x0 in enumerate((-0.8, -0.6, -0.4, -0.2, 0.0, 0.25, 0.4, 0.6, 0.8, 0.9)):
        obs = [x0, 0.1 * (step - 5), 0.0, 0.0, 0.0, 0.0]
        nxt = [0.85 * v for v in obs]
        nxt[1] = 0.85 * obs[1] + (0.50 if x0 >= 0.15 else -0.50)
        c.samples.append([step, obs, 2, nxt])
    # Rule learned slightly off cut=0.05 instead of 0.15
    c.knowledge["2:1"] = {
        "id": "H_s0", "kind": "threshold_split", "action": 2, "target": 1, "sensor": 0,
        "cut": 0.05, "cut_bracket": [0.0, 0.25], "delta": [-0.50, 0.50],
        "slope": 0.85, "intercept": 0.0, "status": "ACTIVE", "revision": 1,
        "counterexamples": [], "recent_flags": [],
    }
    c.revision = 1
    # Now observe a point at x0 = 0.10 (between learned cut 0.05 and true cut 0.15!)
    obs_new = [0.10, 0.2, 0.0, 0.0, 0.0, 0.0]
    nxt_new = [0.85 * v for v in obs_new]
    nxt_new[1] = 0.85 * obs_new[1] - 0.50
    c.prepare(obs_new, step=10, generate=False)
    c.act(policy="E", draw=2, effective=None)
    u = c.observe(nxt_new)
    assert c.local_calibrations == 1
    assert c.knowledge["2:1"]["status"] == "ACTIVE"
    assert c.knowledge["2:1"]["revision"] == 1
    assert c.knowledge["2:1"]["cut"] > 0.10
    assert u["counterexamples"] == []


def test_v8_real_shift_is_not_swallowed_by_local_calibration() -> None:
    """When true regime actually shifted (pre-shift vs post-shift conflict), local calibration MUST reject & flag CE."""
    c = SelfInquiryCoreV8(width=6, actions=6)
    for step, x0 in enumerate((-0.8, -0.6, -0.4, -0.2, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9)):
        obs = [x0, 0.0, 0.0, 0.0, 0.0, 0.0]
        nxt = [0.85 * v for v in obs]
        nxt[1] = 0.85 * obs[1] + (0.50 if x0 >= 0.0 else -0.50)
        c.samples.append([step, obs, 2, nxt])
    c.knowledge["2:1"] = {
        "id": "H_s0", "kind": "threshold_split", "action": 2, "target": 1, "sensor": 0,
        "cut": 0.0, "cut_bracket": [-0.2, 0.1], "delta": [-0.50, 0.50],
        "slope": 0.85, "intercept": 0.0, "status": "ACTIVE", "revision": 1,
        "counterexamples": [], "recent_flags": [],
    }
    # Now regime shifts: even at x0 = 0.08 (inside narrow band!), pooled history has conflicting point at x0=0.1 -> MUST flag CE!
    obs_sh = [0.35, 0.0, 0.0, 0.0, 0.0, 0.0]
    nxt_sh = [0.85 * v for v in obs_sh]
    nxt_sh[1] = -0.50  # inverted!
    c.prepare(obs_sh, step=10, generate=False)
    c.act(policy="E", draw=2, effective=None)
    u = c.observe(nxt_sh)
    assert c.local_calibrations == 0
    assert len(u["counterexamples"]) == 1


def test_v8_directive_free_and_subprocess_ipc_bit_exact() -> None:
    w1 = ProceduralInquiryWorld(959001, include_noise_trap=True, obs_noise_std=0.012)
    w2 = w1.clone()
    c1 = SelfInquiryCoreV8(w1.WIDTH, w1.ACTIONS)
    with SubprocessCoreClientV8(w2.WIDTH, w2.ACTIONS, core_version="v8_1") as client:
        mod = client.audit_modules()
        assert mod["isolated"] and not mod["forbidden_modules_loaded"]
        with pytest.raises(ValueError):
            client.call({"cmd": "prepare", "obs": [0.0] * 6, "step": 0, "hidden_laws": {}})
        obs1 = w1.reset(unbiased=False)
        obs2 = w2.reset(unbiased=False)
        for st in range(35):
            if st > 0 and st % 10 == 0:
                obs1 = w1.reset(unbiased=False)
                obs2 = w2.reset(unbiased=False)
            p1 = c1.prepare(obs1, step=st, generate=True)
            for q in p1["questions"]:
                assert not FORBIDDEN_DIRECTIVE_KEYS.intersection(q.keys())
            p2 = client.prepare(obs2, step=st, generate=True)
            e1, _ = deliver_question_v8("A", p1, st, w1.WIDTH, w1.ACTIONS)
            e2, _ = deliver_question_v8("A", p2, st, w2.WIDTH, w2.ACTIONS)
            d1 = c1.act(policy="A", draw=st % w1.ACTIONS, effective=e1)
            d2 = client.act(policy="A", draw=st % w2.ACTIONS, effective=e2)
            assert d1["action"] == d2["action"]
            obs1 = w1.step(d1["action"])
            obs2 = w2.step(d2["action"])
            c1.observe(obs1)
            client.observe(obs2)
        assert canonical_digest(c1.checkpoint()) == canonical_digest(client.checkpoint())


def test_v8_checkpoint_restore_bit_exact() -> None:
    w = ProceduralInquiryWorld(959002, include_noise_trap=True, obs_noise_std=0.012)
    c = SelfInquiryCoreV8(w.WIDTH, w.ACTIONS)
    obs = w.reset(unbiased=False)
    for st in range(30):
        if st > 0 and st % 10 == 0:
            obs = w.reset(unbiased=False)
        p = c.prepare(obs, step=st, generate=True)
        e, _ = deliver_question_v8("A", p, st, w.WIDTH, w.ACTIONS)
        d = c.act(policy="A", draw=st % w.ACTIONS, effective=e)
        obs = w.step(d["action"])
        c.observe(obs)
    ckpt = c.checkpoint()
    c2 = SelfInquiryCoreV8.restore(copy.deepcopy(ckpt))
    assert canonical_digest(ckpt) == canonical_digest(c2.checkpoint())


def test_e2_contract_xor_and_bilinear_exceed_1d_ceiling() -> None:
    """Verify E2 measurement contract: XOR and Bilinear worlds cannot be solved by any 1D threshold!"""
    contract = get_e2_measurement_contract()
    assert contract["status"] == E2_STATUS
    assert len(E2_CONTROL_ARMS) == 4
    assert "CORE_RESIDUAL_COMPOSITE_SYNTHESIS" in E2_PROVENANCE_TAGS

    # Simple 1D control world MUST have near-zero 1D ceiling
    w_1d = E2MultiVarWorld(959501, "E2_SIMPLE_1D_CONTROL", obs_noise_std=0.0)
    c_1d = compute_best_oracle_1d_ceiling(w_1d, w_1d.generate_balanced_heldout(n_states=80))
    assert c_1d < 0.02, f"Simple 1D world should be solved by 1D ceiling, got {c_1d}"

    # Pure XOR world MUST leave massive residual MSE (> 0.25) for ANY 1D threshold!
    w_xor = E2MultiVarWorld(959502, "E2_XOR_INTERACTION", obs_noise_std=0.0)
    c_xor = compute_best_oracle_1d_ceiling(w_xor, w_xor.generate_balanced_heldout(n_states=80))
    assert c_xor > 0.25, f"XOR world should defeat any 1D threshold ceiling, got {c_xor}"

    # Bilinear product world MUST leave substantial residual MSE (> 0.10) for ANY 1D threshold!
    w_bil = E2MultiVarWorld(959503, "E2_BILINEAR_PRODUCT", obs_noise_std=0.0)
    c_bil = compute_best_oracle_1d_ceiling(w_bil, w_bil.generate_balanced_heldout(n_states=80))
    assert c_bil > 0.10, f"Bilinear world should defeat any 1D threshold ceiling, got {c_bil}"
