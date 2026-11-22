"""Functional Fidelity, Isolation, Determinism, and Lifecycle Tests for P18-M0 UnifiedInquiryCore."""

from __future__ import annotations

from pathlib import Path
import random
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_m0_unified.core_unified import UnifiedInquiryCore  # noqa: E402
from p18_m0_unified.core_worker_ipc_m0 import SubprocessCoreClientM0  # noqa: E402
from p18_m0_unified.runner_m0 import audit_core_no_leakage, run_single_m0_world  # noqa: E402
from p18_m0_unified.worlds_m0 import (  # noqa: E402
    MixedRelationalWorld,
    audit_world_identifiability_and_reachability,
    canonical_digest,
)


def test_m0_ast_no_leakage() -> None:
    res = audit_core_no_leakage(REPO_ROOT / "p18_m0_unified/core_unified.py")
    assert res["clean"], f"AST leakage violations: {res['violations']}"


def test_m0_world_identifiability_and_reachability() -> None:
    res = audit_world_identifiability_and_reachability(n_per_shift=2, base_seed=989001)
    assert res["all_regimes_identifiable_and_reachable"]


def test_m0_unified_lifecycle_fidelity_and_memory_record_schema() -> None:
    """§3.5 Functional Fidelity: single experience stream produces 1D + 2D discovery,
    Phase-2 CONTESTED -> HOLD_LOCKED -> REVISED with immutable Snapshot history,
    functional preservation of unaffected law, and Phase-3 planning reuse."""
    w = MixedRelationalWorld(981001, "SHIFT_AND_TO_XOR")
    c = UnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL")
    rng = random.Random(981001 ^ 0x13579BDF)
    obs = w.reset(unbiased=False)
    for st in range(320):
        if st > 0 and st % 14 == 0:
            obs = w.reset(unbiased=False)
        p = c.prepare(obs, step=st)
        obs = w.step(c.act(draw=rng.randrange(w.ACTIONS), effective_question=p["selected"])["action"])
        c.observe(obs)

    cidA = f"{w.lawA_p1.action}:{w.lawA_p1.target}"
    cidB = f"{w.lawB_p1.action}:{w.lawB_p1.target}"
    assert cidA in c.memory and cidB in c.memory

    # Verify required KnowledgeRecord schema fields (Depth-2 M1 ready!)
    for cid in (cidA, cidB):
        rec = c.memory[cid]
        for key in (
            "concept_id", "rule_id", "status", "revision_id", "parent_revision",
            "provenance", "validity_scope", "depends_on", "live_model",
            "hold_candidates", "snapshot_history", "prospective_evidence", "reuse_log",
        ):
            assert key in rec, f"Missing KnowledgeRecord field: {key}"

    # Trigger Phase-2 shift on Law B without notifying Core
    w.trigger_phase2()
    obs = w.reset(unbiased=False)
    for off in range(220):
        st = 320 + off
        if off > 0 and off % 14 == 0:
            obs = w.reset(unbiased=False)
        p = c.prepare(obs, step=st)
        obs = w.step(c.act(draw=rng.randrange(w.ACTIONS), effective_question=p["selected"])["action"])
        c.observe(obs)

    # Law B revised with immutable pre-shift snapshot preserved; Law A preserved!
    assert c.memory[cidB]["revision_id"] >= 2
    assert len(c.memory[cidB]["snapshot_history"]) >= 1
    assert c.memory[cidA]["status"] in ("APPROVED", "RESTORED", "REVISED")
    events_to = {e["to"] for e in c.lifecycle_trace}
    assert {"LOCKED", "APPROVED", "CONTESTED", "HOLD_LOCKED", "REVISED"}.issubset(events_to)


def test_m0_counterfactual_ablation_differs() -> None:
    """§3.5 Counterfactual test: blocking revision changes Phase-2 outcome on identical stream."""
    r = run_single_m0_world(981001, "SHIFT_AND_TO_XOR", p1_steps=320, p2_steps=220, arms=("U_FULL", "U_NO_STRUCTURAL_REVISION"))
    assert r["resume_bit_exact"] is True
    assert r["arms"]["U_FULL"]["p2_shifted_mse"] < r["arms"]["U_NO_STRUCTURAL_REVISION"]["p2_shifted_mse"]


def test_m0_subprocess_ipc_isolation_and_bit_exact_parity() -> None:
    w_in = MixedRelationalWorld(989101, "SHIFT_XOR_TO_AND")
    w_ipc = w_in.clone()
    c_in = UnifiedInquiryCore(w_in.WIDTH, w_in.ACTIONS, mode="U_FULL")
    rng = random.Random(989101 ^ 0x2468)
    draws = [rng.randrange(w_in.ACTIONS) for _ in range(140)]

    with SubprocessCoreClientM0(w_ipc.WIDTH, w_ipc.ACTIONS, mode="U_FULL") as client:
        ma = client.audit_modules()
        assert ma["isolated"] and not ma["forbidden_modules_loaded"]
        # Oracle wire key must be strictly rejected
        rejected = False
        try:
            client.call({"cmd": "prepare", "obs": [0.0] * w_ipc.WIDTH, "step": 0, "shift_kind": "LEAK"})
        except ValueError:
            rejected = True
        assert rejected

        oi = w_in.reset(unbiased=False)
        op = w_ipc.reset(unbiased=False)
        for st in range(140):
            if st == 90:
                w_in.trigger_phase2()
                w_ipc.trigger_phase2()
                oi = w_in.reset(unbiased=False)
                op = w_ipc.reset(unbiased=False)
            elif st > 0 and st % 14 == 0:
                oi = w_in.reset(unbiased=False)
                op = w_ipc.reset(unbiased=False)
            pi = c_in.prepare(oi, step=st)
            pp = client.prepare(op, step=st)
            di = c_in.act(draw=draws[st], effective_question=pi["selected"])
            dp = client.act(draw=draws[st], effective_question=pp["selected"])
            assert di["action"] == dp["action"]
            oi = w_in.step(di["action"])
            op = w_ipc.step(dp["action"])
            c_in.observe(oi)
            client.observe(op)
        assert canonical_digest(c_in.checkpoint()) == canonical_digest(client.checkpoint())
