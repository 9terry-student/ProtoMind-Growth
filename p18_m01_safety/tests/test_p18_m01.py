"""Safety, Epistemic Separation, Non-Regression, and IPC Isolation Tests for P18-M0.1."""

from __future__ import annotations

from pathlib import Path
import random
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_m0_unified.runner_m0 import audit_core_no_leakage  # noqa: E402
from p18_m0_unified.worlds_m0 import MixedRelationalWorld, canonical_digest  # noqa: E402
from p18_m01_safety.core_m01 import (  # noqa: E402
    EPISTEMIC_CAUSAL,
    EPISTEMIC_PREDICTIVE_ONLY,
    SafeUnifiedInquiryCore,
)
from p18_m01_safety.core_worker_ipc_m01 import SubprocessCoreClientM01  # noqa: E402
from p18_m01_safety.hard_negatives_m01 import HardNegativeWorldM01  # noqa: E402


def test_m01_ast_no_leakage() -> None:
    res = audit_core_no_leakage(REPO_ROOT / "p18_m01_safety/core_m01.py")
    assert res["clean"], f"AST leakage: {res['violations']}"


def test_m01_blocks_corrupted_1d_strawman_on_selection_bias() -> None:
    """Forensic regression test: SafeUnifiedInquiryCore C3_SAFE_FULL rejects the exact
    corrupted-1D strawman mechanism on ADV_SELECTION_BIAS without halting candidate search."""
    w = HardNegativeWorldM01(999001, "HN1_ADV_SELECTION_BIAS")
    c = SafeUnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL", gate_preset="C3_SAFE_FULL")
    rng = random.Random(999001 ^ 0xBEEFCAFE)
    obs = w.reset(unbiased=False)
    for st in range(220):
        if st > 0 and st % 14 == 0:
            obs = w.reset(unbiased=False)
        p = c.prepare(obs, step=st)
        obs = w.step(c.act(draw=rng.randrange(w.ACTIONS), effective_question=p["selected"])["action"])
        c.observe(obs)
    fp_2d = [
        r for r in c.memory.values()
        if r["status"] != "RETRACTED" and r["live_model"] is not None and r["live_model"]["op"] in ("PARTITION_2D", "PRODUCT_2D")
    ]
    assert len(fp_2d) == 0


def test_m01_separates_confounded_passive_as_predictive_only() -> None:
    """§2 A2 / S4: Confounded passive sensors (HN5) must NEVER enter CAUSAL_VERIFIED Live memory."""
    w = HardNegativeWorldM01(999101, "HN5_CONFOUNDED_PRED_VS_CAUSAL")
    c = SafeUnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL", gate_preset="C3_SAFE_FULL")
    rng = random.Random(999101 ^ 0xBEEFCAFE)
    obs = w.reset(unbiased=False)
    for st in range(220):
        if st > 0 and st % 14 == 0:
            obs = w.reset(unbiased=False)
        p = c.prepare(obs, step=st)
        obs = w.step(c.act(draw=rng.randrange(w.ACTIONS), effective_question=p["selected"])["action"])
        c.observe(obs)
    # Zero false causal Live promotions on passive confounded sensors!
    causal_live = [r for r in c.memory.values() if r["status"] != "RETRACTED" and r["live_model"] is not None]
    assert len(causal_live) == 0
    for pr in c.predictive_only_records.values():
        assert pr["epistemic_class"] == EPISTEMIC_PREDICTIVE_ONLY


def test_m01_causal_verified_tag_and_bit_exact_resume() -> None:
    w = MixedRelationalWorld(999201, "SHIFT_AND_TO_XOR")
    c = SafeUnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL", gate_preset="C3_SAFE_FULL")
    rng = random.Random(999201 ^ 0x13579BDF)
    obs = w.reset(unbiased=False)
    for st in range(320):
        if st > 0 and st % 14 == 0:
            obs = w.reset(unbiased=False)
        p = c.prepare(obs, step=st)
        obs = w.step(c.act(draw=rng.randrange(w.ACTIONS), effective_question=p["selected"])["action"])
        c.observe(obs)
    assert len(c.memory) >= 2
    for rec in c.memory.values():
        assert rec.get("epistemic_class") == EPISTEMIC_CAUSAL
    ckpt = c.checkpoint()
    c2 = SafeUnifiedInquiryCore.restore(ckpt)
    assert canonical_digest(c.checkpoint()) == canonical_digest(c2.checkpoint())


def test_m01_subprocess_ipc_isolation_and_parity() -> None:
    w_in = MixedRelationalWorld(999301, "SHIFT_XOR_TO_AND")
    w_ipc = w_in.clone()
    c_in = SafeUnifiedInquiryCore(w_in.WIDTH, w_in.ACTIONS, mode="U_FULL", gate_preset="C3_SAFE_FULL")
    rng = random.Random(999301 ^ 0x2468)
    draws = [rng.randrange(w_in.ACTIONS) for _ in range(120)]
    with SubprocessCoreClientM01(w_ipc.WIDTH, w_ipc.ACTIONS, mode="U_FULL", gate_preset="C3_SAFE_FULL") as client:
        ma = client.audit_modules()
        assert ma["isolated"] and not ma["forbidden_modules_loaded"]
        rej = False
        try:
            client.call({"cmd": "prepare", "obs": [0.0] * w_ipc.WIDTH, "step": 0, "shift_kind": "LEAK"})
        except ValueError:
            rej = True
        assert rej
        oi = w_in.reset(unbiased=False)
        op = w_ipc.reset(unbiased=False)
        for st in range(120):
            if st > 0 and st % 14 == 0:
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
