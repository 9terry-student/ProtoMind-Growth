"""Unit and integrity regression tests for isolated P18 Self-Inquiry Core."""

from __future__ import annotations

import copy
from pathlib import Path
import random
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.core_v1 import SelfInquiryCoreV1, deliver_question_for_arm, digest  # noqa: E402
from p18_self_inquiry.core_v2 import SelfInquiryCoreV2, deliver_question_for_arm as deliver_v2  # noqa: E402
from p18_self_inquiry.runner import audit_core_source_no_leakage, run_single_world_experiment  # noqa: E402
from p18_self_inquiry.worlds import NullNoiseWorld, ProceduralInquiryWorld  # noqa: E402


def test_core_v1_to_v5_static_no_leakage():
    for name in ("core_v1.py", "core_v2.py", "core_v3.py", "core_v4.py", "core_v5.py"):
        audit = audit_core_source_no_leakage(REPO_ROOT / "p18_self_inquiry" / name)
        assert audit["clean"] is True
        assert audit["violations"] == []


def test_core_v1_rejects_invalid_and_nonfinite_inputs():
    core = SelfInquiryCoreV1(width=6, actions=6)
    with pytest.raises(ValueError, match="width mismatch"):
        core.prepare([0.0, 1.0], step=0)
    with pytest.raises(ValueError, match="non-finite"):
        core.prepare([0.0, float("nan"), 0.0, 0.0, 0.0, 0.0], step=0)
    with pytest.raises(ValueError, match="non-finite"):
        core.prepare(["secret_label", 0.0, 0.0, 0.0, 0.0, 0.0], step=0)


def test_core_v1_a_form_invariance_and_a_content_sensitivity():
    world = ProceduralInquiryWorld(seed=990001, include_noise_trap=True)
    core = SelfInquiryCoreV1(width=world.WIDTH, actions=world.ACTIONS)
    obs = world.reset(unbiased=False)
    for step in range(36):
        if step > 0 and step % 10 == 0:
            obs = world.reset(unbiased=False)
        prep = core.prepare(obs, step=step, generate=True)
        eff = deliver_question_for_arm("A", prep, step, world.WIDTH, world.ACTIONS)
        dec = core.act(policy="A", draw=step % 6, effective=eff)
        obs = world.step(dec["action"])
        core.observe(obs)

    ckpt = core.checkpoint()
    form_diffs = 0
    content_diffs = 0
    probes = 0
    for idx in range(12):
        o = world.reset(unbiased=(idx % 2 == 0))
        c0 = SelfInquiryCoreV1.restore(copy.deepcopy(ckpt))
        p0 = c0.prepare(o, step=40 + idx, generate=True)
        if p0["selected"] is None:
            continue
        probes += 1
        a_res = c0.act(policy="A", draw=idx % 6, effective=deliver_question_for_arm("A", p0, 40 + idx, 6, 6))

        c_form = SelfInquiryCoreV1.restore(copy.deepcopy(ckpt))
        p_form = c_form.prepare(o, step=40 + idx, generate=True)
        f_res = c_form.act(policy="A_FORM", draw=idx % 6, effective=deliver_question_for_arm("A_FORM", p_form, 40 + idx, 6, 6))
        if f_res["action"] != a_res["action"]:
            form_diffs += 1

        c_cont = SelfInquiryCoreV1.restore(copy.deepcopy(ckpt))
        p_cont = c_cont.prepare(o, step=40 + idx, generate=True)
        k_res = c_cont.act(policy="A_CONTENT", draw=idx % 6, effective=deliver_question_for_arm("A_CONTENT", p_cont, 40 + idx, 6, 6))
        if k_res["action"] != a_res["action"]:
            content_diffs += 1

    assert probes > 0
    assert form_diffs == 0, "A_FORM must be 100% action-invariant to key/list order and wording"
    assert content_diffs > 0, "A_CONTENT must causally alter action choice when competing content changes"


def test_core_v1_checkpoint_interrupt_resume_bit_exact():
    res = run_single_world_experiment(
        seed=990002,
        core_version="v1",
        phase1_steps=60,
        phase2_steps=20,
        arms=("A",),
        record_full_trace=True,
    )
    assert res["determinism_check"]["bit_exact_match"] is True
    assert res["trace_chain_len"] == 80
    # Verify cryptographic hash chain integrity of trace
    chain = res["trace_chain"]
    prev = "0" * 64
    for ev in chain:
        claimed = ev["event_sha256"]
        body = {k: v for k, v in ev.items() if k != "event_sha256"}
        assert body["previous_hash"] == prev
        assert digest(body) == claimed
        prev = claimed


def test_null_noise_world_low_false_positives():
    w = NullNoiseWorld(seed=990003)
    c = SelfInquiryCoreV1(width=w.WIDTH, actions=w.ACTIONS)
    obs = w.reset()
    for s in range(80):
        if s > 0 and s % 10 == 0:
            obs = w.reset()
        prep = c.prepare(obs, step=s, generate=True)
        eff = deliver_question_for_arm("A", prep, s, w.WIDTH, w.ACTIONS)
        dec = c.act(policy="A", draw=s % w.ACTIONS, effective=eff)
        obs = w.step(dec["action"])
        c.observe(obs)
    assert len(c.knowledge) == 0


@pytest.mark.parametrize("core_version", ["v2", "v3", "v4", "v5"])
def test_core_a_form_invariance_a_content_sensitivity_and_determinism(core_version):
    res = run_single_world_experiment(
        seed=990004,
        core_version=core_version,
        phase1_steps=70,
        phase2_steps=30,
        arms=("A",),
        record_full_trace=True,
    )
    assert res["determinism_check"]["bit_exact_match"] is True
    rq2 = res["paired_rq2"]
    assert rq2["valid_probes"] > 0
    assert rq2["action_diffs_from_A"]["A_FORM"] == 0
    assert rq2["action_diffs_from_A"]["A_CONTENT"] > 0
    # Verify cryptographic hash chain integrity of v2 trace
    prev = "0" * 64
    for ev in res["trace_chain"]:
        claimed = ev["event_sha256"]
        body = {k: v for k, v in ev.items() if k != "event_sha256"}
        assert body["previous_hash"] == prev
        assert digest(body) == claimed
        prev = claimed

