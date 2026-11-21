"""Unit, integrity, statistical calibration, and subprocess-IPC isolation tests for P18-v6."""

from __future__ import annotations

import copy
from pathlib import Path
import random

import pytest

from p18_self_inquiry.worlds import NullNoiseWorld, ProceduralInquiryWorld, canonical_digest
from p18_v6.core_v6_3 import (
    SelfInquiryCoreV6,
    deliver_question_v6,
    group_invariant_t_evalue,
)
from p18_v6.core_worker_ipc import SubprocessCoreClient
from p18_v6.runner_v6 import audit_v6_core_no_leakage

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_DIRECTIVE_KEYS = {"needed_sides", "focus_sensor", "focus_cut", "interventions", "recommended_action"}


def test_static_ast_no_oracle_leakage() -> None:
    for fname in ("p18_v6/core_v6_1.py", "p18_v6/core_v6_2.py", "p18_v6/core_v6_3.py"):
        audit = audit_v6_core_no_leakage(REPO_ROOT / fname)
        assert audit["clean"], f"AST leakage violation in {fname}: {audit['violations']}"


def test_questions_are_strictly_directive_free() -> None:
    w = ProceduralInquiryWorld(880001, include_noise_trap=True, obs_noise_std=0.012)
    c = SelfInquiryCoreV6(w.WIDTH, w.ACTIONS)
    obs = w.reset(unbiased=False)
    generated = 0
    for st in range(70):
        if st > 0 and st % 10 == 0:
            obs = w.reset(unbiased=False)
        prep = c.prepare(obs, step=st, generate=True)
        for q in prep["questions"]:
            generated += 1
            leaked = FORBIDDEN_DIRECTIVE_KEYS.intersection(q.keys())
            assert not leaked, f"Directive keys found in generated question: {leaked}"
            assert "competing_hypotheses" in q and len(q["competing_hypotheses"]) >= 2
        eff, _ = deliver_question_v6("A", prep, st, w.WIDTH, w.ACTIONS)
        dec = c.act(policy="A", draw=st % w.ACTIONS, effective=eff)
        obs = w.step(dec["action"])
        c.observe(obs)
    assert generated > 0


def test_h3_form_invariance_and_pure_c2_hypothesis_sensitivity() -> None:
    w = ProceduralInquiryWorld(880002, include_noise_trap=True, obs_noise_std=0.012)
    c = SelfInquiryCoreV6(w.WIDTH, w.ACTIONS)
    obs = w.reset(unbiased=False)
    for st in range(40):
        if st > 0 and st % 10 == 0:
            obs = w.reset(unbiased=False)
        prep = c.prepare(obs, step=st, generate=True)
        eff, _ = deliver_question_v6("A", prep, st, w.WIDTH, w.ACTIONS)
        dec = c.act(policy="A", draw=st % w.ACTIONS, effective=eff)
        obs = w.step(dec["action"])
        c.observe(obs)

    ckpt = c.checkpoint()
    form_diffs = 0
    c2_diffs = 0
    probes = 0
    for p in range(20):
        po = w.reset(unbiased=(p % 2 == 0))
        ca = SelfInquiryCoreV6.restore(copy.deepcopy(ckpt))
        pa = ca.prepare(po, step=40 + p, generate=True)
        if pa["selected"] is None:
            continue
        probes += 1
        eff_a, _ = deliver_question_v6("A", pa, 40 + p, w.WIDTH, w.ACTIONS)
        act_a = ca.act(policy="A", draw=0, effective=eff_a)["action"]

        cf = SelfInquiryCoreV6.restore(copy.deepcopy(ckpt))
        pf = cf.prepare(po, step=40 + p, generate=True)
        eff_f, _ = deliver_question_v6("A_FORM", pf, 40 + p, w.WIDTH, w.ACTIONS)
        act_f = cf.act(policy="A_FORM", draw=0, effective=eff_f)["action"]
        if act_f != act_a:
            form_diffs += 1

        c2 = SelfInquiryCoreV6.restore(copy.deepcopy(ckpt))
        p2 = c2.prepare(po, step=40 + p, generate=True)
        eff_2, st_2 = deliver_question_v6("C2", p2, 40 + p, w.WIDTH, w.ACTIONS)
        assert st_2 == "PURE_HYP_CONTENT_PERTURBED"
        # Verify wrapper fields are strictly unchanged in C2!
        assert eff_2 is not None and eff_a is not None
        assert eff_2["target_action"] == eff_a["target_action"]
        assert eff_2["target_sensor"] == eff_a["target_sensor"]
        assert eff_2["trigger_type"] == eff_a["trigger_type"]
        act_2 = c2.act(policy="C2", draw=0, effective=eff_2)["action"]
        if act_2 != act_a:
            c2_diffs += 1

    assert probes >= 5
    assert form_diffs == 0, f"A_FORM must be strictly 0, got {form_diffs}/{probes}"
    assert c2_diffs > 0, "Pure C2 hypothesis perturbation must causally alter actions"


def test_c1_explicit_no_valid_alt_logging() -> None:
    single_q = {
        "id": "q1",
        "source": "PROTOMIND_CORE_GENERATED",
        "trigger_type": "UNEXPLAINED_STRUCTURE",
        "target_action": 0,
        "target_sensor": 1,
        "competing_hypotheses": [],
    }
    eff, status = deliver_question_v6("C1", {"selected": single_q, "questions": [single_q]}, 10, 6, 6)
    assert eff is None
    assert status == "NO_VALID_ALT_QUESTION"


def test_h1_group_invariant_t_eprocess_null_calibration() -> None:
    """Monte Carlo verification of Ville's inequality under optional stopping on H0: N(0, sigma^2)."""
    rng = random.Random(20261121)
    n_trials = 400
    threshold = 100.0  # alpha = 0.01
    rejections = 0
    for _ in range(n_trials):
        sigma = rng.uniform(0.1, 3.0)
        xs = []
        hit = False
        for _step in range(30):
            xs.append(rng.gauss(0.0, sigma))
            if len(xs) >= 4 and group_invariant_t_evalue(xs, tau=5.5) >= threshold:
                hit = True
                break
        if hit:
            rejections += 1
    # Under exact Ville inequality E[sup E_n >= 100] <= 0.01; on 400 trials <= 12 (3%) with p > 0.9999
    assert rejections <= 12, f"Always-valid t-eprocess exceeded null bound: {rejections}/{n_trials}"


def test_h4_natural_retrieval_modes() -> None:
    c = SelfInquiryCoreV6(width=6, actions=6)
    c.knowledge["1:2"] = {
        "id": "H_s0",
        "kind": "threshold_split",
        "action": 1,
        "target": 2,
        "sensor": 0,
        "cut": 0.0,
        "delta": [-0.5, 0.5],
        "slope": 0.85,
        "intercept": 0.0,
        "status": "ACTIVE",
        "revision": 1,
    }
    norm = c.retrieve_relevant_knowledge([2], mode="NORMAL")
    assert "1:2" in norm and norm["1:2"]["sensor"] == 0
    assert c.retrieve_relevant_knowledge([2], mode="BLOCK") == {}
    wrong = c.retrieve_relevant_knowledge([2], mode="REPLACE_WRONG")
    assert "1:2" in wrong and wrong["1:2"]["sensor"] != 0 and wrong["1:2"]["delta"] == [0.5, -0.5]


def test_bit_exact_checkpoint_resume_determinism() -> None:
    w1 = ProceduralInquiryWorld(880003, include_noise_trap=True, obs_noise_std=0.012)
    c1 = SelfInquiryCoreV6(w1.WIDTH, w1.ACTIONS)
    obs1 = w1.reset(unbiased=False)
    mid_ckpt, mid_w, mid_obs = None, None, None
    for st in range(50):
        if st > 0 and st % 10 == 0:
            obs1 = w1.reset(unbiased=False)
        if st == 22:
            mid_ckpt = c1.checkpoint()
            mid_w = w1.clone()
            mid_obs = list(obs1)
        p = c1.prepare(obs1, step=st, generate=True)
        e, _ = deliver_question_v6("A", p, st, w1.WIDTH, w1.ACTIONS)
        d = c1.act(policy="A", draw=st % w1.ACTIONS, effective=e)
        obs1 = w1.step(d["action"])
        c1.observe(obs1)

    assert mid_ckpt is not None and mid_w is not None and mid_obs is not None
    c2 = SelfInquiryCoreV6.restore(copy.deepcopy(mid_ckpt))
    obs2 = list(mid_obs)
    for st in range(22, 50):
        if st > 0 and st % 10 == 0:
            obs2 = mid_w.reset(unbiased=False)
        p = c2.prepare(obs2, step=st, generate=True)
        e, _ = deliver_question_v6("A", p, st, mid_w.WIDTH, mid_w.ACTIONS)
        d = c2.act(policy="A", draw=st % mid_w.ACTIONS, effective=e)
        obs2 = mid_w.step(d["action"])
        c2.observe(obs2)

    assert canonical_digest(c1.checkpoint()) == canonical_digest(c2.checkpoint())


def test_subprocess_ipc_isolation_and_bit_exact_equivalence() -> None:
    w_in = ProceduralInquiryWorld(880004, include_noise_trap=True, obs_noise_std=0.012)
    w_ipc = w_in.clone()
    c_in = SelfInquiryCoreV6(w_in.WIDTH, w_in.ACTIONS)

    with SubprocessCoreClient(w_ipc.WIDTH, w_ipc.ACTIONS, core_version="v6_3") as client:
        mod_audit = client.audit_modules()
        assert mod_audit["isolated"] is True
        assert mod_audit["forbidden_modules_loaded"] == []

        # Injecting any oracle/evaluator field MUST fail hard on the IPC wire!
        with pytest.raises(ValueError):
            client.call({"cmd": "prepare", "obs": [0.0] * 6, "step": 0, "hidden_laws": {"law1": {}}})
        with pytest.raises(ValueError):
            client.call({"cmd": "observe", "next_obs": [0.0] * 6, "oracle_truth": [1.0]})

        obs_in = w_in.reset(unbiased=False)
        obs_ipc = w_ipc.reset(unbiased=False)
        for st in range(35):
            if st > 0 and st % 10 == 0:
                obs_in = w_in.reset(unbiased=False)
                obs_ipc = w_ipc.reset(unbiased=False)
            p_in = c_in.prepare(obs_in, step=st, generate=True)
            p_ipc = client.prepare(obs_ipc, step=st, generate=True)
            e_in, _ = deliver_question_v6("A", p_in, st, w_in.WIDTH, w_in.ACTIONS)
            e_ipc, _ = deliver_question_v6("A", p_ipc, st, w_ipc.WIDTH, w_ipc.ACTIONS)
            d_in = c_in.act(policy="A", draw=st % w_in.ACTIONS, effective=e_in)
            d_ipc = client.act(policy="A", draw=st % w_ipc.ACTIONS, effective=e_ipc)
            assert d_in["action"] == d_ipc["action"]
            obs_in = w_in.step(d_in["action"])
            obs_ipc = w_ipc.step(d_ipc["action"])
            c_in.observe(obs_in)
            client.observe(obs_ipc)

        assert canonical_digest(c_in.checkpoint()) == canonical_digest(client.checkpoint())


def test_null_noise_world_abstains_with_zero_fp() -> None:
    w = NullNoiseWorld(880101)
    c = SelfInquiryCoreV6(w.WIDTH, w.ACTIONS)
    obs = w.reset()
    q_gen = 0
    for st in range(100):
        if st > 0 and st % 10 == 0:
            obs = w.reset()
        p = c.prepare(obs, step=st, generate=True)
        if p["selected"] is not None:
            q_gen += 1
        e, _ = deliver_question_v6("A", p, st, w.WIDTH, w.ACTIONS)
        d = c.act(policy="A", draw=st % w.ACTIONS, effective=e)
        obs = w.step(d["action"])
        c.observe(obs)
    assert len(c.knowledge) == 0
    assert q_gen < 25
