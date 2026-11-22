"""Unit & Integrity Tests for P18-v9 / E2 Autonomous Representation Synthesis."""

from __future__ import annotations

from pathlib import Path
import random

from p18_v9_e2.core_e2 import (
    HUMAN_PRIOR_GRAMMAR_DISCLOSURE,
    PROVENANCE_CORE_SYNTHESIS,
    E2SynthesisCore,
    deliver_question_e2,
)
from p18_v9_e2.core_worker_ipc_e2 import SubprocessCoreClientE2
from p18_v9_e2.e2_world import (
    E2World,
    canonical_digest,
    compute_theoretical_oracle_1d_bayes_mse,
    compute_three_way_1d_baselines,
)
from p18_v9_e2.runner_e2 import audit_e2_core_no_leakage, run_single_e2_world

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_phase_a_exact_three_way_1d_oracle_baselines() -> None:
    w_1d = E2World(969001, "E2_SIMPLE_1D_CONTROL")
    b_1d = compute_three_way_1d_baselines(w_1d, w_1d.generate_heldout_splits(n_uniform_train=200, n_uniform_eval=150, n_balanced_eval=120))
    assert b_1d["3_theoretical_oracle_1d_bayes"]["balanced_dist"] == 0.0
    assert b_1d["1_empirical_exact_1d_in_sample"]["balanced_eval_best_step_1d"] < 1e-6

    w_xor = E2World(969002, "E2_XOR_INTERACTION")
    b_xor = compute_three_way_1d_baselines(w_xor, w_xor.generate_heldout_splits(n_uniform_train=200, n_uniform_eval=150, n_balanced_eval=120))
    m = w_xor.evaluator_spec()["magnitude"]
    assert abs(b_xor["3_theoretical_oracle_1d_bayes"]["balanced_dist"] - m * m) < 1e-5
    assert abs(compute_theoretical_oracle_1d_bayes_mse(w_xor, distribution="balanced") - m * m) < 1e-5

    w_and = E2World(969003, "E2_CONJUNCTION_AND")
    m_and = w_and.evaluator_spec()["magnitude"]
    expected_and = 0.5 * ((0.675 * m_and) ** 2)
    assert abs(compute_theoretical_oracle_1d_bayes_mse(w_and, distribution="balanced") - expected_and) < 1e-5


def test_e2_static_ast_no_leakage() -> None:
    audit = audit_e2_core_no_leakage(REPO_ROOT / "p18_v9_e2/core_e2.py")
    assert audit["clean"], f"AST leakage violations: {audit['violations']}"


def test_e2_subprocess_ipc_isolation_and_bit_exact() -> None:
    seed = 969010
    w_in = E2World(seed, "E2_XOR_INTERACTION")
    w_ipc = w_in.clone()
    c_in = E2SynthesisCore(w_in.WIDTH, w_in.ACTIONS, arm="E2_A2_CORE_SYNTHESIS")
    rng = random.Random(seed ^ 0x424242)
    draws = [rng.randrange(w_in.ACTIONS) for _ in range(120)]

    with SubprocessCoreClientE2(w_ipc.WIDTH, w_ipc.ACTIONS, arm="E2_A2_CORE_SYNTHESIS") as client:
        mod_audit = client.audit_modules()
        assert mod_audit["isolated"] is True
        assert mod_audit["forbidden_modules_loaded"] == []

        # Inject forbidden oracle field -> must be rejected at wire boundary!
        rejected = False
        try:
            client.call({"cmd": "prepare", "obs": [0.0] * w_ipc.WIDTH, "step": 0, "evaluator_spec": {"kind": "XOR"}})
        except ValueError:
            rejected = True
        assert rejected is True

        obs_in = w_in.reset(unbiased=False)
        obs_ipc = w_ipc.reset(unbiased=False)
        for st in range(120):
            if st > 0 and st % 14 == 0:
                obs_in = w_in.reset(unbiased=False)
                obs_ipc = w_ipc.reset(unbiased=False)
            p_in = c_in.prepare(obs_in, step=st)
            p_ipc = client.prepare(obs_ipc, step=st)
            q_in, _ = deliver_question_e2("A2", p_in, st, w_in.WIDTH, w_in.ACTIONS)
            q_ipc, _ = deliver_question_e2("A2", p_ipc, st, w_ipc.WIDTH, w_ipc.ACTIONS)
            d_in = c_in.act(draw=draws[st], effective_question=q_in)
            d_ipc = client.act(draw=draws[st], effective_question=q_ipc)
            assert d_in["action"] == d_ipc["action"]
            obs_in = w_in.step(d_in["action"])
            obs_ipc = w_ipc.step(d_ipc["action"])
            c_in.observe(obs_in)
            client.observe(obs_ipc)

        assert canonical_digest(c_in.checkpoint()) == canonical_digest(client.checkpoint())


def test_e2_synthesis_determinism_h2_and_provenance() -> None:
    r = run_single_e2_world(969020, "E2_CONJUNCTION_AND", steps=220, arms=("E2_A2_CORE_SYNTHESIS",), record_trace=True)
    assert r["determinism_resume"]["bit_exact_match"] is True
    if r["paired_h2"] and r["paired_h2"]["valid_probes"] > 0:
        assert r["paired_h2"]["a2_form_diff_rate"] == 0.0
    rule = r["arms"]["E2_A2_CORE_SYNTHESIS"]["approved_rule_summary"]
    if rule is not None and rule["op"] in ("PARTITION_2D", "PRODUCT_2D"):
        assert rule["provenance_tag"] == PROVENANCE_CORE_SYNTHESIS
        assert rule["human_prior_grammar"] == HUMAN_PRIOR_GRAMMAR_DISCLOSURE


def test_e2_false_complexity_and_null_suppression() -> None:
    r_1d = run_single_e2_world(969030, "E2_SIMPLE_1D_CONTROL", steps=220, arms=("E2_A2_CORE_SYNTHESIS",))
    a2_1d = r_1d["arms"]["E2_A2_CORE_SYNTHESIS"]
    assert a2_1d["false_2d_complexity"] is False
    assert a2_1d["fp_2d_count"] == 0

    r_null = run_single_e2_world(969031, "E2_NULL_NOISE_CONTROL", steps=220, arms=("E2_A2_CORE_SYNTHESIS",))
    a2_null = r_null["arms"]["E2_A2_CORE_SYNTHESIS"]
    assert a2_null["fp_any_count"] == 0
    assert a2_null["fp_2d_count"] == 0
