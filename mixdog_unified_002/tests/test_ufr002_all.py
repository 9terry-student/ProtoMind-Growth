from __future__ import annotations

"""Unit, P0 Information-Boundary, Ledger Safety, and 0-Step G-MIXDOG-03 Contract Tests for UFR-002."""

import ast
import json
from pathlib import Path
import numpy as np
import pytest
import torch

from mixdog_unified_002.core import (
    CellKind,
    CellStatus,
    ConceptCell,
    ConceptCellLibrary,
    ContinuousSpectralMetricLearner,
    DeficitAction,
    GradientAuthorityLedger,
    GradientAuthorizationError,
    HeterogeneousFFL,
    NOUSESLSCore,
    NeuralESLSG3,
    OWNER_GROUNDED,
    OWNER_LIVE_TILT,
    OWNER_Y_READOUT,
    UniformIsotropicMLLearner,
    build_causal_attribution_hypotheses,
    diagnose_and_revise_dag,
    diagnose_structural_deficit,
    estimate_canonical_innovation_spectrum,
    extract_era_concept_cell,
    select_active_inquiry_actions,
    synthesize_composed_learner,
)
from mixdog_unified_002.eval import (
    ActionCoupledInquiryEnv,
    generate_deficit_world,
    generate_spectral_world,
)
from mixdog_unified_002.core.gradient_ledger import LedgerSummary
from mixdog_unified_002.eval.neural_baselines_g3 import TunedResidualGRUBaselineG3
from mixdog_unified_002.experiments.run_g_mixdog_03 import (
    _verify_committed_root_artifacts,
    evaluate_g3_verdicts,
    run_dry_run_contract,
)

PKG_ROOT = Path(__file__).resolve().parents[1]


def test_p0_core_never_imports_eval_or_experiments() -> None:
    """P0 information-boundary static AST gate: core/ must never reference eval/ or experiments/ (incl. relative)."""
    core_dir = PKG_ROOT / "core"
    forbidden = ("eval", "experiments")
    for py_file in sorted(core_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    assert not any(p in forbidden for p in parts), f"P0 violation in {py_file.name}: import {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod_parts = node.module.split(".") if node.module else []
                alias_names = [a.name for a in node.names]
                assert not any(p in forbidden for p in mod_parts), f"P0 violation in {py_file.name}: from {node.module}"
                if node.level > 0:
                    assert not any(a in forbidden for a in alias_names), f"P0 relative violation in {py_file.name}: {alias_names}"


def test_gl_and_orthogonal_invariance_contracts() -> None:
    """Verify Theorem U2-M1 exact GL(d) invariance and Counterexample U2-C1 exact O(d) isotropic invariance."""
    w = generate_spectral_world(997901)
    X_u = np.hstack([w.O_unsup, w.A_unsup])
    W_e1, _, _, _ = np.linalg.lstsq(X_u, w.O_next_era1, rcond=None)
    resid = w.O_next_era2 - X_u @ W_e1

    b1 = estimate_canonical_innovation_spectrum(w.O_unsup, resid)
    b2 = estimate_canonical_innovation_spectrum(w.O_unsup @ w.G_gl.T, resid)
    assert np.max(np.abs(b1.lambdas - b2.lambdas)) < 1e-10

    p1 = ContinuousSpectralMetricLearner(b1).fit(w.O_few, w.y2_few).predict(w.O_test)
    p2 = ContinuousSpectralMetricLearner(b2).fit(w.O_few @ w.G_gl.T, w.y2_few).predict(w.O_test @ w.G_gl.T)
    assert np.max(np.abs(p1 - p2)) < 1e-10

    u1 = UniformIsotropicMLLearner(cov_x=None).fit(w.O_few, w.y2_few).predict(w.O_test)
    u2 = UniformIsotropicMLLearner(cov_x=None).fit(w.O_few @ w.Q_orth.T, w.y2_few).predict(w.O_test @ w.Q_orth.T)
    assert np.max(np.abs(u1 - u2)) < 1e-12


def test_deficit_discrimination_unit() -> None:
    """Verify Theorem U2-M2 separates optimization failure from true structural novelty."""
    w_opt = generate_deficit_world(997902, structural_novelty=False)
    d_opt = diagnose_structural_deficit(
        w_opt.X_cal, w_opt.Y_cal - w_opt.X_cal @ w_opt.W_underopt,
        w_opt.X_val, w_opt.Y_val - w_opt.X_val @ w_opt.W_underopt,
    )
    assert d_opt.action == DeficitAction.REFINE_EXISTING

    w_nl = generate_deficit_world(997903, structural_novelty=True)
    d_nl = diagnose_structural_deficit(
        w_nl.X_cal, w_nl.Y_cal - w_nl.X_cal @ w_nl.W_underopt,
        w_nl.X_val, w_nl.Y_val - w_nl.X_val @ w_nl.W_underopt,
    )
    assert d_nl.action == DeficitAction.SYNTHESIZE_NEW


def test_dag_observable_attribution_closed_loop_and_ffl_quarantine() -> None:
    """Verify strictly observable base fit (no env.W_base!), step_era_closed_loop, auto failure detection & FFL."""
    env = ActionCoupledInquiryEnv(seed=997904)
    core = NOUSESLSCore(d_in=env.d_in, d_out=env.d_out, seed=997904)
    Ob, Ab = env.sample_obs(200), env.sample_active_eval_actions(200)
    core.fit_base_linear(np.hstack([Ob, Ab]), env.step_base(Ob, Ab), ridge=1e-2)

    for idx in range(2):
        Oc, Ac = env.sample_obs(100), env.sample_active_eval_actions(100)
        Ov, Av = env.sample_obs(60), env.sample_active_eval_actions(60)
        c = core.absorb_prior_era(
            np.hstack([Oc, Ac]), env.step_era_concept(Oc, Ac, idx),
            np.hstack([Ov, Av]), env.step_era_concept(Ov, Av, idx),
            era_id=idx + 1,
        )
        assert c is not None

    Oc, Ac = env.sample_obs(120), env.sample_active_eval_actions(120)
    Ov, Av = env.sample_obs(60), env.sample_active_eval_actions(60)
    diag, syn = core.step_era_closed_loop(
        np.hstack([Oc, Ac]), env.step_composite_12(Oc, Ac, include_linear=True),
        np.hstack([Ov, Av]), env.step_composite_12(Ov, Av, include_linear=True),
        era_id=3,
    )
    assert diag.action == DeficitAction.SYNTHESIZE_NEW
    assert syn is not None and syn.promoted and syn.cell is not None
    gid = syn.cell.cell_id
    p1_id, p2_id = syn.cell.parents

    # Poison p1 completely
    rng = np.random.default_rng(997906)
    drift = rng.standard_normal(env.d_in)
    drift /= np.linalg.norm(drift)
    core.library.cells[p1_id].proj_vec = drift * np.linalg.norm(core.library.cells[p1_id].proj_vec)

    # Strictly observable autonomous failure detection + active probe attribution
    O_h, A_h = env.sample_obs(32), env.sample_passive_actions(32, rho=0.85)
    X_h = np.hstack([O_h, A_h])
    E_h = env.step_composite_12(O_h, A_h, include_linear=True) - core.predict_base(X_h)
    detected_gid = core.detect_failing_composite_cell(X_h, E_h, mse_ratio_thresh=1.5)
    assert detected_gid == gid

    hyps = build_causal_attribution_hypotheses(core.library, detected_gid, X_h, E_h)
    O_pr = env.sample_obs(48)
    A_pr, _ = select_active_inquiry_actions(O_pr, env.candidate_actions, hyps)
    X_pr = np.hstack([O_pr, A_pr])
    E_pr = env.step_composite_12(O_pr, A_pr, include_linear=True) - core.predict_base(X_pr)
    rev = core.revise_failing_cell(detected_gid, X_pr, E_pr)
    assert p1_id in rev.quarantined_ids
    assert p2_id in rev.preserved_ids
    assert core.library.cells[p1_id].status == CellStatus.QUARANTINED
    assert core.library.cells[p2_id].status == CellStatus.ACTIVE

    # FFL quarantine test
    ffl = HeterogeneousFFL()
    X_q = np.ones((20, 4))
    Y_q = np.ones((20, 2))
    preds = [
        ("good1", lambda X: np.ones((len(X), 2)) * 1.05),
        ("good2", lambda X: np.ones((len(X), 2)) * 0.95),
        ("poison", lambda X: np.ones((len(X), 2)) * -5.0),
    ]
    w_ffl, q_ids = ffl.calibrate_and_quarantine(preds, X_q, Y_q)
    assert "poison" in q_ids
    assert w_ffl["poison"] == 0.0


def test_g3_frozen_dry_run_contract_0_steps(tmp_path: Path) -> None:
    """Verify frozen 4-arm G-MIXDOG-03 runner passes 0-step contract, checkpoint round-trip, G3-H5 combined CPU & root-ledger checks, and lock."""
    res = run_dry_run_contract(998025)
    assert res["executed_gradient_steps"] == 0
    assert res["ownership_audit"]["ok"] is True
    assert res["live_tilt_wiring"]["offline_inquiry_mean_eig"] > 0.0
    assert res["live_tilt_wiring"]["notilt_era3_mse"] > 0.0
    assert res["checkpoint_roundtrip"]["ok"] is True
    assert res["checkpoint_roundtrip"]["bytes"] > 1000
    assert len(res["verdict_keys"]) == 6
    assert res["approval_state"] == "COMPLETED_DO_NOT_EXECUTE"
    assert res["lock_blocked"] is True
    assert len(res["arms"]) == 4

    # G3-H5 regression: must require clean ledger, combined CPU <= cap, and matching committed roots
    fake_root = {
        "root_seed": 998001,
        "NOUS_ESLS_G3": {
            "min_source_r2": 0.95, "s1_r2": 0.95,
            "y2_mse_spectral": 1.0, "ybg_mse_spectral": 1.0,
            "era3_mse": 1.0, "era3_mse_base_only": 2.0,
            "s1_r2_post_era3": 0.95, "y2_mse_spectral_post_era3": 1.0,
            "offline_inquiry_mean_eig": 0.05,
        },
        "NOUS_ESLS_G3_NO_TILT": {
            "era3_mse": 1.0, "s1_r2_post_era3": 0.90, "y2_mse_spectral_post_era3": 1.2,
        },
        "PASSIVE_JEPA_FULLRANK": {
            "y2_mse_uniform": 2.0, "y2_mse_spectral": 1.2, "ybg_mse_uniform": 1.0,
        },
        "UNTRAINED_RANDOM_ESLS": {"y2_mse_spectral": 1.5},
        "TUNED_RESIDUAL_GRU": {"y2_mse_uniform": 2.0, "era3_mse": 1.5},
        "ownership_audit": {"ok": True},
    }
    clean_ledger = LedgerSummary(
        path_id="G-MIXDOG-03", record_count=50, committed_steps=172800,
        aborted_or_crashed_steps=0, open_reserved_steps=0, total_charged_steps=172800,
        committed_cpu_h=0.2, aborted_or_crashed_cpu_h=0.0, open_reserved_cpu_h=0.0,
        total_charged_cpu_h=0.2, external_precompute_cpu_h=0.001, external_precompute_wall_sec=0.5,
        open_lease_ids=(), tip_sha256="a" * 64,
    )
    over_combined_cpu_ledger = LedgerSummary(
        path_id="G-MIXDOG-03", record_count=50, committed_steps=172800,
        aborted_or_crashed_steps=0, open_reserved_steps=0, total_charged_steps=172800,
        committed_cpu_h=0.85, aborted_or_crashed_cpu_h=0.0, open_reserved_cpu_h=0.0,
        total_charged_cpu_h=0.85, external_precompute_cpu_h=0.10, external_precompute_wall_sec=360.0,
        open_lease_ids=(), tip_sha256="c" * 64,
    )
    crashed_ledger = LedgerSummary(
        path_id="G-MIXDOG-03", record_count=52, committed_steps=172800,
        aborted_or_crashed_steps=7200, open_reserved_steps=0, total_charged_steps=180000,
        committed_cpu_h=0.2, aborted_or_crashed_cpu_h=0.032, open_reserved_cpu_h=0.0,
        total_charged_cpu_h=0.232, external_precompute_cpu_h=0.001, external_precompute_wall_sec=0.5,
        open_lease_ids=(), tip_sha256="b" * 64,
    )
    ok_committed = {998001: {"actual_steps": 7200, "actual_cpu_h": 0.01, "lease_id": "L1"}}
    bad_committed = {998001: {"actual_steps": 100, "actual_cpu_h": 0.01, "lease_id": "L1"}}
    assert evaluate_g3_verdicts([fake_root], ledger_summary=clean_ledger, committed_roots=ok_committed)["verdicts"]["G3-H5_strict_3way_ownership_and_ledger_integrity"] == "SUPPORTED"
    assert evaluate_g3_verdicts([fake_root], ledger_summary=over_combined_cpu_ledger, committed_roots=ok_committed)["verdicts"]["G3-H5_strict_3way_ownership_and_ledger_integrity"] == "NOT_SUPPORTED"
    assert evaluate_g3_verdicts([fake_root], ledger_summary=clean_ledger, committed_roots=bad_committed)["verdicts"]["G3-H5_strict_3way_ownership_and_ledger_integrity"] == "NOT_SUPPORTED"
    assert evaluate_g3_verdicts([fake_root], ledger_summary=crashed_ledger, committed_roots=ok_committed)["verdicts"]["G3-H5_strict_3way_ownership_and_ledger_integrity"] == "NOT_SUPPORTED"
    assert evaluate_g3_verdicts([fake_root], ledger_summary=None)["verdicts"]["G3-H5_strict_3way_ownership_and_ledger_integrity"] == "NOT_SUPPORTED"

    # Root-ledger cross-verification: never accept uncommitted orphan JSON or corrupted checkpoint hash
    orphan_json = tmp_path / "root_998001.json"
    orphan_ckpt = tmp_path / "root_998001.pt"
    orphan_json.write_text(json.dumps({"root_seed": 998001, "checkpoint_sha256": "deadbeef", "ownership_audit": {"ok": True}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Uncommitted orphan artifact"):
        _verify_committed_root_artifacts(998001, orphan_json, orphan_ckpt, committed_map={})
    orphan_ckpt.write_bytes(b"fake-checkpoint")
    with pytest.raises(RuntimeError, match="Checkpoint SHA-256 mismatch"):
        _verify_committed_root_artifacts(998001, orphan_json, orphan_ckpt, committed_map=ok_committed)


def test_g3_neural_0_step_ownership_live_tilt_and_lock() -> None:
    """0-gradient-step contract test for NeuralESLSG3 & TunedResidualGRUBaselineG3."""
    torch.manual_seed(997910)
    model = NeuralESLSG3(obs_dim=16, action_dim=4, latent_dim=40, code_dim=20, y_dim=1, seed=997910)
    o_t = torch.randn(16, 16)
    a_t = torch.randn(16, 4)
    o_next = torch.randn(16, 16)
    y_t = torch.randn(16, 1)

    # 1. Static 0-step gradient ownership audit
    audit = model.audit_zero_grad_ownership(o_t, a_t, o_next, y_t)
    assert audit["ok"] is True
    assert audit["max_tilt_to_enc"] == 0.0
    assert audit["max_tilt_to_y"] == 0.0
    assert audit["max_y_to_enc"] == 0.0
    assert audit["max_y_to_tilt"] == 0.0
    assert audit["live_tilt_own_grad_norm"] > 0.0
    assert model.model_gradient_steps == 0

    # 2. Live tilt actually modifies evaluated live_pred when active (not dead like UFR-001!)
    with torch.no_grad():
        model.live_tilt.net[-1].bias.fill_(0.25)
        out_on = model.forward(o_t, a_t, use_live_tilt=True)
        out_off = model.forward(o_t, a_t, use_live_tilt=False)
        assert float((out_on["live_pred"] - out_off["live_pred"]).abs().max().item()) > 0.20

    # 3. Unleased train_step strictly denied (0 steps!)
    opt_enc = torch.optim.Adam(model.shared_grounded_parameters(), lr=1e-3)
    with pytest.raises(GradientAuthorizationError):
        model.train_step(None, "G-MIXDOG-03", "m1", OWNER_GROUNDED, opt_enc, o_t, a_t, o_next)
    assert model.model_gradient_steps == 0

    # 4. TunedResidualGRUBaselineG3 forward & unleased denial
    gru = TunedResidualGRUBaselineG3(obs_dim=16, action_dim=4, hidden_dim=48, seed=997911)
    out_g = gru(o_t, a_t)
    assert out_g["pred_next"].shape == (16, 16)
    opt_g = torch.optim.Adam(gru.parameters(), lr=1e-3)
    with pytest.raises(GradientAuthorizationError):
        gru.train_step(None, "G-MIXDOG-03", "gru", opt_g, o_t, a_t, o_next)
    assert gru.model_gradient_steps == 0

    # 5. Live registration file permanently denies G-MIXDOG-03 execution after completion
    reg_path = PKG_ROOT / "records" / "GRADIENT_REGISTRATION.json"
    tmp_ledger = PKG_ROOT / "records" / "_test_lock_unused.jsonl"
    ledger = GradientAuthorityLedger(tmp_ledger, reg_path)
    with pytest.raises(GradientAuthorizationError, match="COMPLETED_DO_NOT_EXECUTE"):
        ledger.reserve_lease("G-MIXDOG-03", reserved_steps=10, reserved_cpu_h=0.01, run_kind="SMOKE", root_seed=998025)
    assert not tmp_ledger.exists()


def test_ledger_safety_invariants_in_tmp(tmp_path: Path) -> None:
    """Verify hash-chain tamper, anchor truncation, 1-record crash heal, duplicate-root block, and EXTERNAL_PRECOMPUTE."""
    reg_path = tmp_path / "reg.json"
    ledger_path = tmp_path / "ledger.jsonl"
    reg_doc = {
        "registered_paths": [
            {
                "path_id": "G-TEST-03",
                "approval_state": "APPROVED",
                "approved_total_steps_cap": 100,
                "approved_cpu_hours_cap": 0.5,
                "approved_step_cap_per_model": 60,
                "protected_seeds_allowed": False,
                "approved_dev_seeds": "1-3",
                "approved_smoke_seed_non_reporting": 99,
            }
        ]
    }
    reg_path.write_text(json.dumps(reg_doc), encoding="utf-8")
    ledger = GradientAuthorityLedger(ledger_path, reg_path)

    # P2-1 & P3 regression checks: invalid run_kind, protected seed, out-of-range ROOT/SMOKE seeds, missing approved_* caps
    with pytest.raises(GradientAuthorizationError, match="invalid run_kind"):
        ledger.reserve_lease("G-TEST-03", reserved_steps=10, reserved_cpu_h=0.05, run_kind="DEV", root_seed=1)
    with pytest.raises(GradientAuthorizationError, match="protected confirmation seed"):
        ledger.reserve_lease("G-TEST-03", reserved_steps=10, reserved_cpu_h=0.05, run_kind="ROOT", root_seed=63083277394004022)
    with pytest.raises(GradientAuthorizationError, match="outside registered allowed_root_seeds"):
        ledger.reserve_lease("G-TEST-03", reserved_steps=10, reserved_cpu_h=0.05, run_kind="ROOT", root_seed=999)
    with pytest.raises(GradientAuthorizationError, match="outside registered allowed_smoke_seeds"):
        ledger.reserve_lease("G-TEST-03", reserved_steps=10, reserved_cpu_h=0.05, run_kind="SMOKE", root_seed=1)

    bad_reg_path = tmp_path / "bad_reg.json"
    bad_reg_path.write_text(
        json.dumps({"registered_paths": [{"path_id": "G-BAD", "approval_state": "APPROVED", "proposed_total_steps_cap": 100}]}),
        encoding="utf-8",
    )
    with pytest.raises(GradientAuthorizationError, match="missing mandatory cap field"):
        GradientAuthorityLedger(tmp_path / "bad_l.jsonl", bad_reg_path).load_path_authorization("G-BAD")

    # External precompute logging & combined CPU cap enforcement
    ledger.record_external_precompute("G-TEST-03", stage="bank_build", cpu_h=0.012, wall_sec=4.5, details={"n": 10})
    s0 = ledger.inspect_summary("G-TEST-03")
    assert abs(s0.external_precompute_cpu_h - 0.012) < 1e-12
    assert abs(s0.total_combined_cpu_h - 0.012) < 1e-12
    assert s0.total_charged_steps == 0
    with pytest.raises(GradientAuthorizationError, match="combined CPU cap exceeded"):
        ledger.record_external_precompute("G-TEST-03", stage="too_big", cpu_h=0.99, wall_sec=1.0)
    with pytest.raises(GradientAuthorizationError, match="combined CPU cap exceeded"):
        ledger.reserve_lease("G-TEST-03", reserved_steps=10, reserved_cpu_h=0.495, run_kind="ROOT", root_seed=1)

    # Normal lease reserve + consume + commit
    with ledger.execution_lease("G-TEST-03", reserved_steps=40, reserved_cpu_h=0.1, run_kind="ROOT", root_seed=1) as lease:
        for _ in range(15):
            lease.consume_step("enc")
    s1 = ledger.inspect_summary("G-TEST-03")
    assert s1.committed_steps == 15
    c_roots = ledger.committed_roots("G-TEST-03")
    assert 1 in c_roots and c_roots[1]["actual_steps"] == 15 and c_roots[1]["per_model_steps"]["enc"] == 15

    # P2-1 regression check: raising per-model step cap mid-campaign must be rejected
    tampered_reg = json.loads(reg_path.read_text(encoding="utf-8"))
    tampered_reg["registered_paths"][0]["approved_step_cap_per_model"] = 5000
    reg_path.write_text(json.dumps(tampered_reg), encoding="utf-8")
    with pytest.raises(GradientAuthorizationError, match="per-model step cap mismatch"):
        ledger.reserve_lease("G-TEST-03", reserved_steps=10, reserved_cpu_h=0.05, run_kind="ROOT", root_seed=2)
    # Restore original cap for remaining tests
    reg_path.write_text(json.dumps(reg_doc), encoding="utf-8")

    # Duplicate committed ROOT seed must fail
    with pytest.raises(GradientAuthorizationError, match="duplicate ROOT seed"):
        ledger.reserve_lease("G-TEST-03", reserved_steps=10, reserved_cpu_h=0.05, run_kind="ROOT", root_seed=1)

    # Simulated hard crash + manual reconcile (100% charged)
    open_lease = ledger.reserve_lease("G-TEST-03", reserved_steps=30, reserved_cpu_h=0.1, run_kind="ROOT", root_seed=2)
    s_open = ledger.inspect_summary("G-TEST-03")
    assert s_open.open_reserved_steps == 30
    s_rec = ledger.reconcile_crashed_lease("G-TEST-03", open_lease.lease_id)
    assert s_rec.aborted_or_crashed_steps == 30
    assert s_rec.total_charged_steps == 45

    # Step cap enforcement
    with pytest.raises(GradientAuthorizationError, match="step cap exceeded"):
        ledger.reserve_lease("G-TEST-03", reserved_steps=60, reserved_cpu_h=0.1, run_kind="ROOT", root_seed=3)

    # 1-record forward crash heal test: rollback anchor by 1 record and verify automatic heal
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    prev_rec = json.loads(lines[-2])
    ledger.anchor_path.write_text(
        json.dumps({"record_count": len(lines) - 1, "tip_sha256": prev_rec["entry_sha256"]}),
        encoding="utf-8",
    )
    s_healed = ledger.inspect_summary("G-TEST-03")
    assert s_healed.record_count == len(lines)

    # Tamper detection test
    tampered = lines[:-1] + [lines[-1].replace("manual_crash_reconcile", "tampered_reason")]
    ledger_path.write_text("\n".join(tampered) + "\n", encoding="utf-8")
    with pytest.raises(GradientAuthorizationError, match="tamper"):
        ledger.inspect_summary("G-TEST-03")
