"""Zero-gradient contract tests for G-MIXDOG-05 authority ledger, checkpoint re-evaluation,
non-gradient reference separation, C5 extrap separation, adjudicator, and CLI hard locks.

Uses strictly isolated temporary directories and non-reporting unit-test seeds (1100070-1100079).
ZERO optimizer steps. ZERO parameter updates. Never mutates production records.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch

from mixdog_phase1_single_tool.core import neural_co_jepa_g5 as g5_core
from mixdog_phase1_single_tool.core.neural_co_jepa_g5 import NeuralCOJEPAConfig, NeuralCOJEPAG5
from mixdog_phase1_single_tool.eval.baselines_neural_g5 import (
    NeuralBaselineConfig,
    NeuralDirectMLP,
    NeuralIDMJEPA,
    NeuralSIGRegJEPA,
)
from mixdog_phase1_single_tool.eval.g05_eval_and_adjudicator import (
    adjudicate_g05_dev,
    build_g05_world_bundle,
    check_smoke_pass_criteria,
    evaluate_direct_mlp_arm,
    evaluate_neural_latent_arm,
    evaluate_nongrad_reference,
    reload_and_reevaluate_checkpoint,
    save_checkpoint_bundle,
)
from mixdog_phase1_single_tool.experiments.g05_authority_ledger import (
    AuthorityLedgerLock,
    DEFAULT_LEDGER_PATH,
    G05AuthorityLedger,
    STATE_AUTHORIZED_ACTIVE,
    STATE_COMPLETED_LOCKED,
    STATE_LOCKED_PENDING,
    verify_ledger_against_results,
)
from mixdog_phase1_single_tool.experiments.run_g_mixdog_05 import G5_PREREGISTERED_PLAN


def test_production_ledger_is_locked_and_within_caps() -> None:
    """Authoritative on-disk ledger must remain locked (pending freeze or permanently completed) within caps."""
    assert g5_core.GRADIENT_LOCK_G_MIXDOG_05 is True
    assert g5_core.EXECUTED_GRADIENT_STEPS_G_MIXDOG_05 == 0
    ledger = G05AuthorityLedger(DEFAULT_LEDGER_PATH)
    data = ledger.load()
    assert data["state"] in (STATE_LOCKED_PENDING, STATE_COMPLETED_LOCKED)
    assert data["in_flight"] == {}
    assert data["budget_contract"]["hard_total_steps_cap"] == 320000
    assert data["budget_contract"]["hard_cpu_hours_cap"] == 0.85
    assert data["budget_contract"]["full_root_rerun_steps"] == 12600
    if data["state"] == STATE_LOCKED_PENDING:
        assert data["pre_execution_audit_verdict"] == "PENDING"
        assert G05AuthorityLedger.total_charged_steps(data) == 0
        assert G05AuthorityLedger.total_cpu_hours(data) == 0.0
    else:
        assert data["pre_execution_audit_verdict"] == "PASS"
        assert G05AuthorityLedger.total_charged_steps(data) <= 320000
        assert G05AuthorityLedger.total_cpu_hours(data) <= 0.85
        with pytest.raises(PermissionError):
            ledger.assert_authorized_for_mode(data, "smoke")
        with pytest.raises(PermissionError):
            ledger.assert_authorized_for_mode(data, "dev")


def test_authority_ledger_invariants_across_restart_crash_duplicate_and_relock(tmp_path: Path) -> None:
    """Exercises all ledger safety invariants without executing any gradient steps."""
    lpath = tmp_path / "G05_LEDGER.json"
    ledger = G05AuthorityLedger(lpath)
    data = ledger.initialize_locked()
    assert data["state"] == STATE_LOCKED_PENDING

    # 1. Locked state refuses both smoke and dev
    with pytest.raises(PermissionError):
        ledger.assert_authorized_for_mode(data, "smoke")
    with pytest.raises(PermissionError):
        ledger.assert_authorized_for_mode(data, "dev")

    # 2. Activation rejects invalid SHA and accepts valid 40-char lowercase SHA
    with pytest.raises(ValueError):
        ledger.activate_after_freeze_and_audit("not-a-sha", "bad")
    fake_sha = "a" * 40
    data = ledger.activate_after_freeze_and_audit(fake_sha, "unit-test pass")
    assert data["state"] == STATE_AUTHORIZED_ACTIVE
    assert data["freeze_commit_sha"] == fake_sha

    # 3. DEV still blocked until smoke gate passes
    with pytest.raises(PermissionError):
        ledger.assert_authorized_for_mode(data, "dev")

    # 4. Exclusive OS lock blocks overlapping acquisition
    with AuthorityLedgerLock(lpath):
        with pytest.raises(RuntimeError, match="lockfile exists"):
            with AuthorityLedgerLock(lpath):
                pass

    # 5. Pre-step reservation persists before step, enforces step cap & lock reactivation
    guard, box = ledger.begin_run(
        data,
        run_key="smoke:root_1102025:SOW1_sig001:NEURAL_DEH_CO_JEPA",
        mode="smoke",
        root_seed=1102025,
        world_key="SOW1_sig001",
        arm="NEURAL_DEH_CO_JEPA",
        requested_steps=3,
        is_lock_active_fn=lambda: False,
    )
    # Persisted on disk BEFORE any step runs
    reloaded = ledger.load()
    assert "smoke:root_1102025:SOW1_sig001:NEURAL_DEH_CO_JEPA" in reloaded["in_flight"]
    assert G05AuthorityLedger.total_charged_steps(reloaded) == 3

    guard()
    guard()
    guard()
    with pytest.raises(RuntimeError, match="over-reservation"):
        guard()

    # Lock active check blocks before step
    guard_locked, _ = ledger.begin_run(
        data,
        run_key="smoke:root_1102025:SOW1_sig001:NEURAL_SIGREG_JEPA",
        mode="smoke",
        root_seed=1102025,
        world_key="SOW1_sig001",
        arm="NEURAL_SIGREG_JEPA",
        requested_steps=2,
        is_lock_active_fn=lambda: True,
    )
    with pytest.raises(PermissionError, match="lock became active"):
        guard_locked()

    # Simulate crash reconciliation on the second in-flight run
    ledger.finish_run(
        data,
        run_key="smoke:root_1102025:SOW1_sig001:NEURAL_DEH_CO_JEPA",
        state_box=box,
        succeeded=True,
        status_label="APPROVED",
        checkpoint_path=None,
        checkpoint_sha256=None,
    )
    # Duplicate run_key is permanently blocked
    with pytest.raises(RuntimeError, match="Duplicate execution blocked"):
        ledger.begin_run(
            data,
            run_key="smoke:root_1102025:SOW1_sig001:NEURAL_DEH_CO_JEPA",
            mode="smoke",
            root_seed=1102025,
            world_key="SOW1_sig001",
            arm="NEURAL_DEH_CO_JEPA",
            requested_steps=3,
            is_lock_active_fn=lambda: False,
        )

    # Restart simulation: leftover in_flight reservation is permanently charged
    reloaded = ledger.load()
    reconciled = ledger.reconcile_stale_in_flight_locked(reloaded)
    assert reconciled == 2
    assert reloaded["cumulative_unreconciled_crash_steps"] == 2
    assert G05AuthorityLedger.total_charged_steps(reloaded) == 5

    # Step cap enforcement across restarts
    with pytest.raises(RuntimeError, match="step cap exceeded"):
        ledger.begin_run(
            reloaded,
            run_key="smoke:root_1102025:SOW1_sig001:NEURAL_IDM_JEPA",
            mode="smoke",
            root_seed=1102025,
            world_key="SOW1_sig001",
            arm="NEURAL_IDM_JEPA",
            requested_steps=319996,
            is_lock_active_fn=lambda: False,
        )

    # Smoke gate unlocks DEV; finalize permanently relocks and blocks reactivation
    smoke_res_file = tmp_path / "smoke.json"
    smoke_res_file.write_text('{"ok": true}\n', encoding="utf-8")
    ledger.record_smoke_gate_result(reloaded, passed=True, result_path=smoke_res_file, criteria_summary={"passed": True})
    ledger.assert_authorized_for_mode(reloaded, "dev")

    dev_res_file = tmp_path / "dev.json"
    dev_res_file.write_text('{"ok": true}\n', encoding="utf-8")
    ledger.finalize_and_relock(reloaded, dev_result_path=dev_res_file, summary_note="done")
    assert reloaded["state"] == STATE_COMPLETED_LOCKED
    with pytest.raises(PermissionError):
        ledger.assert_authorized_for_mode(reloaded, "dev")
    with pytest.raises(PermissionError):
        ledger.activate_after_freeze_and_audit(fake_sha, "cannot reactivate")


def test_cli_execute_refuses_without_confirm_and_when_ledger_locked(tmp_path: Path) -> None:
    """CLI --execute refuses both missing --confirm-authorized-ledger and locked ledger."""
    # 1. Missing --confirm-authorized-ledger
    p1 = subprocess.run(
        [sys.executable, "-m", "mixdog_phase1_single_tool.experiments.run_g_mixdog_05", "--execute"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode != 0
    assert "PermissionError" in p1.stderr

    # 2. Present --confirm-authorized-ledger but locked ledger
    p2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "mixdog_phase1_single_tool.experiments.run_g_mixdog_05",
            "--execute",
            "--mode",
            "smoke",
            "--confirm-authorized-ledger",
            "--output",
            str(tmp_path / "smoke_out.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode != 0
    assert "PermissionError" in p2.stderr
    assert not (tmp_path / "smoke_out.json").exists()


def test_checkpoint_zero_step_roundtrip_and_nongrad_c5_separation(tmp_path: Path) -> None:
    """Zero-step checkpoint reload matches stored metrics bit-accurately, and non-grad refs separate C5 extrap."""
    bundle = build_g05_world_bundle(root_seed=1100070, world_key="SOW1_sig001", n_episodes_train=90, n_episodes_eval=60)
    assert bundle.eval_c5_extrap_ds is not None
    # Verify C5 extrap states lie strictly outside training support |u_0| in [2.2, 3.2]
    u0_train_max = float(np.max(np.abs(bundle.train_ds.canonical_u[:, 0])))
    u0_c5_min = float(np.min(np.abs(bundle.eval_c5_extrap_ds.canonical_u[:, 0])))
    assert u0_c5_min >= 2.2
    assert u0_train_max < 2.2

    # Zero-gradient Phase 1A non-gradient baselines (ACOR-V3 and B2 no-stage2)
    ng_full = evaluate_nongrad_reference(True, bundle)
    ng_b2 = evaluate_nongrad_reference(False, bundle)
    assert ng_full["status"] in ("APPROVED", "ABSTAIN")
    assert ng_b2["status"] in ("APPROVED", "ABSTAIN")
    assert math.isfinite(ng_full["abs_corr"]) and math.isfinite(ng_full["c5_extrap_abs_corr"])
    assert math.isfinite(ng_b2["abs_corr"]) and math.isfinite(ng_b2["c5_extrap_abs_corr"])

    # Zero-step synthetic fitted checkpoints for DEH, SIGReg, DirectMLP -> save & reload exact match
    cfg_deh = NeuralCOJEPAConfig(obs_dim=10, n_actions=6, hidden_dim=16, learner_seed=1100071)
    cfg_base = NeuralBaselineConfig(obs_dim=10, n_actions=6, hidden_dim=16, learner_seed=1100071)
    m_deh = NeuralCOJEPAG5(cfg_deh)
    m_deh.fitted_ = True
    m_sig = NeuralSIGRegJEPA(cfg_base)
    m_sig.fitted_ = True
    m_dmlp = NeuralDirectMLP(cfg_base)
    m_dmlp.fitted_ = True

    for arm_name, mod in (
        ("NEURAL_DEH_CO_JEPA", m_deh),
        ("NEURAL_SIGREG_JEPA", m_sig),
        ("NEURAL_DIRECT_MLP", m_dmlp),
    ):
        ev = (
            evaluate_direct_mlp_arm(mod, bundle)  # type: ignore[arg-type]
            if arm_name == "NEURAL_DIRECT_MLP"
            else evaluate_neural_latent_arm(arm_name, mod, bundle)
        )
        cp = tmp_path / f"{arm_name}.pt"
        sha = save_checkpoint_bundle(
            cp,
            arm_name=arm_name,
            model=mod,
            fit_diagnostics={"status": ev["status"]},
            start_histories=[],
            recon_meta=bundle.recon_meta,
            eval_metrics=ev,
            executed_steps=0,
        )
        assert len(sha) == 64
        chk = reload_and_reevaluate_checkpoint(cp)
        assert chk["matched"] is True, f"Mismatch on {arm_name}: {chk['mismatched_keys']}"
        assert chk["max_abs_diff"] <= 1e-6

    assert g5_core.EXECUTED_GRADIENT_STEPS_G_MIXDOG_05 == 0


def test_smoke_gate_and_dev_adjudicator_contract_with_abstain_and_nokurt_decoupling(tmp_path: Path) -> None:
    """Verifies smoke gate AND-finiteness, ledger cross-check, H1-H5 dual reporting, and H3/H5 logic."""
    # 1. Smoke gate catches single-arm NaN in SOW1_sig001 (must fail, not pass via OR logic)
    bad_smoke = {
        "torch_num_threads": 1,
        "measured_cpu_hours_total": 0.01,
        "roots": [
            {
                "root_seed": 1102025,
                "worlds": {
                    wkey: {
                        "neural_arms": {
                            arm: {
                                "executed_steps": 700,
                                "start_histories": [{"param_delta_l2": 0.5, "max_grad_norm": 1.0}],
                                "eval_metrics": {
                                    "abs_corr": float("nan") if (wkey == "SOW1_sig001" and arm == "NEURAL_IDM_JEPA") else 0.9,
                                    "k5_nmse_raw": 0.1,
                                },
                            }
                            for arm in wspec["arms"]
                        }
                    }
                    for wkey, wspec in G5_PREREGISTERED_PLAN["worlds_matrix"].items()
                },
            }
        ],
    }
    res_bad = check_smoke_pass_criteria(bad_smoke, {"consistent": True, "mode_steps": 12600}, True)
    assert res_bad["passed"] is False
    assert res_bad["criteria"]["sow1_finite_and_sow4_executed"] is False

    # 2. Synthetic 24-root DEV payload verifying H1-H5 adjudicator dual all_roots vs approved_only & NO_KURT separation
    def _lat(
        approved: bool,
        abs_corr: float,
        slope_mae: float,
        k5: float,
        nuis_inv: float = 0.05,
        echo: float = 0.05,
        kurt: float = 3.0,
        matched_kurt8: bool | None = None,
    ) -> dict:
        mk8 = approved if matched_kurt8 is None else matched_kurt8
        return {
            "status": "APPROVED" if approved else "ABSTAIN",
            "approved_native": approved,
            "approved_matched_kurt8": mk8,
            "abs_corr": abs_corr,
            "abs_corr_certified": abs_corr if approved else 0.0,
            "slope_mae": slope_mae,
            "k5_nmse_raw": k5,
            "k5_nmse_gated": k5 if approved else 1.0,
            "k8_nmse_raw": k5 * 1.2,
            "k8_nmse_gated": k5 * 1.2 if approved else 1.0,
            "ood_abs_corr": abs_corr,
            "nuis_inv_rmse_std": nuis_inv,
            "transfer_nmse_raw": k5,
            "transfer_nmse_gated": k5 if approved else 1.0,
            "echo_abs_corr_max": echo,
            "nuis_static_abs_corr": 0.05,
            "c5_extrap_abs_corr": abs_corr * 0.9,
            "c5_extrap_u_rmse": 0.2,
            "c5_extrap_k1_nmse": 0.2,
            "cert_matched_kurt8": {"kurt_z": kurt, "approved": mk8},
        }

    def _dmlp(k5: float) -> dict:
        return {
            "status": "FITTED",
            "k1_nmse_raw": k5 * 0.4,
            "k5_nmse_raw": k5,
            "k8_nmse_raw": k5 * 1.5,
            "c5_extrap_k1_nmse": 0.9,
        }

    roots = []
    for i, sd in enumerate(G5_PREREGISTERED_PLAN["dev_seeds"]):
        # Make 1/24 root in SOW1_sig008_H10 abstain for DEH (gated fallback = 1.0, approved_only max = 0.20 < 0.80)
        h3_ok = i != 0
        roots.append(
            {
                "root_index": i,
                "root_seed": sd,
                "worlds": {
                    "SOW1_sig001": {
                        "neural_arms": {
                            "NEURAL_DEH_CO_JEPA": {"eval_metrics": _lat(True, 0.98, 0.02, 0.04, kurt=3.1)},
                            "NEURAL_DEH_NO_KURT": {"eval_metrics": _lat(True, 0.97, 0.03, 0.06, kurt=9.5, matched_kurt8=False)},
                            "NEURAL_SIGREG_JEPA": {"eval_metrics": _lat(True, 0.70, 0.20, 0.40, nuis_inv=0.50)},
                            "NEURAL_IDM_JEPA": {"eval_metrics": _lat(True, 0.80, 0.15, 0.30, echo=0.45)},
                            "NEURAL_DIRECT_MLP": {"eval_metrics": _dmlp(0.50)},
                        },
                        "nongrad_refs": {
                            "NONGRAD_ACOR_V3": _lat(True, 0.97, 0.03, 0.05),
                            "NONGRAD_ACOR_V3_NO_STAGE2": _lat(True, 0.96, 0.04, 0.06),
                        },
                    },
                    "SOW1_sig008_H10": {
                        "neural_arms": {
                            "NEURAL_DEH_CO_JEPA": {"eval_metrics": _lat(h3_ok, 0.93, 0.05, 0.20, kurt=3.2)},
                            "NEURAL_DEH_NO_KURT": {"eval_metrics": _lat(True, 0.92, 0.06, 0.22, kurt=8.5, matched_kurt8=False)},
                            "NEURAL_SIGREG_JEPA": {"eval_metrics": _lat(True, 0.65, 0.25, 0.60)},
                            "NEURAL_IDM_JEPA": {"eval_metrics": _lat(True, 0.70, 0.22, 0.55)},
                            "NEURAL_DIRECT_MLP": {"eval_metrics": _dmlp(0.75)},
                        },
                        "nongrad_refs": {
                            "NONGRAD_ACOR_V3": _lat(False, 0.50, 0.30, 0.90),
                            "NONGRAD_ACOR_V3_NO_STAGE2": _lat(True, 0.88, 0.09, 0.28),
                        },
                    },
                    "SOW3_atanh_H8": {
                        "neural_arms": {
                            "NEURAL_DEH_CO_JEPA": {"eval_metrics": _lat(True, 0.96, 0.03, 0.07, kurt=3.4)},
                            "NEURAL_DEH_NO_KURT": {"eval_metrics": _lat(True, 0.95, 0.04, 0.09, kurt=9.0, matched_kurt8=False)},
                            "NEURAL_SIGREG_JEPA": {"eval_metrics": _lat(True, 0.72, 0.18, 0.45)},
                            "NEURAL_IDM_JEPA": {"eval_metrics": _lat(True, 0.75, 0.16, 0.40)},
                            "NEURAL_DIRECT_MLP": {"eval_metrics": _dmlp(0.60)},
                        },
                        "nongrad_refs": {
                            "NONGRAD_ACOR_V3": _lat(True, 0.82, 0.14, 0.35),
                            "NONGRAD_ACOR_V3_NO_STAGE2": _lat(True, 0.80, 0.15, 0.38),
                        },
                    },
                    "SOW4_negative_H9": {
                        "neural_arms": {
                            "NEURAL_DEH_CO_JEPA": {"eval_metrics": _lat(False, float("nan"), float("nan"), float("nan"))},
                            "NEURAL_SIGREG_JEPA": {"eval_metrics": _lat(True, float("nan"), float("nan"), float("nan"), matched_kurt8=True)},
                            "NEURAL_IDM_JEPA": {"eval_metrics": _lat(True, float("nan"), float("nan"), float("nan"), matched_kurt8=False)},
                        },
                        "nongrad_refs": {
                            "NONGRAD_ACOR_V3": _lat(False, float("nan"), float("nan"), float("nan")),
                            "NONGRAD_ACOR_V3_NO_STAGE2": _lat(False, float("nan"), float("nan"), float("nan")),
                        },
                    },
                },
            }
        )

    adj = adjudicate_g05_dev({"roots": roots})
    assert adj["total_hypotheses"] == 5
    # Verify H3 handles 1 abstain root properly: all_roots gated max is 1.0, approved_only max is 0.20 -> SUPPORTED
    assert adj["verdicts"]["P1ST-G5-H3"]["all_roots_k5_nmse_gated"]["max"] == pytest.approx(1.0)
    assert adj["verdicts"]["P1ST-G5-H3"]["approved_only_k5_nmse"]["max"] == pytest.approx(0.20)
    assert adj["verdicts"]["P1ST-G5-H3"]["verdict"] == "SUPPORTED"
    # Verify H5 decouples gate-only flips from objective effect
    assert adj["verdicts"]["P1ST-G5-H5"]["gate_effect_same_nokurt_weights"]["gate_only_abstain_flips_72"] == 72
    assert adj["supported_count"] == 5

    # 3. Ledger cross-check detects mismatched step count cleanly
    fake_ledger = {
        "budget_contract": {"hard_total_steps_cap": 320000, "hard_cpu_hours_cap": 0.85},
        "cumulative_executed_steps": 700,
        "cumulative_failed_or_aborted_steps": 0,
        "cumulative_unreconciled_crash_steps": 0,
        "cumulative_cpu_hours": 0.01,
        "cumulative_nongrad_ref_cpu_hours": 0.0,
        "in_flight": {},
        "completed_runs": {
            "smoke:root_1102025:SOW1_sig001:NEURAL_DEH_CO_JEPA": {
                "mode": "smoke",
                "executed_steps": 700,
                "checkpoint_sha256": "abc",
            }
        },
    }
    mini_results = {
        "roots": [
            {
                "root_seed": 1102025,
                "worlds": {
                    "SOW1_sig001": {
                        "neural_arms": {
                            "NEURAL_DEH_CO_JEPA": {
                                "executed_steps": 699,
                                "checkpoint_sha256": "abc",
                                "checkpoint_path": None,
                            }
                        }
                    }
                },
            }
        ]
    }
    chk = verify_ledger_against_results(fake_ledger, mini_results, mode="smoke")
    assert chk["consistent"] is False
    assert any("step_mismatch" in m for m in chk["mismatches"])
