"""Zero-Gradient Pre-Execution Contract, Authority Ledger & Verdict Tests for G-MIXDOG-02.

Strictly 0 real optimizer.step() executions on any model. Every test names the exact
G-MIXDOG-01 audited defect or Directive §6/§7 requirement it verifies.

Run via: python -B -m unittest mixdog_unified_001/tests/test_g_mixdog_02_contract.py
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mixdog_unified_001.core import (
    EnergyMatchedOperatorBank,
    ExactMarginalLikelihoodSlabReadout,
    GradientAuthorityLedger,
    GradientAuthorizationError,
    NeuralOperaG2,
    is_authority_locked,
)
from mixdog_unified_001.eval.neural_worlds_g2 import (
    EraTrajectoriesG2,
    MatchedStrongGRU,
    NonlinearWorldG2,
)
from mixdog_unified_001.experiments.run_g_mixdog_02 import (
    evaluate_g_mixdog_02_verdicts,
    run_zero_grad_contract_check,
)

REAL_REG_PATH = REPO / "mixdog_unified_001" / "records" / "GRADIENT_REGISTRATION.json"
REAL_LEDGER_PATH = REPO / "mixdog_unified_001" / "records" / "G_MIXDOG_02_AUTHORITY_LEDGER.jsonl"


def _write_temp_registration(path: Path, state: str = "APPROVED", max_steps: int = 100, max_cpu: float = 0.50, per_model: int = 40) -> None:
    doc = {
        "registered_paths": [
            {
                "path_id": "G-MOCK-TEST",
                "approval_state": state,
                "approved_total_steps_cap": max_steps,
                "approved_cpu_hours_cap": max_cpu,
                "approved_step_cap_per_model": per_model,
            }
        ]
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


class TestGradientAuthorityLedgerGovernance(unittest.TestCase):
    """Verifies all 8 Directive §6 execution-authority guarantees with 0 optimizer.step() calls."""

    def test_real_registration_blocks_closed_g01_and_pending_g02(self) -> None:
        """Catches unauthorized execution on closed G-MIXDOG-01 or unapproved G-MIXDOG-02 without touching real ledger."""
        with tempfile.TemporaryDirectory() as td:
            ledger = GradientAuthorityLedger(Path(td) / "scratch.jsonl", REAL_REG_PATH)
            self.assertTrue(is_authority_locked())
            with self.assertRaises(GradientAuthorizationError):
                ledger.reserve_lease("G-MIXDOG-01", reserved_steps=1, reserved_cpu_h=0.001, run_kind="PROBE")
            with self.assertRaises(GradientAuthorizationError):
                ledger.reserve_lease("G-MIXDOG-02", reserved_steps=1, reserved_cpu_h=0.001, run_kind="PROBE")
            self.assertTrue(is_authority_locked())
        # Real G-MIXDOG-02 ledger must NOT have been created or modified by pre-flight checks
        self.assertFalse(REAL_LEDGER_PATH.exists())

    def test_precommit_caps_smoke_probe_gru_and_per_model_limit(self) -> None:
        """Catches uncounted smoke/probe/GRU steps and per-model cap overflows."""
        with tempfile.TemporaryDirectory() as td:
            reg_p = Path(td) / "reg.json"
            led_p = Path(td) / "ledger.jsonl"
            _write_temp_registration(reg_p, max_steps=100, max_cpu=0.10, per_model=10)
            ledger = GradientAuthorityLedger(led_p, reg_p)

            # Smoke + Probe + Root (including GRU tag) all consume from the same single cap
            with ledger.execution_lease("G-MOCK-TEST", reserved_steps=20, reserved_cpu_h=0.03, run_kind="SMOKE") as lease:
                self.assertFalse(is_authority_locked())
                for _ in range(10):
                    lease.consume_step("OPERA-G2-Full")
                for _ in range(10):
                    lease.consume_step("Matched-Strong-GRU-G2")
                # 11th step for a single model tag MUST hit per-model cap (10)
                with self.assertRaises(GradientAuthorizationError):
                    lease.consume_step("OPERA-G2-Full")
            self.assertTrue(is_authority_locked())

            # Exceeding remaining CPU cap (0.10 - ~0.00001 -> request 0.11) MUST fail BEFORE unlock
            with self.assertRaises(GradientAuthorizationError):
                with ledger.execution_lease("G-MOCK-TEST", reserved_steps=10, reserved_cpu_h=0.11, run_kind="PROBE"):
                    pass
            self.assertTrue(is_authority_locked())

            # Exceeding remaining step cap (20 committed + 81 > 100) MUST fail BEFORE unlock
            with self.assertRaises(GradientAuthorizationError):
                ledger.reserve_lease("G-MOCK-TEST", reserved_steps=81, reserved_cpu_h=0.02, run_kind="ROOT")
            self.assertTrue(is_authority_locked())

    def test_crash_orphaned_open_lease_charges_100_percent_across_restart(self) -> None:
        """Catches G-01 defect where killed process before ROOT_END drops executed steps."""
        with tempfile.TemporaryDirectory() as td:
            reg_p = Path(td) / "reg.json"
            led_p = Path(td) / "ledger.jsonl"
            _write_temp_registration(reg_p, max_steps=100, max_cpu=0.20, per_model=100)
            ledger1 = GradientAuthorityLedger(led_p, reg_p)

            # Reserve 70 steps and simulate SIGKILL (no commit, no abort!)
            crashed = ledger1.reserve_lease("G-MOCK-TEST", reserved_steps=70, reserved_cpu_h=0.12, run_kind="ROOT", root_seed=996013)

            # Brand new process/instance restarts and inspects the ledger
            ledger2 = GradientAuthorityLedger(led_p, reg_p)
            summary = ledger2.inspect_summary("G-MOCK-TEST")
            self.assertEqual(summary.open_reserved_steps, 70)
            self.assertEqual(summary.total_charged_steps, 70)
            self.assertIn(crashed.lease_id, summary.open_lease_ids)

            # Attempting to reserve 31 more steps (70 + 31 > 100) MUST be blocked!
            with self.assertRaises(GradientAuthorizationError):
                ledger2.reserve_lease("G-MOCK-TEST", reserved_steps=31, reserved_cpu_h=0.01, run_kind="ROOT")

            # Explicit crash reconciliation keeps 100% conservative charge (0 refund)
            rec = ledger2.reconcile_crashed_lease("G-MOCK-TEST", crashed.lease_id, reason="simulated_sigkill")
            self.assertEqual(rec.open_reserved_steps, 0)
            self.assertEqual(rec.aborted_charged_steps, 70)
            self.assertEqual(rec.total_charged_steps, 70)
            self.assertAlmostEqual(rec.total_charged_cpu_h, 0.12, places=6)

    def test_exception_aborts_conservatively_and_restores_lock(self) -> None:
        """Catches lock leak or under-charging when an exception aborts a run mid-lease."""
        with tempfile.TemporaryDirectory() as td:
            reg_p = Path(td) / "reg.json"
            led_p = Path(td) / "ledger.jsonl"
            _write_temp_registration(reg_p, max_steps=100, max_cpu=0.50, per_model=100)
            ledger = GradientAuthorityLedger(led_p, reg_p)
            with self.assertRaises(RuntimeError):
                with ledger.execution_lease("G-MOCK-TEST", reserved_steps=45, reserved_cpu_h=0.15, run_kind="ROOT") as lease:
                    lease.consume_step("m0")
                    raise RuntimeError("mid-root failure")
            self.assertTrue(is_authority_locked())
            summ = ledger.inspect_summary("G-MOCK-TEST")
            # Conservative ABORT charges full 45 reserved steps and 0.15 CPU-h
            self.assertEqual(summ.aborted_charged_steps, 45)
            self.assertEqual(summ.total_charged_steps, 45)
            self.assertAlmostEqual(summ.total_charged_cpu_h, 0.15, places=6)

    def test_tamper_corruption_and_cap_mismatch_fail_closed(self) -> None:
        """Catches silent ledger tampering, truncation, or post-hoc registration cap inflation."""
        with tempfile.TemporaryDirectory() as td:
            reg_p = Path(td) / "reg.json"
            led_p = Path(td) / "ledger.jsonl"
            _write_temp_registration(reg_p, max_steps=100, max_cpu=0.50)
            ledger = GradientAuthorityLedger(led_p, reg_p)
            with ledger.execution_lease("G-MOCK-TEST", reserved_steps=10, reserved_cpu_h=0.05, run_kind="PROBE") as lease:
                lease.consume_step("m0")

            # 1. Inflating registration cap after ledger started MUST fail closed!
            _write_temp_registration(reg_p, max_steps=500, max_cpu=0.50)
            with self.assertRaises(GradientAuthorizationError):
                ledger.reserve_lease("G-MOCK-TEST", reserved_steps=10, reserved_cpu_h=0.05, run_kind="PROBE")

            # Restore cap, then tamper a committed step count in the JSONL
            _write_temp_registration(reg_p, max_steps=100, max_cpu=0.50)
            lines = led_p.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(lines[1])
            tampered["actual_steps"] = 0
            lines[1] = json.dumps(tampered)
            led_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(GradientAuthorizationError):
                ledger.inspect_summary("G-MOCK-TEST")

    def test_anchor_detects_truncation_and_deletion_and_prewrite_validation_preserves_ledger(self) -> None:
        """Catches P2 #2/#3/#4: truncation/deletion fails closed, invalid close writes 0 bytes, CPU cap enforced at commit, duplicate root blocked."""
        with tempfile.TemporaryDirectory() as td:
            reg_p = Path(td) / "reg.json"
            led_p = Path(td) / "ledger.jsonl"
            _write_temp_registration(reg_p, max_steps=100, max_cpu=0.20, per_model=100)
            ledger = GradientAuthorityLedger(led_p, reg_p)

            # Commit one ROOT lease cleanly
            with ledger.execution_lease("G-MOCK-TEST", reserved_steps=20, reserved_cpu_h=0.10, run_kind="ROOT", root_seed=996013) as lease:
                lease.consume_step("m0")
                committed_lid = lease.lease_id

            # 1. Pre-write validation: reconciling an ALREADY-COMMITTED lease raises WITHOUT corrupting the ledger!
            with self.assertRaises(GradientAuthorizationError):
                ledger.reconcile_crashed_lease("G-MOCK-TEST", committed_lid)
            summ_ok = ledger.inspect_summary("G-MOCK-TEST")
            self.assertEqual(summ_ok.committed_steps, 1)

            # 2. Duplicate ROOT seed after COMMIT MUST be blocked!
            with self.assertRaises(GradientAuthorizationError):
                ledger.reserve_lease("G-MOCK-TEST", reserved_steps=20, reserved_cpu_h=0.05, run_kind="ROOT", root_seed=996013)

            # 3. CPU-h cap exceeded at COMMIT (actual_cpu_h=0.25 > max_cpu=0.20) MUST fail closed!
            lease_over = ledger.reserve_lease("G-MOCK-TEST", reserved_steps=10, reserved_cpu_h=0.10, run_kind="PROBE")
            with self.assertRaises(GradientAuthorizationError):
                ledger.commit_lease(lease_over, actual_cpu_h=0.25)

            # 4. Truncating the last line of the ledger MUST fail closed via anchor mismatch!
            orig_lines = led_p.read_text(encoding="utf-8").splitlines()
            led_p.write_text("\n".join(orig_lines[:-1]) + "\n", encoding="utf-8")
            with self.assertRaises(GradientAuthorizationError):
                ledger.inspect_summary("G-MOCK-TEST")

            # 5. Deleting the ledger file while anchor exists MUST fail closed!
            led_p.unlink()
            with self.assertRaises(GradientAuthorizationError):
                ledger.inspect_summary("G-MOCK-TEST")

    def test_save_crash_inside_lease_aborts_so_root_resumes_and_anchor_heals_1_step_forward(self) -> None:
        """Catches re-audit P2 regression: failure before root JSON write ABORTs (not COMMIT), allowing clean resume; also verifies concurrent duplicate ROOT block and 1-record forward anchor crash healing."""
        with tempfile.TemporaryDirectory() as td:
            reg_p = Path(td) / "reg.json"
            led_p = Path(td) / "ledger.jsonl"
            _write_temp_registration(reg_p, max_steps=100, max_cpu=0.50, per_model=100)
            ledger = GradientAuthorityLedger(led_p, reg_p)

            # 1. Simulate failure during checkpoint/JSON save inside lease (before COMMIT)
            root_json = Path(td) / "root_996013.json"
            with self.assertRaises(OSError):
                with ledger.execution_lease("G-MOCK-TEST", reserved_steps=30, reserved_cpu_h=0.05, run_kind="ROOT", root_seed=996013) as lease:
                    lease.consume_step("m0")
                    raise OSError("simulated disk error before root JSON write")
            self.assertFalse(root_json.exists())

            # Because lease ABORTed (not COMMITted), root 996013 CAN be cleanly retried on resume using crash margin!
            with ledger.execution_lease("G-MOCK-TEST", reserved_steps=30, reserved_cpu_h=0.05, run_kind="ROOT", root_seed=996013) as lease2:
                # While lease2 is OPEN, a concurrent duplicate reservation for the SAME root 996013 MUST be blocked!
                with self.assertRaises(GradientAuthorizationError):
                    ledger.reserve_lease("G-MOCK-TEST", reserved_steps=30, reserved_cpu_h=0.05, run_kind="ROOT", root_seed=996013)
                lease2.consume_step("m0")
                root_json.write_text('{"root_seed": 996013}\n', encoding="utf-8")
            self.assertTrue(root_json.exists())
            summ = ledger.inspect_summary("G-MOCK-TEST")
            self.assertEqual(summ.aborted_charged_steps, 30)
            self.assertEqual(summ.committed_steps, 1)

            # 2. Simulate crash strictly between fsync(ledger append) and os.replace(anchor):
            # Roll anchor back by exactly 1 valid chained record -> must heal forward cleanly!
            lines = led_p.read_text(encoding="utf-8").splitlines()
            prev_rec = json.loads(lines[-2])
            ledger.anchor_path.write_text(
                json.dumps({"record_count": len(lines) - 1, "tip_sha256": prev_rec["entry_sha256"]}) + "\n",
                encoding="utf-8",
            )
            healed = ledger.inspect_summary("G-MOCK-TEST")
            self.assertEqual(healed.record_count, len(lines))
            anc_after = json.loads(ledger.anchor_path.read_text(encoding="utf-8"))
            self.assertEqual(anc_after["record_count"], len(lines))

    def test_multiprocess_concurrent_reservation_never_exceeds_cap(self) -> None:
        """Catches TOCTOU race between two concurrent OS processes reading the same budget."""
        with tempfile.TemporaryDirectory() as td:
            reg_p = Path(td) / "reg.json"
            led_p = Path(td) / "ledger.jsonl"
            _write_temp_registration(reg_p, max_steps=100, max_cpu=0.50)

            worker_code = (
                "import sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(REPO)!r})\n"
                "from mixdog_unified_001.core import GradientAuthorityLedger, GradientAuthorizationError\n"
                f"led = GradientAuthorityLedger(Path({str(led_p)!r}), Path({str(reg_p)!r}))\n"
                "try:\n"
                "    led.reserve_lease('G-MOCK-TEST', reserved_steps=60, reserved_cpu_h=0.20, run_kind='ROOT')\n"
                "    print('RESERVED')\n"
                "except GradientAuthorizationError:\n"
                "    print('BLOCKED')\n"
            )
            p1 = subprocess.Popen([sys.executable, "-B", "-c", worker_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            p2 = subprocess.Popen([sys.executable, "-B", "-c", worker_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            out1, err1 = p1.communicate(timeout=20)
            out2, err2 = p2.communicate(timeout=20)
            self.assertEqual(p1.returncode, 0, msg=err1)
            self.assertEqual(p2.returncode, 0, msg=err2)
            outcomes = sorted([out1.strip(), out2.strip()])
            self.assertEqual(outcomes, ["BLOCKED", "RESERVED"])
            summ = GradientAuthorityLedger(led_p, reg_p).inspect_summary("G-MOCK-TEST")
            self.assertEqual(summ.total_charged_steps, 60)


class TestG2CoreContractAndVerdicts(unittest.TestCase):
    """Verifies G-MIXDOG-02 mathematical controls, ownership, boundary, and verdict logic (0 grad steps)."""

    def test_zero_grad_contract_passes_end_to_end(self) -> None:
        """Verifies full G-MIXDOG-02 dry-run contract passes with 0 gradient steps executed and never touches real ledger."""
        rep = run_zero_grad_contract_check()
        self.assertEqual(rep["contract_overall"], "PASS")
        self.assertEqual(rep["smoke_seed"], 996037)
        self.assertEqual(rep["measured_gradient_steps"], 0)
        self.assertTrue(rep["authority_locked"])
        self.assertTrue(rep["g01_closed_blocked"])
        self.assertTrue(rep["g02_pending_blocked"])
        self.assertTrue(rep["train_step_without_lease_blocked"])
        self.assertLess(rep["energy_matching"]["out_rms_rel_diff"], 1e-6)
        self.assertAlmostEqual(rep["energy_matching"]["unit_innov_energy_full"], 1.0, places=5)
        self.assertAlmostEqual(rep["energy_matching"]["unit_innov_energy_rand"], 1.0, places=5)
        self.assertAlmostEqual(rep["energy_matching"]["unit_innov_energy_pass"], 1.0, places=5)
        self.assertEqual(rep["energy_matching"]["full_active_ops"], 4)
        self.assertEqual(rep["energy_matching"]["rand_independent_gate_quarantined"], 4)
        self.assertTrue(rep["ownership_audit"]["ok"])
        self.assertGreater(rep["gru_bottleneck_grad_norm"], 1e-4)
        self.assertFalse(REAL_LEDGER_PATH.exists())

    def test_symmetric_boundary_has_zero_context_ids(self) -> None:
        """Catches G-01 P2-5 boundary asymmetry: neither world nor neural core accepts context_ids."""
        self.assertNotIn("context_ids", EraTrajectoriesG2.__dataclass_fields__)
        self.assertNotIn("context_ids", inspect.signature(NeuralOperaG2.forward).parameters)
        self.assertNotIn("context_ids", inspect.signature(NeuralOperaG2.compute_losses).parameters)
        self.assertNotIn("context_ids", inspect.signature(NeuralOperaG2.train_step).parameters)

    def test_runtime_optimizer_ownership_guard_blocks_cross_owner_update(self) -> None:
        """Catches accidental cross-owner optimizer wiring before any optimizer.step() can mutate weights."""
        with tempfile.TemporaryDirectory() as td:
            reg_p = Path(td) / "reg.json"
            led_p = Path(td) / "ledger.jsonl"
            doc = {
                "registered_paths": [
                    {
                        "path_id": "G-MIXDOG-02",
                        "approval_state": "APPROVED",
                        "approved_total_steps_cap": 10,
                        "approved_cpu_hours_cap": 0.1,
                        "approved_step_cap_per_model": 10,
                    }
                ]
            }
            reg_p.write_text(json.dumps(doc), encoding="utf-8")
            ledger = GradientAuthorityLedger(led_p, reg_p)

            m = NeuralOperaG2(obs_dim=6, action_dim=2, horizon=2, y_dim=1, action_rank=2, passive_rank=2, residual_rank=2, seed=995991)
            w_before = [p.detach().clone() for p in m.parameters()]
            # Deliberately mis-wire shared encoder params into an optimizer passed for OWNER_Y!
            bad_opt = torch.optim.SGD(m.shared_grounded_parameters(), lr=0.1)
            with self.assertRaises(GradientAuthorizationError):
                with ledger.execution_lease("G-MIXDOG-02", reserved_steps=5, reserved_cpu_h=0.01, run_kind="PROBE") as lease:
                    m.train_step(
                        obs=torch.zeros(4, 6),
                        action=torch.zeros(4, 2),
                        future=torch.zeros(4, 2, 6),
                        unit_innovation_target=torch.zeros(4, 12),
                        optimizer=bad_opt,
                        lease=lease,
                        loss_key=m.OWNER_Y,
                        model_tag="miswired",
                        y=torch.zeros(4, 1),
                    )
            self.assertEqual(m.model_gradient_steps, 0)
            for pb, pa in zip(w_before, m.parameters()):
                self.assertTrue(torch.equal(pb, pa.detach()))

    def test_exact_ml_slab_readout_adapts_to_novel_vs_background_targets(self) -> None:
        """Verifies ExactMarginalLikelihoodSlabReadout separates novel vs background targets on n=24."""
        rng = np.random.default_rng(995992)
        n_tr, n_te = 24, 200
        zb_tr, zi_tr = rng.normal(size=(n_tr, 10)), rng.normal(size=(n_tr, 4))
        zb_te, zi_te = rng.normal(size=(n_te, 10)), rng.normal(size=(n_te, 4))
        w_nov = np.array([[1.2], [-1.0], [0.7], [-0.4]])
        w_bg = np.array([[1.1], [-0.9], [0.8], [0.5], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]])

        y_nov_tr = zi_tr @ w_nov + rng.normal(0.0, 0.2, size=(n_tr, 1))
        y_nov_te = zi_te @ w_nov + rng.normal(0.0, 0.2, size=(n_te, 1))
        fit_nov = ExactMarginalLikelihoodSlabReadout.fit(zb_tr, zi_tr, y_nov_tr)
        mse_ml_nov = float(np.mean((ExactMarginalLikelihoodSlabReadout.predict(fit_nov, zb_te, zi_te) - y_nov_te) ** 2))
        w14, b14 = ExactMarginalLikelihoodSlabReadout.fit_fixed_ridge(np.concatenate([zb_tr, zi_tr], axis=1), y_nov_tr, ridge=1.0)
        mse_r14_nov = float(np.mean((np.concatenate([zb_te, zi_te], axis=1) @ w14 + b14 - y_nov_te) ** 2))
        self.assertGreater(fit_nov.innov_prior_share, 0.70)
        self.assertLess(mse_ml_nov, mse_r14_nov)

        y_bg_tr = zb_tr @ w_bg + rng.normal(0.0, 0.2, size=(n_tr, 1))
        y_bg_te = zb_te @ w_bg + rng.normal(0.0, 0.2, size=(n_te, 1))
        fit_bg = ExactMarginalLikelihoodSlabReadout.fit(zb_tr, zi_tr, y_bg_tr)
        mse_ml_bg = float(np.mean((ExactMarginalLikelihoodSlabReadout.predict(fit_bg, zb_te, zi_te) - y_bg_te) ** 2))
        w14b, b14b = ExactMarginalLikelihoodSlabReadout.fit_fixed_ridge(np.concatenate([zb_tr, zi_tr], axis=1), y_bg_tr, ridge=1.0)
        mse_r14_bg = float(np.mean((np.concatenate([zb_te, zi_te], axis=1) @ w14b + b14b - y_bg_te) ** 2))
        self.assertLess(fit_bg.innov_prior_share, 0.30)
        self.assertLess(mse_ml_bg, mse_r14_bg * 1.10)

    def test_verdict_evaluator_catches_single_source_suppression_and_bg_regression(self) -> None:
        """Catches G-01 P2-2 bug: aggregate mean hiding s3 suppression MUST fail G2-H1, and bg regression MUST fail G2-H2."""
        def _make_record(i: int, s3_delta: float = 0.01, bg_ml_mse: float = 0.20) -> dict:
            jitter = 0.005 * ((i % 5) - 2)
            return {
                "root_seed": 996013 + i,
                "bank_diagnostics": {"rand_independent_gate_quarantined": 4, "rand_independent_gate_total": 4},
                "era6_bank_mse": {"bank_4era": 0.18 + jitter * 0.1, "bank_1era_matched": 0.24 + jitter * 0.1, "bank_1era_single": 0.26},
                "poison_probe": {
                    "clean_mse": 0.18,
                    "defended_mse": 0.181,
                    "explosive_quarantined": True,
                    "flip_quarantined": True,
                    "healthy_surviving": 4,
                    "healthy_total": 4,
                    "subtle_03_weight": 0.12,
                    "subtle_05_weight": 0.10,
                },
                "arms": {
                    "OPERA-G2-Full": {
                        "probes_dual_code": {
                            "s0_passive_osc": 0.85 + jitter,
                            "s1_action": 0.86 + jitter,
                            "s2_passive_ctx": 0.82 + jitter,
                            "s3_new_law": 0.55 + s3_delta + jitter,
                        },
                        "y2_factored": {
                            "mse_exact_ml_slab_innov": 0.19 + jitter * 0.2,
                            "mse_exact_ml_iso_14d": 0.23 + jitter * 0.2,
                            "mse_fixed_ridge_14d": 0.25,
                            "mse_fixed_ridge_4d": 0.20,
                        },
                        "y_bg_factored": {"mse_exact_ml_slab_innov": bg_ml_mse + jitter * 0.1, "mse_fixed_ridge_14d": 0.20},
                        "empirical_drift": {"raw_latent_rel_drift": 0.25 + jitter, "predictive_signature_rel_drift": 0.08 + jitter * 0.5},
                        "ownership_all_zero": True,
                        "max_enc_delta_during_tilt": 0.0,
                        "max_enc_delta_during_y": 0.0,
                    },
                    "OPERA-G2-RandomOp-Matched": {
                        "probes_dual_code": {"s0_passive_osc": 0.80, "s1_action": 0.80, "s2_passive_ctx": 0.80, "s3_new_law": 0.55},
                        "y2_factored": {"mse_exact_ml_slab_innov": 0.26 + jitter * 0.2, "mse_exact_ml_iso_14d": 0.27, "mse_fixed_ridge_14d": 0.28, "mse_fixed_ridge_4d": 0.27},
                        "y_bg_factored": {"mse_exact_ml_slab_innov": 0.21, "mse_fixed_ridge_14d": 0.21},
                        "ownership_all_zero": True,
                        "max_enc_delta_during_tilt": 0.0,
                        "max_enc_delta_during_y": 0.0,
                    },
                    "Passive-JEPA-G2": {
                        "probes_dual_code": {
                            "s0_passive_osc": 0.80 + jitter,
                            "s1_action": 0.78 + jitter,
                            "s2_passive_ctx": 0.78 + jitter,
                            "s3_new_law": 0.55 + jitter,
                        },
                        "y2_factored": {"mse_exact_ml_slab_innov": 0.27 + jitter * 0.2, "mse_exact_ml_iso_14d": 0.28, "mse_fixed_ridge_14d": 0.29, "mse_fixed_ridge_4d": 0.28},
                        "y_bg_factored": {"mse_exact_ml_slab_innov": 0.21, "mse_fixed_ridge_14d": 0.21},
                        "ownership_all_zero": True,
                        "max_enc_delta_during_tilt": 0.0,
                        "max_enc_delta_during_y": 0.0,
                    },
                    "Matched-Strong-GRU-G2": {
                        "y2_exact_ml_code_14d_mse": 0.27 + jitter * 0.2,
                        "y2_exact_ml_hidden_44d_mse": 0.25 + jitter * 0.2,
                        "y2_ridge_code_14d_mse": 0.28 + jitter * 0.2,
                        "y2_ridge_hidden_44d_mse": 0.26 + jitter * 0.2,
                    },
                },
            }

        # 1. All-passing synthetic set -> all 6 SUPPORTED
        good = evaluate_g_mixdog_02_verdicts([_make_record(i) for i in range(24)])
        for k, v in good["verdicts"].items():
            self.assertEqual(v, "SUPPORTED", msg=f"{k} failed on clean passing fixture")

        # 2. Positive mean (+0.05 on s0, +0.04 on s2) BUT s3 suppressed (-0.05) -> MUST fail G2-H1!
        suppressed = evaluate_g_mixdog_02_verdicts([_make_record(i, s3_delta=-0.05) for i in range(24)])
        self.assertEqual(suppressed["verdicts"]["G2-H1_per_source_coexistence"], "NOT_SUPPORTED")

        # 3. Catastrophic background regression (y_bg_control MSE 0.20 -> 0.28) -> MUST fail G2-H2!
        bg_bad = evaluate_g_mixdog_02_verdicts([_make_record(i, bg_ml_mse=0.28) for i in range(24)])
        self.assertEqual(bg_bad["verdicts"]["G2-H2_factored_knowledge_causality"], "NOT_SUPPORTED")


if __name__ == "__main__":
    unittest.main()
