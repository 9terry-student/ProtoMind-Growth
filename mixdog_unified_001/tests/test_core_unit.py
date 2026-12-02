"""Rigorous unit and adversarial-counterexample test suite for NOUS-OPERA Core.

Every single test names the exact defect or math-adversary counterexample it catches.
Run via: python -B -m unittest mixdog_unified_001/tests/test_core_unit.py
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mixdog_unified_001.core import (
    AuditRecord,
    CellLifecycle,
    CompositionalLibrary,
    DampedLikelihoodRatioEProcess,
    DecisionZone,
    FunctionalOperator,
    GRADIENT_EXECUTION_LOCK,
    GradientAuthorizationError,
    GradientLockedNeuralJEPA,
    GroundedDualRepresentation,
    IdentifiabilityInquiry,
    JointPoisonDefender,
    LawSplitRecord,
    LikelihoodSiteMessage,
    LineageAtom,
    MessageStatus,
    MetaSubspaceLearner,
    NOUSOperaCore,
    PredictiveOperatorBank,
    ProbeDesign,
    RealSchurBeliefFilter,
    SignBettingEProcess,
    SignInvariantChildPrior,
    StructuralHypothesis,
    SupportDomain,
    ThreeZonePredictiveGate,
    WitnessBuffer,
    authorized_gradient_context,
    basel_alpha_spend,
    functional_distance,
    fuse_messages,
    markov_hankel_signature,
    safe_bma_ingest,
    split_covariance_intersection,
    vovk_wang_merge,
)


class TestAdversarialInvariants(unittest.TestCase):
    def test_gl_coordinate_invariance_contra_mamba(self) -> None:
        """Catches ContraMamba M8a defect: arbitrary ill-conditioned GL(d) transforms must preserve functional signature."""
        rng = np.random.default_rng(995901)
        A = np.array([[0.85, 0.3, 0.0], [0.0, 0.6, 0.25], [0.0, 0.0, 0.4]])
        B = np.array([[1.0], [0.5], [-0.4]])
        C = np.array([[0.7, -0.3, 0.9]])
        # Ill-conditioned invertible similarity S
        S = np.array([[1.0, 5.0, -2.0], [0.2, 1.1, 3.0], [-0.5, 0.3, 1.2]])
        S_inv = np.linalg.inv(S)
        sig1 = markov_hankel_signature(A, B, C, horizon=10)
        sig2 = markov_hankel_signature(S @ A @ S_inv, S @ B, C @ S_inv, horizon=10)
        self.assertLess(float(np.linalg.norm(sig1 - sig2)), 1e-10)

    def test_real_schur_handles_nonnormal_counterexample(self) -> None:
        """Catches math-adversary C2: non-normal A=[[0.9, 1], [0, 0.5]] must preserve off-diagonal coupling."""
        A = np.array([[0.9, 1.0], [0.0, 0.5]])
        B = np.array([[0.0], [1.0]])
        C = np.array([[1.0, 0.0]])
        filt = RealSchurBeliefFilter(A, B, C, Q_proc=0.01 * np.eye(2), R_obs=0.05 * np.eye(1))
        self.assertGreater(filt.coupling_norm(1), 0.9)
        self.assertTrue(filt.can_split_safely(1, min_gap=0.1))
        y_pred, mean, cov = filt.step(np.array([1.0]), np.array([0.2]))
        self.assertEqual(y_pred.shape, (1,))
        self.assertEqual(mean.shape, (2,))
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(cov))), 0.0)

    def test_arbitrary_k_split_ci_handles_5_senders(self) -> None:
        """Catches LCN-1 flm._simplex k<=3 bug: k=5 senders must all contribute with valid PSD fused covariance."""
        rng = np.random.default_rng(995902)
        design = ProbeDesign("p5", rng.normal(size=(6, 3)))
        sup = SupportDomain.from_samples(design.probe_inputs)
        msgs = []
        for i in range(5):
            # Empty/unknown lineage forces Split-CI
            msgs.append(
                LikelihoodSiteMessage(
                    sender_id=f"s{i}",
                    design_id="p5",
                    mean=np.ones(6) * (1.0 + 0.02 * i),
                    cov=0.2 * np.eye(6),
                    lineage=frozenset(),
                    status=MessageStatus.B_CALIBRATED_POST,
                    support=sup,
                    root_count=4,
                )
            )
        mean_f, cov_f, mode = fuse_messages(msgs, mode="auto")
        self.assertEqual(mode, "split_ci")
        self.assertEqual(mean_f.shape, (6,))
        self.assertGreater(float(np.min(np.linalg.eigvalsh(cov_f))), 0.0)
        # Consistent with shared truth ~ 1.04
        self.assertLess(float(np.max(np.abs(mean_f - 1.04))), 0.15)

    def test_sign_invariant_child_prior_survives_sign_flip(self) -> None:
        """Catches ASTRA A-4 / math-adversary C5: child = -parent must match +parent MSE under sign-invariant prior."""
        rng = np.random.default_rng(995903)
        d = 10
        w_parent = np.zeros(d)
        w_parent[0] = 2.0
        cp = SignInvariantChildPrior("p0", parent_revision=1, parent_direction=w_parent, lam_perp=5.0, lam_par=0.05)
        X = rng.normal(size=(8, d))
        noise = rng.normal(0, 0.1, size=8)
        w_pos, _ = cp.fit_child(X, X @ w_parent + noise)
        w_neg, _ = cp.fit_child(X, X @ (-w_parent) + noise)
        err_pos = float(np.linalg.norm(w_pos - w_parent))
        err_neg = float(np.linalg.norm(w_neg - (-w_parent)))
        self.assertLess(abs(err_pos - err_neg), 0.15)
        self.assertTrue(cp.is_valid_for_parent(1))
        self.assertFalse(cp.is_valid_for_parent(2))

    def test_compensating_poison_pair_detected_jointly(self) -> None:
        """Catches math-adversary C4: compensating pair (a+delta, b-delta) must be localized jointly."""
        defender = JointPoisonDefender(alpha=0.01)
        a_true, b_true, delta = 1.0, 2.0, 0.8
        borrowed_theta = np.array([a_true + delta, b_true - delta, 0.5])
        borrowed_cov = np.diag([0.001, 0.001, 0.001])
        own_anchor_theta = np.array([a_true, b_true, 0.5])
        own_anchor_prec = np.diag([20.0, 20.0, 20.0])  # n_k = n_l = 20
        rep = defender.detect_compensating_group(borrowed_theta, borrowed_cov, own_anchor_theta, own_anchor_prec)
        self.assertIn(0, rep.evicted_indices)
        self.assertIn(1, rep.evicted_indices)
        self.assertNotIn(2, rep.evicted_indices)
        self.assertLess(rep.joint_discrepancy_pvalue, 0.01)

    def test_explosive_poison_zero_healthy_eviction(self) -> None:
        """Catches F014-N Exp E 27/30 normal-cell eviction: explosive poison must be evicted with 0 healthy cells lost."""
        rng = np.random.default_rng(995904)
        n = 120
        h0 = rng.normal(0, 1.0, size=n)
        h1 = rng.normal(0, 1.0, size=n)
        h2 = rng.normal(0, 1.0, size=n)
        y = h0 + h1 + h2 + rng.normal(0, 0.2, size=n)
        poison = rng.normal(0, 500.0, size=n)
        defender = JointPoisonDefender(alpha=0.01)
        evicted, surviving = defender.defend_additive_cells([h0, h1, poison, h2], y)
        self.assertEqual(evicted, [2])
        self.assertEqual(surviving, [0, 1, 3])

    def test_unidentifiable_menu_emits_defer_imprecise(self) -> None:
        """Catches F015-O Study B forced 'partial': unidentifiable action menu must emit DEFER_IMPRECISE + query."""
        # Two hypotheses with identical distributions on action dim 0 (menu only varies dim 0), differing on dim 1
        h_same = StructuralHypothesis(
            hypothesis_id="same",
            predictive=lambda a: (np.array([a[0] + 0.0 * a[1]]), np.array([[0.25]])),
        )
        h_common = StructuralHypothesis(
            hypothesis_id="common",
            predictive=lambda a: (np.array([a[0] + 1.5 * a[1]]), np.array([[0.25]])),
        )
        menu = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])  # dim 1 never intervened on!
        inq = IdentifiabilityInquiry(tau_id=1e-3, seed=995905)
        res = inq.precheck([h_same, h_common], menu)
        self.assertEqual(res.zone, DecisionZone.DEFER_IMPRECISE)
        self.assertGreaterEqual(len(res.queries), 1)
        # Missing intervention direction must align with dim 1
        q_dir = res.queries[0].kl_ascent_direction
        self.assertIsNotNone(q_dir)
        self.assertGreater(abs(float(q_dir[1])), 0.9)

    def test_gradient_lock_and_no_grad_inspection(self) -> None:
        """Catches unauthorized gradient execution: default lock MUST raise GradientAuthorizationError."""
        import torch

        self.assertTrue(GRADIENT_EXECUTION_LOCK)
        m = GradientLockedNeuralJEPA(obs_dim=6, action_dim=3, horizon=2, y_dim=1, action_rank=2, passive_rank=2)
        plan = m.inspect_plan_no_grad(batch_size=8)
        self.assertTrue(plan.ok)
        self.assertTrue(plan.gradient_buffers_ok)
        self.assertTrue(plan.no_grad_executed)
        self.assertEqual(len(plan.unowned_parameters), 0)
        self.assertEqual(len(plan.multiply_owned_parameters), 0)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        with self.assertRaises(GradientAuthorizationError):
            m.train_step(torch.zeros(4, 6), torch.zeros(4, 3), torch.zeros(4, 2, 6), torch.zeros(4, 1), opt, None)

    def test_high_dim_support_domain_calibration(self) -> None:
        """Regression test: catches dimension-blind mahalanobis_cap=9.0 rejecting in-distribution d=12 probes."""
        rng = np.random.default_rng(995907)
        train_x = rng.normal(size=(60, 12))
        test_in = rng.normal(size=(40, 12))
        test_out = rng.normal(loc=5.0, scale=1.0, size=(40, 12))
        sup = SupportDomain.from_samples(train_x)
        self.assertGreater(sup.coverage_fraction(test_in), 0.85)
        self.assertLess(sup.coverage_fraction(test_out), 0.05)

    def test_passive_identifiability_rejects_pure_noise(self) -> None:
        """Regression test (P1 #1): rejects i.i.d. N(0,I), context scale mixtures, per-sample heavy-tailed mixtures, and t_5."""
        false_certs_iid = 0
        false_certs_ctx_sph = 0
        false_certs_twoscale = 0
        false_certs_t5 = 0
        scales = [0.4, 0.7, 1.1, 1.6, 2.2, 2.8, 3.5, 1.0, 2.5]
        ctx_sph = np.repeat(np.arange(9), 30)
        for s in range(25):
            rng = np.random.default_rng(995910 + s)
            z = rng.normal(size=(180, 2))
            ctx = np.repeat(np.arange(9), 20)
            rep = GroundedDualRepresentation.check_passive_identifiability(z, ctx, seed=995910 + s)
            if rep.variance_modulation_ok or rep.identifiable:
                false_certs_iid += 1
            # Context-level spherical scale mixture z = s_c * N(0, I_2)
            z_sph = np.vstack([scales[c] * rng.normal(size=(30, 2)) for c in range(9)])
            rep_sph = GroundedDualRepresentation.check_passive_identifiability(z_sph, ctx_sph, seed=995910 + s)
            if rep_sph.variance_modulation_ok or rep_sph.non_gaussianity_ok or rep_sph.identifiable:
                false_certs_ctx_sph += 1
            # Per-sample heavy-tailed spherical two-scale mixture s in {0.6, 2.5}
            z_two = rng.choice([0.6, 2.5], size=(270, 1)) * rng.normal(size=(270, 2))
            rep_two = GroundedDualRepresentation.check_passive_identifiability(z_two, ctx_sph, seed=995910 + s)
            if rep_two.non_gaussianity_ok or rep_two.identifiable:
                false_certs_twoscale += 1
            # Multivariate t_5 (spherical heavy tails)
            z_t5 = rng.normal(size=(270, 2)) / np.sqrt(rng.chisquare(5, size=(270, 1)) / 5.0)
            rep_t5 = GroundedDualRepresentation.check_passive_identifiability(z_t5, ctx_sph, seed=995910 + s)
            if rep_t5.non_gaussianity_ok or rep_t5.identifiable:
                false_certs_t5 += 1
        self.assertLessEqual(false_certs_iid, 1)
        self.assertLessEqual(false_certs_ctx_sph, 1)
        self.assertLessEqual(false_certs_twoscale, 1)
        self.assertLessEqual(false_certs_t5, 1)
        # Positive power check: rotated independent Uniform sources must be certified
        rng_pos = np.random.default_rng(995939)
        th = 0.42
        Q = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        z_uni = rng_pos.uniform(-1.0, 1.0, size=(300, 2)) @ Q.T
        rep_uni = GroundedDualRepresentation.check_passive_identifiability(z_uni, np.zeros(300, dtype=int), seed=995939)
        self.assertTrue(rep_uni.non_gaussianity_ok and rep_uni.identifiable)

    def test_predictive_gate_unbiased_under_noisy_reference_and_deduplicates(self) -> None:
        """Regression test (P1 #2): default call (NO extra args!) on true law vs noisy ref SD=0.10, eps=0.08 must NOT falsify."""
        rng = np.random.default_rng(995940)
        gate_default = ThreeZonePredictiveGate(eps=0.08, alpha=0.05)
        for step in range(1, 51):
            r = rng.normal(0.0, 0.10, size=12)
            res = gate_default.update(np.zeros(12), r, step=step)
            self.assertNotEqual(res.zone, DecisionZone.FALSIFY)
        # Broken law on default call (shift=0.6, noisy ref SD=0.10) MUST eventually FALSIFY
        gate_brk = ThreeZonePredictiveGate(eps=0.08, alpha=0.05)
        saw_falsify = False
        for step in range(1, 61):
            r = 0.6 + rng.normal(0.0, 0.10, size=12)
            if gate_brk.update(np.zeros(12), r, step=step).zone == DecisionZone.FALSIFY:
                saw_falsify = True
                break
        self.assertTrue(saw_falsify)
        # Re-submitting a fixed non-zero gap 20 times MUST be deduplicated and never escalate to FALSIFY
        gate_dup = ThreeZonePredictiveGate(eps=0.08, alpha=0.05)
        fixed_ref = np.full(10, 0.12)
        for step in range(1, 21):
            res_d = gate_dup.update(np.zeros(10), fixed_ref, step=step)
            self.assertNotEqual(res_d.zone, DecisionZone.FALSIFY)
            if step > 1:
                self.assertTrue(res_d.duplicate_ignored)

    def test_opera_core_rejected_composition_and_identifiable_plan_inquiry(self) -> None:
        """Regression tests (P1 #3/#4): catches CellLifecycle.REJECTED and ActionChoice.net_value crashes in NOUSOperaCore."""
        rng = np.random.default_rng(995975)
        core = NOUSOperaCore(obs_dim=4, action_dim=2, law_dim=6, horizon=2, seed=995975)
        X = rng.normal(size=(80, 4))
        y_lin = 0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.4 * X[:, 2] + rng.normal(0, 0.1, 80)
        rej = core.propose_and_score_composition("bad_cand", lambda x: np.tanh(x[:, 0] * x[:, 1]), X, y_lin)
        self.assertFalse(rej["admitted"])
        self.assertEqual(rej["lifecycle"], CellLifecycle.REJECTED.value)

        h0 = StructuralHypothesis("h0", lambda a: (np.array([a[0]]), np.array([[0.25]])))
        h1 = StructuralHypothesis("h1", lambda a: (np.array([a[0] + 1.5 * a[1]]), np.array([[0.25]])))
        pre, choice = core.plan_inquiry(
            [h0, h1], np.array([0.5, 0.5]), np.array([[0.0, 20.0], [20.0, 0.0]]),
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]]),
        )
        self.assertTrue(pre.all_identifiable)
        self.assertIsNotNone(choice)
        self.assertEqual(choice.action_index, 2)

        # Regression test (P2): discover_residual_hypotheses takes raw observations and finds true axis-2 residual spike
        base_h = StructuralHypothesis("base3", lambda a: (np.array([3.0 * a[0], 0.0, 0.0]), 0.05 * np.eye(3)))
        acts_r = rng.normal(size=(120, 2))
        obs_r = np.column_stack([3.0 * acts_r[:, 0], np.zeros(120), 1.2 * acts_r[:, 1]]) + rng.normal(0.0, 0.1, size=(120, 3))
        hyps_r = core.discover_residual_hypotheses(base_h, acts_r, obs_r, max_directions=1)
        self.assertEqual(len(hyps_r), 1)
        mu_shifted, _ = hyps_r[0].moments(np.array([0.0, 2.0]))
        self.assertGreater(abs(mu_shifted[2]), 1.5)
        self.assertLess(abs(mu_shifted[0]), 0.3)

    def test_meta_growth_zero_forced_promotion_high_snr_isotropic(self) -> None:
        """Regression test (P1 #3): high-SNR isotropic world (D=8, psi_var=0.1, slab_var=0.25, noise SD=0.1) must not force LIVE."""
        live_hits = 0
        for w in range(10):
            seed = 995950 + w
            rng = np.random.default_rng(seed)
            learner = MetaSubspaceLearner(dim=8, alpha=0.05, slab_var=0.25, seed=seed)
            for era in range(1, 25):
                psi = rng.normal(0.0, math.sqrt(0.1), size=8)
                p1 = psi + rng.normal(0.0, 0.1, size=8)
                p2 = psi + rng.normal(0.0, 0.1, size=8)
                X_tr = rng.normal(size=(6, 8))
                y_tr = X_tr @ psi + rng.normal(0.0, 0.1, size=6)
                X_va = rng.normal(size=(16, 8))
                y_va = X_va @ psi + rng.normal(0.0, 0.1, size=16)
                learner.evaluate_and_update_eprocess(era, X_tr, y_tr, X_va, y_va, 0.01)
                learner.ingest_law(LawSplitRecord(f"I{era}", era, p1, p2, frozenset({LineageAtom("i", seed, era, 0)})))
            if learner.ever_live:
                live_hits += 1
        self.assertEqual(live_hits, 0)

    def test_exchange_and_defend_fom_rejects_design_mismatch_and_evicts_poison(self) -> None:
        """Regression test (P2 #8): catches silent design_id relabeling and missing poison defense in opera_core."""
        rng = np.random.default_rng(995970)
        core = NOUSOperaCore(obs_dim=4, action_dim=2, law_dim=6, horizon=2, seed=995970)
        design = ProbeDesign("d_good", rng.normal(size=(10, 6)))
        psi = rng.normal(size=6)
        X1, X2 = rng.normal(size=(20, 6)), rng.normal(size=(20, 6))
        core.discover_law_era(
            "law_1", X1, X1 @ psi + rng.normal(0, 0.1, 20), X2, X2 @ psi + rng.normal(0, 0.1, 20),
            rng.normal(size=(4, 6)), rng.normal(size=4), rng.normal(size=(8, 6)), rng.normal(size=8),
            design, noise_var=0.01, root_id=995970,
        )
        sig = core.operators["law_1"].signature(design)
        wrong_design_msg = LikelihoodSiteMessage(
            sender_id="bad_design", design_id="d_WRONG", mean=sig.flat_mean(), cov=sig.cov,
            lineage=frozenset(), status=MessageStatus.A_OWN_LIKELIHOOD, support=sig.support,
        )
        with self.assertRaises(ValueError):
            core.exchange_and_defend_fom("law_1", [wrong_design_msg], design)
        poison_msg = LikelihoodSiteMessage(
            sender_id="poison", design_id="d_good", mean=sig.flat_mean() + 30.0, cov=0.01 * np.eye(sig.flat_mean().size),
            lineage=frozenset(), status=MessageStatus.A_OWN_LIKELIHOOD, support=sig.support,
        )
        res = core.exchange_and_defend_fom("law_1", [poison_msg], design)
        self.assertIn("poison", res["evicted_senders"])
        self.assertEqual(res["bma_ext_weight"], 0.0)

    def test_closed_loop_opera_core_end_to_end(self) -> None:
        """Smoke-tests full NOUSOperaCore closed loop across all subsystems with 0 gradient steps."""
        rng = np.random.default_rng(995906)
        core = NOUSOperaCore(obs_dim=4, action_dim=2, law_dim=8, horizon=2, seed=995906)
        obs = rng.normal(size=(60, 4))
        act = rng.normal(size=(60, 2))
        fut = np.stack([0.6 * obs + np.pad(act, ((0, 0), (0, 2))) + rng.normal(0, 0.1, (60, 4)) for _ in range(2)], axis=1)
        ctx = np.repeat(np.arange(6), 10)
        rep_info = core.observe_and_update_representation(obs, act, fut, context=ctx)
        self.assertEqual(rep_info["n_witnesses"], 60)

        # Shared probe design and 6 eras of novel laws from a rank-2 meta-subspace
        V_true, _ = np.linalg.qr(rng.normal(size=(8, 2)))
        design = ProbeDesign("ref_8d", rng.normal(size=(16, 8)))
        for era in range(6):
            psi = V_true @ rng.normal(0, 1.5, size=2)
            X1, X2 = rng.normal(size=(20, 8)), rng.normal(size=(20, 8))
            y1 = X1 @ psi + rng.normal(0, 0.2, 20)
            y2 = X2 @ psi + rng.normal(0, 0.2, 20)
            Xtr, Xva = rng.normal(size=(4, 8)), rng.normal(size=(16, 8))
            ytr = Xtr @ psi + rng.normal(0, 0.2, 4)
            yva = Xva @ psi + rng.normal(0, 0.2, 16)
            core.discover_law_era(f"law_{era}", X1, y1, X2, y2, Xtr, ytr, Xva, yva, design, noise_var=0.04)

        self.assertGreaterEqual(core.meta_learner.rank, 1)
        # Child prior invalidation on parent revision
        core.register_child_prior("child_0", "law_0")
        stale = core.revise_operator("law_0", core.operators["law_0"])
        self.assertEqual(stale, ["child_0"])
        self.assertGreater(len(core.audit_log), 6)

    def test_scoped_gradient_context_rejects_unapproved_and_restores_lock(self) -> None:
        """Catches global lock leakage: unapproved paths fail and exceptions ALWAYS restore GRADIENT_EXECUTION_LOCK."""
        import mixdog_unified_001.core.neural_jepa as nj

        self.assertTrue(nj.GRADIENT_EXECUTION_LOCK)
        with self.assertRaises(GradientAuthorizationError):
            with authorized_gradient_context("UNAPPROVED-PATH", "UNAPPROVED-PATH:tok"):
                pass
        with self.assertRaises(GradientAuthorizationError):
            with authorized_gradient_context("G-MIXDOG-01", "WRONG_PREFIX:tok"):
                pass
        try:
            with authorized_gradient_context("G-MIXDOG-01", "G-MIXDOG-01:test_restore", max_total_steps=10):
                self.assertFalse(nj.GRADIENT_EXECUTION_LOCK)
                raise RuntimeError("simulated interruption")
        except RuntimeError:
            pass
        self.assertTrue(nj.GRADIENT_EXECUTION_LOCK)
        self.assertTrue(nj.is_gradient_locked())
        self.assertEqual(len(nj.GRADIENT_AUTHORIZATION_ALLOWLIST), 0)
        # Regression (P2-7 & P1-1): live lock helper MUST reflect unlocked state inside context,
        # and exhausted cumulative prior_executed_steps MUST be blocked before unlocking.
        with authorized_gradient_context("G-MIXDOG-01", "G-MIXDOG-01:live_check", max_total_steps=10):
            self.assertFalse(nj.is_gradient_locked())
        self.assertTrue(nj.is_gradient_locked())
        with self.assertRaises(GradientAuthorizationError):
            with authorized_gradient_context(
                "G-MIXDOG-01", "G-MIXDOG-01:exhausted", max_total_steps=96000, prior_executed_steps=96000
            ):
                pass
        self.assertTrue(nj.is_gradient_locked())

    def test_neural_gradient_ownership_and_exact_on_subspace_refresh(self) -> None:
        """Catches y-readout or tilt gradient leakage into shared encoder and verifies exact O(n) action covariance."""
        import torch

        m = GradientLockedNeuralJEPA(
            obs_dim=6, action_dim=2, horizon=2, y_dim=1, action_rank=2, passive_rank=2,
            residual_rank=2, operator_ids=("op0", "op1"), seed=995981,
        )
        plan = m.inspect_plan_no_grad(batch_size=8)
        self.assertTrue(plan.ok)
        gen = torch.Generator().manual_seed(995981)
        obs = torch.randn(24, 6, generator=gen)
        act = torch.randn(24, 2, generator=gen)
        fut = torch.randn(24, 2, 6, generator=gen)
        y = torch.randn(24, 1, generator=gen)
        prior = torch.randn(24, 12, generator=gen)
        m.refresh_subspaces(obs, act, fut)
        audit = m.verify_gradient_ownership(obs, act, fut, y, prior_operator_pred=prior)
        self.assertTrue(audit.ok)
        self.assertEqual(audit.max_y_to_shared_grad, 0.0)
        self.assertEqual(audit.max_tilt_to_shared_grad, 0.0)
        self.assertEqual(audit.max_tilt_to_y_grad, 0.0)
        # Regression: action_coords MUST preserve controllable state even when action == action_mean (a_t = 0)
        with torch.no_grad():
            a_zero = m.action_mean.expand(obs.shape[0], -1)
            out_a0 = m.forward(obs, a_zero)
        self.assertGreater(float(out_a0.action_coords.std()), 0.1)

    def test_predictive_operator_bank_quarantines_poison_and_preserves_healthy(self) -> None:
        """Catches poisoned operator propagation into sg(O): ThreeZonePredictiveGate must quarantine toxic operators."""
        rng = np.random.default_rng(995982)
        obs = rng.normal(size=(240, 6))
        act = rng.normal(size=(240, 2))
        W_true = rng.normal(0.0, 0.6, size=(8, 4))
        target = np.concatenate([obs, act], axis=1) @ W_true + rng.normal(0.0, 0.1, size=(240, 4))
        bank = PredictiveOperatorBank(obs_dim=6, action_dim=2, target_dim=4, n_rff=32, seed=995982)
        bank.fit_and_add_operator("healthy_0", obs[:140], act[:140], target[:140])
        ref_W = bank.operators["healthy_0"]
        bank.inject_external_operator("poison_explosive", rng.normal(0.0, 12.0, size=ref_W.shape))
        bank.inject_external_operator("poison_flip", -2.5 * ref_W)
        statuses = bank.calibrate_and_gate(obs[140:], act[140:], target[140:], eps_tol=0.20, alpha=0.01)
        self.assertEqual(statuses["healthy_0"], "ACTIVE")
        self.assertEqual(statuses["poison_explosive"], "QUARANTINED")
        self.assertEqual(statuses["poison_flip"], "QUARANTINED")
        self.assertEqual(bank.weights["poison_explosive"], 0.0)
        self.assertEqual(bank.weights["poison_flip"], 0.0)


if __name__ == "__main__":
    unittest.main()
