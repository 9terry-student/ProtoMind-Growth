"""Contract, boundary, lock, and mathematical invariant tests for P1ST-001.

Uses strictly non-reporting unit-test seeds in 1100001-1100099.
"""

from __future__ import annotations

import ast
from pathlib import Path
import numpy as np
import pytest
import torch

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner, parallel_sum_psd
from mixdog_phase1_single_tool.core.neural_co_jepa_g5 import (
    EXECUTED_GRADIENT_STEPS_G_MIXDOG_05,
    GRADIENT_LOCK_G_MIXDOG_05,
    NeuralCOJEPAConfig,
    NeuralCOJEPAG5,
)
from mixdog_phase1_single_tool.core.types import AffineOperator, EpisodeBatch
from mixdog_phase1_single_tool.eval.metrics import coordinate_alignment, slope_recovery_mae
from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes


PKG_ROOT = Path(__file__).resolve().parent.parent


def test_core_zero_eval_and_zero_legacy_imports() -> None:
    """P05/P18 boundary: core/ never imports eval/ or any legacy UFR/ProtoMind module."""
    forbidden = (
        "eval",
        "scalar_worlds",
        "baselines_nongrad",
        "metrics",
        "mixdog_unified_001",
        "mixdog_unified_002",
        "mixdog_unified_003",
        "kcd",
        "kcloom",
        "hcd",
        "loom0",
    )
    core_files = sorted((PKG_ROOT / "core").glob("*.py"))
    assert len(core_files) >= 3
    for fpath in core_files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name.split("."), f"{fpath.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    assert bad not in mod.split("."), f"{fpath.name} imports from {mod}"


def test_g_mixdog_05_gradient_lock_and_zero_step_dry_run() -> None:
    """Authority boundary: G-MIXDOG-05 is locked, 0 steps executed, train_step raises PermissionError."""
    assert GRADIENT_LOCK_G_MIXDOG_05 is True
    assert EXECUTED_GRADIENT_STEPS_G_MIXDOG_05 == 0
    cfg = NeuralCOJEPAConfig(obs_dim=10, n_actions=6, hidden_dim=32)
    model = NeuralCOJEPAG5(cfg)
    before = [p.detach().clone() for p in model.parameters()]

    with pytest.raises(PermissionError):
        model.train_step()

    g = torch.Generator().manual_seed(1100001)
    x0 = torch.randn(32, 10, generator=g)
    x1 = torch.randn(32, 10, generator=g)
    x2 = torch.randn(32, 10, generator=g)
    a0 = torch.randint(0, 6, (32,), generator=g)
    a1 = torch.randint(0, 6, (32,), generator=g)
    out = model.compute_loss_dry_run(x0, a0, x1, a1, x2)
    assert torch.isfinite(out["loss"])
    for p_before, p_after in zip(before, model.parameters()):
        assert p_after.grad is None
        assert torch.equal(p_before, p_after)


def test_parallel_sum_kernel_exclusion_invariant() -> None:
    """T4 invariant: ker(P : Q) = ker(P) + ker(Q) including mixtures of both kernels."""
    # Dim 0: active in both; Dim 1: ker(P) (predictable nuisance); Dim 2: ker(Q) (action echo)
    p_mat = np.diag([2.0, 0.0, 3.0])
    q_mat = np.diag([4.0, 5.0, 0.0])
    # Rotate into a nontrivial basis
    rng = np.random.default_rng(1100002)
    rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    p_rot = rot @ p_mat @ rot.T
    q_rot = rot @ q_mat @ rot.T

    cp = parallel_sum_psd(p_rot, q_rot)
    assert np.allclose(cp, cp.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(cp)
    assert np.min(eigvals) >= -1e-12

    v_active = rot[:, 0]
    v_nuis = rot[:, 1]
    v_echo = rot[:, 2]
    v_mix = 0.7 * v_nuis - 1.3 * v_echo

    # Active direction has exact harmonic value (2*4)/(2+4) = 4/3
    assert np.isclose(float(v_active @ cp @ v_active), 4.0 / 3.0, atol=1e-10)
    # Pure nuisance, pure echo, and arbitrary mixture all lie strictly in ker(P : Q)
    assert abs(float(v_nuis @ cp @ v_nuis)) < 1e-12
    assert abs(float(v_echo @ cp @ v_echo)) < 1e-12
    assert abs(float(v_mix @ cp @ v_mix)) < 1e-12


def test_algebraic_distance_sign_flip_invariance() -> None:
    """D2.4 invariant: L2(N(0,1)) operator distance is strictly invariant to latent sign flip."""
    op1 = AffineOperator(a=1.35, b=0.45)
    op2 = AffineOperator(a=1.0, b=-0.25)
    op1_flip = AffineOperator(a=1.35, b=-0.45)
    op2_flip = AffineOperator(a=1.0, b=0.25)
    assert np.isclose(op1.l2_std_distance(op2), op1_flip.l2_std_distance(op2_flip), atol=1e-15)


def test_unavailable_contract_on_degenerate_inputs() -> None:
    """P11 contract: degenerate observations or missing actions return UNAVAILABLE."""
    rng = np.random.default_rng(1100003)
    # Too few episodes
    tiny = EpisodeBatch(
        obs=rng.standard_normal((5, 4, 10)),
        actions=rng.integers(0, 6, size=(5, 3)),
        n_actions=6,
    )
    diag1 = COJEPALearner(seed=1100003).fit(tiny)
    assert diag1.status == "UNAVAILABLE"

    # Constant observations
    const_batch = EpisodeBatch(
        obs=np.ones((30, 5, 10)),
        actions=rng.integers(0, 6, size=(30, 4)),
        n_actions=6,
    )
    diag2 = COJEPALearner(seed=1100004).fit(const_batch)
    assert diag2.status == "UNAVAILABLE"

    # Missing action (action 5 never occurs)
    miss_act = EpisodeBatch(
        obs=rng.standard_normal((30, 5, 10)),
        actions=rng.integers(0, 5, size=(30, 4)),
        n_actions=6,
    )
    diag3 = COJEPALearner(seed=1100005).fit(miss_act)
    assert diag3.status == "UNAVAILABLE"


def test_smoke_sow1_approves_and_sow4_abstains() -> None:
    """Smoke sanity check (unit test seeds 1100011, 1100012): SOW-1 approves, SOW-4 abstains."""
    spec1 = create_world_spec("SOW-1", seed=1100011, obs_noise_std=0.01)
    rng1 = np.random.default_rng(1100011)
    ds1 = sample_episodes(spec1, n_episodes=160, horizon=6, rng=rng1)
    learner1 = COJEPALearner(mode="co_jepa", seed=1100011)
    diag1 = learner1.fit(ds1.batch)
    assert diag1.status == "APPROVED", f"SOW-1 failed: {diag1}"
    assert diag1.monotonic_descent_verified is True

    test1 = sample_episodes(spec1, n_episodes=60, horizon=6, rng=rng1)
    z_test1 = learner1.encode(test1.batch.obs.reshape(-1, 10))
    align1 = coordinate_alignment(z_test1, test1.canonical_u.reshape(-1))
    assert align1["abs_corr"] > 0.90, f"Low SOW-1 alignment: {align1}"
    assert slope_recovery_mae(learner1, spec1) < 0.12

    spec4 = create_world_spec("SOW-4", seed=1100012, obs_noise_std=0.01)
    rng4 = np.random.default_rng(1100012)
    ds4 = sample_episodes(spec4, n_episodes=160, horizon=6, rng=rng4)
    learner4 = COJEPALearner(mode="co_jepa", seed=1100012)
    diag4 = learner4.fit(ds4.batch)
    assert diag4.status == "ABSTAIN", f"SOW-4 false approval: {diag4}"


def test_schur_complement_cancels_mixed_nuisance_in_kernel() -> None:
    """F-003 regression: catches hard projection onto ran(S_cp) failing to cancel mixed static nuisance."""
    rng = np.random.default_rng(1100013)
    n_ep, horizon = 120, 5
    gens = [(1.0, 0.0), (1.0, 0.35), (1.0, -0.35), (1.25, 0.0), (0.8, 0.0), (1.25, 0.35)]
    u = np.zeros((n_ep, horizon + 1), dtype=np.float64)
    u[:, 0] = rng.uniform(-0.65, 0.65, size=n_ep)
    acts = rng.integers(0, 6, size=(n_ep, horizon), dtype=np.int64)
    for t in range(horizon):
        for a, (g, d) in enumerate(gens):
            m = acts[:, t] == a
            u[m, t + 1] = g * u[m, t] + d
    # Static nuisance nu in ker(S_null) heavily mixed into channel 0: x0 = u + 2.5*nu, x1 = nu
    nu = np.repeat(rng.normal(0.0, 1.0, size=(n_ep, 1)), horizon + 1, axis=1)
    obs = np.stack([u + 2.5 * nu, nu, u * 0.5 - 1.2 * nu, rng.normal(0.0, 1.0, size=u.shape)], axis=-1)
    batch = EpisodeBatch(obs=obs, actions=acts, n_actions=6)

    learner = COJEPALearner(mode="co_jepa", n_landmarks=24, max_pca_dim=16, seed=1100013)
    diag = learner.fit(batch)
    assert diag.status == "APPROVED", f"Schur nuisance cancellation failed: {diag}"
    assert diag.monotonic_descent_verified is True

    z = learner.encode(obs.reshape(-1, 4))
    assert coordinate_alignment(z, u.reshape(-1))["abs_corr"] > 0.99
    assert coordinate_alignment(z, nu.reshape(-1))["abs_corr"] < 0.05


def test_unavailable_refit_clears_stale_state_and_transfer_never_leaks_truth() -> None:
    """F-004 regression: UNAVAILABLE refit must clear prior state; constant encoder transfer never uses u_src[2]."""
    from mixdog_phase1_single_tool.eval.metrics import eval_two_pair_relational_transfer

    # 1. Refit with insufficient data after an approved fit must clear old model state
    spec1 = create_world_spec("SOW-1", seed=1100014, obs_noise_std=0.01)
    rng = np.random.default_rng(1100014)
    ds1 = sample_episodes(spec1, n_episodes=120, horizon=5, rng=rng)
    learner = COJEPALearner(mode="co_jepa", seed=1100501)
    assert learner.fit(ds1.batch).status == "APPROVED"

    tiny = EpisodeBatch(
        obs=rng.standard_normal((5, 4, 10)),
        actions=rng.integers(0, 6, size=(5, 3)),
        n_actions=6,
    )
    diag_bad = learner.fit(tiny)
    assert diag_bad.status == "UNAVAILABLE"
    assert len(learner.operators_) == 0
    try:
        learner.encode(ds1.batch.obs[:1, 0, :])
        raise AssertionError("encode() must fail after UNAVAILABLE refit")
    except RuntimeError:
        pass

    # 2. Constant encoder transfer must NOT substitute u_src[2]: shifting c0 by 9 must change NMSE dramatically
    class ConstModel:
        def encode(self, x: np.ndarray) -> np.ndarray:
            return np.zeros(x.shape[0], dtype=np.float64)

        def infer_operator_two_pairs(self, x0_a, x1_a, x0_b, x1_b, min_sep=0.15):
            return None

    nmse_0 = eval_two_pair_relational_transfer(
        ConstModel(), 1.0, 0.0, spec1, np.random.default_rng(1100015), n_trials=20
    )
    nmse_9 = eval_two_pair_relational_transfer(
        ConstModel(), 1.0, 9.0, spec1, np.random.default_rng(1100015), n_trials=20
    )
    assert nmse_0 >= 0.90, f"Constant encoder suspiciously low transfer NMSE: {nmse_0}"
    assert nmse_9 > nmse_0 + 50.0, f"Shifting c0 by 9 did not shift constant-encoder NMSE: {nmse_0} vs {nmse_9}"


def test_f005_exact_unwarp_h3_completeness_strict_json_and_disjoint_io(tmp_path) -> None:
    """F-005 regressions: exact Cardano unwarp (<1e-12), H3 completeness before OR, strict RFC 8259 JSON, disjoint DEV/smoke I/O."""
    import json
    from mixdog_phase1_single_tool.eval.baselines_nongrad import AblationUnconstrainedCausalJEPA
    from mixdog_phase1_single_tool.experiments.run_p1st001_nongrad_suite import (
        _sanitize_json,
        _write_json_protected,
        evaluate_p1st001_verdicts,
    )

    # 1. Exact analytic Cardano + Newton inverse on wide range [-50, 50] including near-zero & 8-step endpoints
    spec1 = create_world_spec("SOW-1", seed=1100016, obs_noise_std=0.01)
    rng = np.random.default_rng(1100016)
    ds1 = sample_episodes(spec1, n_episodes=120, horizon=5, rng=rng)
    co = COJEPALearner(mode="co_jepa", seed=1100501)
    assert co.fit(ds1.batch).status == "APPROVED"
    unc = AblationUnconstrainedCausalJEPA(seed=1100501)
    unc.fit(ds1.batch, co)
    z_grid = np.concatenate([np.linspace(-50.0, 50.0, 400), np.linspace(-1e-3, 1e-3, 200)])
    err = float(np.max(np.abs(unc.unwarp(unc._warp(z_grid)) - z_grid)))
    assert err < 1e-12, f"Cardano+Newton unwarp error too large: {err}"

    # 2. H3 must NOT return SUPPORTED when rel_nuis_inv_rmse has a missing/nonfinite entry (even if delta_corr passes)
    good_s1 = {
        "co_status": "APPROVED",
        "co_monotonic": True,
        "co_abs_corr": 0.99,
        "co_ood_abs_corr": 0.99,
        "co_slope_mae": 0.01,
        "std_abs_corr": 0.1,
        "null_abs_corr": 0.1,
        "nuis_inv_rmse_co": 0.05,
        "nuis_inv_rmse_std": 2.0,
        "nuis_inv_rmse_null": 1.5,
        "rollout_co": {"k2": 0.001, "k5": 0.002, "k8": 0.003},
        "rollout_co_ood": {"k2": 0.002, "k5": 0.003, "k8": 0.004},
        "rollout_direct": {"k2": 0.1, "k5": 0.2, "k8": 0.4},
        "rollout_unconstrained": {"k2": 0.01, "k5": 0.02, "k8": 0.05},
        "laws": {
            "f1_identity": 1.0,
            "f1_inverse": 1.0,
            "f1_commuting": 1.0,
            "f1_word2_equiv": 1.0,
            "macro_f1": 1.0,
            "empirical_comm_u_rmse": 0.01,
        },
        "transfer_nmse_co": 0.005,
        "transfer_nmse_unc": 0.05,
        "planning": {"plan_success_rate": 1.0, "plan_u_mae": 0.01, "random_u_mae": 0.5},
    }
    bad_s1 = dict(good_s1)
    bad_s1["nuis_inv_rmse_null"] = 0.0  # zero baseline vs nonzero candidate -> inf -> incomplete
    s1_rows = [dict(good_s1) for _ in range(23)] + [bad_s1]
    s2_rows = [{"co_status": "APPROVED", "co_monotonic": True, "co_abs_corr": 0.99, "co_slope_mae": 0.01, "laws_macro_f1": 0.95}]
    s3_rows = [{"co_status": "APPROVED", "co_monotonic": True, "co_abs_corr": 0.99, "co_slope_mae": 0.01, "laws_macro_f1": 0.95}]
    s4_rows = [{"co_status": "ABSTAIN", "co_monotonic": True}]
    s5_rows = [
        {
            "co_monotonic": False,
            "noise_sweep": {
                "sigma_0.00": {"monotonic": True, "abs_corr": 0.999, "slope_mae": 0.005},
                "sigma_0.02": {"monotonic": True},
                "sigma_0.08": {"monotonic": True, "rollout_k5_co": 0.01, "rollout_k5_direct": 0.2},
                "sigma_0.15": {"monotonic": False, "mean_scale_ratio": 0.95},
            },
            "sample_sweep": {
                "nep_60": {"monotonic": True, "abs_corr": 0.99},
                "nep_120": {"monotonic": True, "abs_corr": 0.99},
                "nep_240": {"monotonic": True, "abs_corr": 0.99},
            },
        }
    ]
    ev = evaluate_p1st001_verdicts(
        {"P1ST_1_sow1": s1_rows, "P1ST_2_sow2": s2_rows, "P1ST_3_sow3": s3_rows, "P1ST_4_sow4": s4_rows, "P1ST_5_sweep": s5_rows}
    )
    assert ev["verdicts"]["P1ST-H3"]["verdict"] == "NOT_SUPPORTED"
    # Root-level vs fit-level monotonicity must be separated (27/28 roots vs 33/34 fits)
    assert ev["summary"]["all_roots_total"] == 28
    assert ev["summary"]["all_roots_monotonic_verified"] == 27
    assert ev["summary"]["all_fits_total"] == 34
    assert ev["summary"]["all_fits_monotonic_verified"] == 33

    # 3. Strict RFC 8259 JSON serialization on NaN/inf payloads (no bare NaN/Infinity tokens)
    payload_nan = {"mode": "dev", "bad": float("nan"), "inf": float("inf"), "nested": [float("-inf"), 1.0]}
    dev_file = tmp_path / "p1st001_dev_results.json"
    _write_json_protected(dev_file, payload_nan, "dev")

    def _reject_const(c: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {c}")

    parsed = json.loads(dev_file.read_text(encoding="utf-8"), parse_constant=_reject_const)
    assert parsed["bad"] is None and parsed["inf"] is None and parsed["nested"] == [None, 1.0]

    # 4. Disjoint DEV / smoke output protection
    # 4a. DEV refuses overwriting existing DEV file
    try:
        _write_json_protected(dev_file, {"mode": "dev"}, "dev")
        raise AssertionError("DEV must refuse overwriting existing file")
    except FileExistsError:
        pass
    # 4b. DEV refuses smoke-named filename
    try:
        _write_json_protected(tmp_path / "p1st001_smoke_nonreporting.json", {"mode": "dev"}, "dev")
        raise AssertionError("DEV must refuse smoke-named file")
    except ValueError:
        pass
    # 4c. Smoke refuses non-smoke filename
    try:
        _write_json_protected(dev_file, {"mode": "smoke"}, "smoke")
        raise AssertionError("Smoke must refuse non-smoke filename")
    except ValueError:
        pass
    # 4d. Smoke refuses overwriting a smoke-named file whose mode != 'smoke'
    hijack = tmp_path / "p1st001_smoke_nonreporting_fake.json"
    hijack.write_text('{"mode": "dev"}\n', encoding="utf-8")
    try:
        _write_json_protected(hijack, {"mode": "smoke"}, "smoke")
        raise AssertionError("Smoke must refuse overwriting mode != 'smoke' file")
    except FileExistsError:
        pass
    # 4e. A failed DEV write must leave NO partial file at the final path (allowing clean retry)
    import os
    from unittest.mock import patch

    partial_dev = tmp_path / "p1st001_dev_fail_atomic.json"
    real_fdopen = os.fdopen

    class _FailingWriter:
        def __init__(self, fh):
            self._fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._fh.close()
            return False

        def write(self, s):
            self._fh.write(s[:7])
            raise OSError("Simulated disk full")

    with patch("os.fdopen", side_effect=lambda fd, *a, **kw: _FailingWriter(real_fdopen(fd, *a, **kw))):
        try:
            _write_json_protected(partial_dev, {"mode": "dev", "ok": True}, "dev")
            raise AssertionError("Simulated disk full must raise OSError")
        except OSError:
            pass
    assert not partial_dev.exists(), "Failed DEV write left a partial file at final destination"
    # Fresh publish to same path succeeds after failed write
    _write_json_protected(partial_dev, {"mode": "dev", "ok": True}, "dev")
    assert json.loads(partial_dev.read_text(encoding="utf-8"))["ok"] is True
