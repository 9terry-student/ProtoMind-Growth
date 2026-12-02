"""Phase 1B Neural DEH-CO-JEPA & competitor arm contract, lock, collapse, and gradient checks.

Uses strictly unused non-reporting unit-test seeds in 1100021-1100040.
ZERO optimizer steps. ZERO parameter updates. Enforces G-MIXDOG-05 lock throughout.
"""

from __future__ import annotations

import math
import subprocess
import sys
import numpy as np
import pytest
import torch

from mixdog_phase1_single_tool.core.neural_co_jepa_g5 import (
    EXECUTED_GRADIENT_STEPS_G_MIXDOG_05,
    GRADIENT_LOCK_G_MIXDOG_05,
    NeuralCOJEPAConfig,
    NeuralCOJEPAG5,
    StepBudgetTracker,
    compute_deh_loss_from_latent,
)
from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool.eval.baselines_neural_g5 import (
    NeuralBaselineConfig,
    NeuralDirectMLP,
    NeuralIDMJEPA,
    NeuralSIGRegJEPA,
    _epps_pulley_1d_gaussian_loss,
)
from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes
from mixdog_phase1_single_tool.experiments.run_g_mixdog_05 import (
    G5_PREREGISTERED_PLAN,
    build_arm_models,
    verify_plan_budget_integrity,
)


def _check_directional_fd_gradient(
    module: torch.nn.Module,
    loss_fn,
    seed: int,
    eps: float = 1e-6,
    rtol: float = 1e-4,
) -> float:
    """Verify autograd.grad matches central finite differences in float64 with ZERO parameter updates."""
    module.double()
    params = [p for p in module.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]

    loss = loss_fn()["loss"]
    grads = torch.autograd.grad(loss, params, create_graph=False)
    assert all(torch.isfinite(g).all() for g in grads), "Non-finite autograd gradient"
    assert any(float(g.abs().max().item()) > 0.0 for g in grads), "All autograd gradients are identically zero"

    # Random unit direction in parameter space (deterministic)
    gen = torch.Generator().manual_seed(seed)
    dirs = [torch.randn(p.shape, dtype=torch.float64, generator=gen) for p in params]
    norm = math.sqrt(sum(float(torch.sum(d * d).item()) for d in dirs))
    dirs = [d / norm for d in dirs]

    analytic_dir = sum(float(torch.sum(g * d).item()) for g, d in zip(grads, dirs))

    with torch.no_grad():
        for p, b, d in zip(params, before, dirs):
            p.copy_(b + eps * d)
        l_plus = float(loss_fn()["loss"].item())
        for p, b, d in zip(params, before, dirs):
            p.copy_(b - eps * d)
        l_minus = float(loss_fn()["loss"].item())
        # Restore exact original parameters
        for p, b in zip(params, before):
            p.copy_(b)

    # Confirm zero .grad stored and exact bit-for-bit restoration
    for p, b in zip(params, before):
        assert p.grad is None
        assert torch.equal(p, b)

    fd_dir = (l_plus - l_minus) / (2.0 * eps)
    rel_err = abs(analytic_dir - fd_dir) / max(1.0, abs(fd_dir))
    assert rel_err < rtol, f"Finite-difference mismatch: analytic={analytic_dir}, fd={fd_dir}, rel_err={rel_err}"
    return rel_err


def test_all_g05_arms_enforce_hard_lock_and_zero_steps() -> None:
    """Every Phase 1B arm and CLI --execute strictly raises PermissionError with 0 steps."""
    assert GRADIENT_LOCK_G_MIXDOG_05 is True
    assert EXECUTED_GRADIENT_STEPS_G_MIXDOG_05 == 0

    rng = np.random.default_rng(1100021)
    dummy = EpisodeBatch(
        obs=rng.standard_normal((25, 6, 10)),
        actions=rng.integers(0, 6, size=(25, 5)),
        n_actions=6,
    )
    cfg_deh = NeuralCOJEPAConfig(obs_dim=10, n_actions=6, hidden_dim=32)
    cfg_base = NeuralBaselineConfig(obs_dim=10, n_actions=6, hidden_dim=32)

    deh = NeuralCOJEPAG5(cfg_deh)
    sig = NeuralSIGRegJEPA(cfg_base)
    idm = NeuralIDMJEPA(cfg_base)
    dmlp = NeuralDirectMLP(cfg_base)

    with pytest.raises(PermissionError):
        deh.train_step()
    for mod in (deh, sig, idm, dmlp):
        with pytest.raises(PermissionError):
            mod.fit_episodes(dummy)

    proc = subprocess.run(
        [sys.executable, "-m", "mixdog_phase1_single_tool.experiments.run_g_mixdog_05", "--execute"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "PermissionError" in proc.stderr


def test_deh_objective_excludes_m1_m2_m3_m4_m6_adversaries_forward_only() -> None:
    """Theorems N1-N2 forward-only checks on real SOW-1 transitions (0 grad steps, seeds 1100022-1100023)."""
    spec = create_world_spec("SOW-1", seed=1100022, obs_noise_std=0.0)
    ds = sample_episodes(spec, n_episodes=120, horizon=5, rng=np.random.default_rng(1100023))
    acts = torch.as_tensor(ds.batch.actions, dtype=torch.long)
    cfg = NeuralCOJEPAConfig(obs_dim=10, n_actions=6)

    assert spec.generators is not None
    sl_true = torch.tensor([g for g, _ in spec.generators], dtype=torch.float64)
    ic_true = torch.tensor([d for _, d in spec.generators], dtype=torch.float64)
    sl_id = torch.ones(6, dtype=torch.float64)
    ic_zero = torch.zeros(6, dtype=torch.float64)

    u = torch.as_tensor(ds.canonical_u, dtype=torch.float64)
    u_c = u - torch.mean(u)
    nu2 = torch.as_tensor(ds.nuisance[..., 2], dtype=torch.float64)
    echo = torch.as_tensor(ds.echo[..., 0], dtype=torch.float64)

    # 1. Clean canonical u scaled to hinge activation achieves exact ~0 loss
    u_scale = 4.0 * u_c
    ic_scaled = 4.0 * (ic_true + (sl_true - 1.0) * torch.mean(u))
    res_true = compute_deh_loss_from_latent(u_scale, acts, sl_true, ic_scaled, cfg)
    assert float(res_true["loss"].item()) < 1e-12

    # 2. M1 constant collapse >= 2*mu*(1-sqrt(eps))^2 = 7.984008
    res_const = compute_deh_loss_from_latent(torch.full_like(u, 3.14), acts, sl_id, ic_zero, cfg)
    assert float(res_const["loss"].item()) >= 7.9840

    # 3. M1b sub-clamp 1 + 1e-8*u at kappa=1 has high restoring loss (>= 7.98), not 0!
    res_sub = compute_deh_loss_from_latent(1.0 + 1e-8 * u_c, acts, sl_id, ic_zero, cfg)
    assert float(res_sub["loss"].item()) >= 7.98

    # 4. M2a static Gaussian nuisance nu2 >= mu*(1-sqrt(eps))^2 = 3.9920
    res_nu2 = compute_deh_loss_from_latent(nu2, acts, sl_id, ic_zero, cfg)
    assert float(res_nu2["loss"].item()) >= 3.9920

    # 5. M2e nu2 + 1e-2*u at high scale (kappa=360) stays > 0.30 (eliminates eta-leakage!)
    ic_eps = 360.0 * 1e-2 * ic_true
    res_c7 = compute_deh_loss_from_latent(360.0 * (nu2 + 1e-2 * u), acts, sl_id, ic_eps, cfg)
    assert float(res_c7["loss"].item()) > 0.30

    # 6. M4 pure memoryless echo >= 3.9920
    res_echo = compute_deh_loss_from_latent(echo, acts, sl_id, ic_zero, cfg)
    assert float(res_echo["loss"].item()) >= 3.9920

    # 7. M3 single spike at t=1 and M6 exponential warp exp(2u) incur massive kurtosis penalty
    spike = torch.zeros_like(u)
    spike[0, 1] = 100.0
    res_spike = compute_deh_loss_from_latent(spike, acts, sl_id, ic_zero, cfg)
    assert float(res_spike["kurt_z"].item()) > 500.0
    assert float(res_spike["loss"].item()) > 10000.0

    res_exp = compute_deh_loss_from_latent(torch.exp(2.0 * u), acts, sl_id, ic_zero, cfg)
    assert float(res_exp["kurt_z"].item()) > 50.0
    assert float(res_exp["loss"].item()) > 100.0


def test_exact_ridge_envelope_gradients_and_outward_restoring_force() -> None:
    """Theorem N3 & Rule §14: exact finite-difference gradient match for all 4 neural classes (0 optimizer steps)."""
    g = torch.Generator().manual_seed(1100024)
    obs_ep = torch.randn(36, 6, 10, dtype=torch.float64, generator=g)
    acts_ep = torch.randint(0, 6, (36, 5), generator=g)

    cfg_deh = NeuralCOJEPAConfig(obs_dim=10, n_actions=6, hidden_dim=16, learner_seed=1100025)
    cfg_base = NeuralBaselineConfig(obs_dim=10, n_actions=6, hidden_dim=16, learner_seed=1100025)

    deh = NeuralCOJEPAG5(cfg_deh)
    sig = NeuralSIGRegJEPA(cfg_base)
    idm = NeuralIDMJEPA(cfg_base)
    dmlp = NeuralDirectMLP(cfg_base)

    # 1. Exact Danskin ridge-envelope FD match on DEH-CO-JEPA (both kurtosis inactive and kurtosis active > 6.5)
    _check_directional_fd_gradient(deh, lambda: deh.compute_deh_loss(obs_ep, acts_ep), seed=1100026)
    obs_heavy = obs_ep.clone()
    w_dir = deh.encoder.linear_skip.weight[0].detach()
    obs_heavy[0, 1, :] = 40.0 * w_dir / (w_dir.norm() + 1e-12)
    assert float(deh.compute_deh_loss(obs_heavy, acts_ep)["kurt_z"].item()) > 10.0
    _check_directional_fd_gradient(deh, lambda: deh.compute_deh_loss(obs_heavy, acts_ep), seed=1100031)
    _check_directional_fd_gradient(sig, lambda: sig.compute_loss(obs_ep, acts_ep), seed=1100027)
    _check_directional_fd_gradient(idm, lambda: idm.compute_loss(obs_ep, acts_ep), seed=1100028)
    _check_directional_fd_gradient(dmlp, lambda: dmlp.compute_loss(obs_ep, acts_ep), seed=1100029)

    # 2. Near-collapse restoring gradient direction wrt representation scale std(z):
    #    (a) deep near-collapse (1e-4): strictly negative dL/d(std_z) < 0 (pushes scale UP, opposite of old loss)
    #    (b) active-hinge small scale (1e-2): full O(mu) restoring force dL/d(std_z) < -4.0
    for mult, upper_bound_per_std in ((1e-4, -1e-2), (1e-2, -4.0)):
        deh_small = NeuralCOJEPAG5(cfg_deh).double()
        with torch.no_grad():
            for p in deh_small.encoder.parameters():
                p.mul_(mult)
        scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        z_ep = scale * deh_small.encode(obs_ep)
        z_std = float(torch.std(z_ep.detach(), unbiased=False).item())
        l_small = compute_deh_loss_from_latent(z_ep, acts_ep, deh_small.slopes(), deh_small.intercepts, cfg_deh)["loss"]
        (d_l_d_scale,) = torch.autograd.grad(l_small, (scale,))
        d_l_d_std = float(d_l_d_scale.item()) / max(z_std, 1e-18)
        assert d_l_d_std < upper_bound_per_std, (
            f"Expected restoring dL/d(std_z) < {upper_bound_per_std} at mult={mult}, got {d_l_d_std}"
        )


def test_sigreg_t1b_vulnerability_and_observable_unavailable_gate() -> None:
    """Confirm SIGReg ~0 on standard Gaussian nuisance (T1b) and observable gate rejects missing actions."""
    gen = torch.Generator().manual_seed(1100030)
    z_gauss = torch.randn(4000, dtype=torch.float64, generator=gen)
    z_const = torch.full((4000,), 3.14, dtype=torch.float64)
    t_grid = torch.linspace(-5.0, 5.0, 41, dtype=torch.float64)
    dt = float(t_grid[1] - t_grid[0])
    w_grid = torch.exp(-0.5 * (t_grid ** 2)) * dt
    w_grid[0] *= 0.5
    w_grid[-1] *= 0.5

    ep_gauss = float(_epps_pulley_1d_gaussian_loss(z_gauss, t_grid, w_grid).item())
    ep_const = float(_epps_pulley_1d_gaussian_loss(z_const, t_grid, w_grid).item())
    assert ep_gauss < 5e-3
    assert ep_const > 0.5

    # Observable certification gate rejects missing action & constant encoder without evaluator truth
    cfg = NeuralCOJEPAConfig(obs_dim=10, n_actions=6, hidden_dim=16)
    model = NeuralCOJEPAG5(cfg)
    obs_ep = torch.randn(20, 6, 10, generator=gen).float()
    acts_miss = torch.randint(0, 5, (20, 5), generator=gen)  # action 5 missing
    res_miss = model.evaluate_observable_metrics(obs_ep, acts_miss)
    assert res_miss["valid"] is False
    assert "missing_actions" in res_miss["reason"]

    # Constant encoder fails degenerate denominator check
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.zero_()
    acts_full = torch.randint(0, 6, (20, 5), generator=gen)
    res_const = model.evaluate_observable_metrics(obs_ep, acts_full)
    assert res_const["valid"] is False
    assert res_const["reason"] == "degenerate_observable_denominator"


def test_cert_gate_rejects_c7_nuisance_plus_eps_u_and_stale_state_blocked() -> None:
    """Audit regressions: (1) cert gate rejects centered C7 nu2+eps*u & echo+eps*u on 24/24 SOW-1 roots while passing noisy SOW-1(0.08); (2) unfitted arms block inference; (3) budget bound."""
    cfg = NeuralCOJEPAConfig(obs_dim=10, n_actions=6)

    def _fit_ls_ops(z_tr: np.ndarray, a_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z0, z1, af = z_tr[:, :-1].reshape(-1), z_tr[:, 1:].reshape(-1), a_tr.reshape(-1)
        sl, ic = np.ones(cfg.n_actions), np.zeros(cfg.n_actions)
        for a in range(cfg.n_actions):
            mask = af == a
            x, y = z0[mask], z1[mask]
            xm, ym = x.mean(), y.mean()
            s = max(float(np.mean((x - xm) * (y - ym)) / max(float(np.mean((x - xm) ** 2)), 1e-12)), cfg.a_min)
            sl[a] = s
            ic[a] = float(ym - s * xm)
        return sl, ic

    def _eval_centered_linear_latent(
        z_all: np.ndarray,
        acts_all: np.ndarray,
        kappa: float,
    ) -> dict[str, object]:
        # Center on D_train, fit per-action LS operators on D_train, evaluate real gate on D_cert
        mu = float(np.mean(z_all[:108]))
        z_scaled = kappa * (z_all - mu)
        sl, ic = _fit_ls_ops(z_scaled[:108], acts_all[:108])
        m = NeuralCOJEPAG5(cfg).double()
        with torch.no_grad():
            for p in m.encoder.parameters():
                p.zero_()
            m.encoder.linear_skip.weight[0, 0] = 1.0
            m.raw_slopes.copy_(torch.tensor([math.log(math.expm1(max(1e-6, s - cfg.a_min))) for s in sl], dtype=torch.float64))
            m.intercepts.copy_(torch.tensor(ic, dtype=torch.float64))
        syn_obs = torch.zeros((z_all[144:].shape[0], z_all.shape[1], cfg.obs_dim), dtype=torch.float64)
        syn_obs[:, :, 0] = torch.as_tensor(z_scaled[144:], dtype=torch.float64)
        acts_cert = torch.as_tensor(acts_all[144:], dtype=torch.long)
        return m.evaluate_observable_metrics(syn_obs, acts_cert)

    # 1. Multi-root (24 roots, unit-test seeds 1100040-1100063): centered C7 nu2+eps*u and echo+eps*u rejected 24/24,
    #    while noisy SOW-1 (sigma=0.08) ideal readout passes 24/24.
    c7_approvals = 0
    echo_approvals = 0
    noisy_good_approvals = 0
    for sd in range(1100040, 1100064):
        spec = create_world_spec("SOW-1", seed=sd, obs_noise_std=0.01)
        ds = sample_episodes(spec, n_episodes=180, horizon=5, rng=np.random.default_rng(sd + 1000))
        for eps_val in (1e-3, 1e-2, 0.1, 0.5, 1.0):
            for kappa in (1.0, 20.0):
                res = _eval_centered_linear_latent(ds.nuisance[:, :, 2] + eps_val * ds.canonical_u, ds.batch.actions, kappa)
                if res["valid"] and res["approved"]:
                    c7_approvals += 1
        for eps_val in (0.0, 0.1, 0.5):
            res_e = _eval_centered_linear_latent(ds.echo[:, :, 0] + eps_val * ds.canonical_u, ds.batch.actions, 1.0)
            if res_e["valid"] and res_e["approved"]:
                echo_approvals += 1
        # Noisy SOW-1 sigma=0.08 encoder readout must still be approved
        spec_n = create_world_spec("SOW-1", seed=sd, obs_noise_std=0.08)
        ds_n = sample_episodes(spec_n, n_episodes=180, horizon=5, rng=np.random.default_rng(sd + 1000))
        z_noisy = ds_n.canonical_u + np.random.default_rng(sd + 2000).normal(0.0, 0.08, size=ds_n.canonical_u.shape)
        res_g = _eval_centered_linear_latent(z_noisy, ds_n.batch.actions, 1.0)
        if res_g["valid"] and res_g["approved"]:
            noisy_good_approvals += 1

    assert c7_approvals == 0, f"Cert gate falsely approved centered C7 on {c7_approvals} root-scale cases"
    assert echo_approvals == 0, f"Cert gate falsely approved echo-dominated latent on {echo_approvals} cases"
    assert noisy_good_approvals == 24, f"Expected 24/24 approvals for noisy SOW-1(0.08) readout, got {noisy_good_approvals}/24"

    # 2. All unfitted arms refuse numpy inference / operator extraction / rollout
    arms = build_arm_models(obs_dim=10, n_actions=6)
    x_dummy = np.zeros((4, 10), dtype=np.float64)
    a_dummy = np.zeros((4, 3), dtype=np.int64)
    for name in ("NEURAL_DEH_CO_JEPA", "NEURAL_DEH_NO_KURT", "NEURAL_SIGREG_JEPA", "NEURAL_IDM_JEPA"):
        with pytest.raises(RuntimeError):
            arms[name].encode_numpy(x_dummy)
        with pytest.raises(RuntimeError):
            arms[name].get_affine_operators()
    with pytest.raises(RuntimeError):
        arms["NEURAL_DIRECT_MLP"].predict_obs_rollout(x_dummy, a_dummy)

    # 3. Budget tracker and config parity with G5_PREREGISTERED_PLAN
    tracker = verify_plan_budget_integrity()
    assert tracker.allocated_steps == 315000
    assert tracker.remaining == 5000
    with pytest.raises(RuntimeError):
        tracker.reserve(5001)
    assert NeuralCOJEPAConfig(obs_dim=10, n_actions=6).n_steps == G5_PREREGISTERED_PLAN["steps_per_start"]
    assert NeuralBaselineConfig(obs_dim=10, n_actions=6).n_steps == G5_PREREGISTERED_PLAN["steps_per_start"]
    assert arms["NEURAL_DEH_NO_KURT"].cfg.cert_max_kurt == float("inf")

