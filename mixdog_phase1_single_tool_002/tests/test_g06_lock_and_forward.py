from typing import NamedTuple

import numpy as np
import pytest
import torch

from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes
from mixdog_phase1_single_tool_002.core.neural_spectral_g06 import (
    SpectralFeatureMLP,
    evaluate_spectral_loss,
    train_spectral,
)

_MODEL_SEED = 2200068


class _ScalarTransitions(NamedTuple):
    actions: torch.Tensor
    canonical: np.ndarray
    nuisance: np.ndarray
    echo: np.ndarray
    strongly_noisy_echo: np.ndarray
    observations: np.ndarray
    exact_echo: np.ndarray
    exact_static: np.ndarray
    noisy_canonical: np.ndarray


@pytest.fixture(scope="module", autouse=True)
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def scalar_transitions():
    spec = create_world_spec("SOW-1", seed=2200066)
    data = sample_episodes(spec, n_episodes=180, horizon=5, rng=np.random.default_rng(2200067))
    unmixed = data.batch.obs @ spec.rot_matrix
    # Unmixed observations retain sensor noise; exact controls come from the latent fixture.
    nuisance, echo = unmixed[..., 4:8], unmixed[..., 8:10]
    canonical = np.concatenate([data.canonical_u[..., None], nuisance, echo], axis=-1)
    noise = np.random.default_rng(2200070).normal(0, spec.obs_noise_std, data.canonical_u.shape)
    noisy_canonical = np.concatenate([(data.canonical_u + noise)[..., None], nuisance, echo], axis=-1)
    strongly_noisy_echo = data.echo + 10 * (echo - data.echo)
    return _ScalarTransitions(
        torch.as_tensor(data.batch.actions.reshape(-1)), canonical, nuisance, echo, strongly_noisy_echo, data.batch.obs,
        data.echo[..., :1], data.nuisance[..., 2:3], noisy_canonical,
    )


def _transition_pair(features):
    p = features.shape[-1]
    return tuple(torch.as_tensor(chunk.reshape(-1, p)) for chunk in (features[:, :-1], features[:, 1:]))


def test_training_entry_points_are_locked():
    model = SpectralFeatureMLP(seed=_MODEL_SEED)
    with pytest.raises(PermissionError):
        train_spectral(model)
    with pytest.raises(PermissionError):
        model.train()


def test_spectral_loss_is_invariant_to_feature_scale(scalar_transitions):
    actions, nuisance = scalar_transitions.actions, scalar_transitions.nuisance
    f0, f1 = _transition_pair(nuisance)
    loss = evaluate_spectral_loss(f0, f1, actions)
    scaled = evaluate_spectral_loss(7 * f0, 7 * f1, actions)
    print(f"nuisance x7={scaled.item():.12g}")
    torch.testing.assert_close(scaled, loss, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("feature_case", ["nuisance", "noisy_canonical"])
def test_spectral_loss_is_invariant_to_ill_conditioned_feature_gauge(scalar_transitions, feature_case):
    f0, f1 = _transition_pair(getattr(scalar_transitions, feature_case))
    actions = scalar_transitions.actions
    p = f0.shape[1]
    generator = torch.Generator().manual_seed(2200069)
    left, _ = torch.linalg.qr(torch.randn(p, p, dtype=f0.dtype, generator=generator))
    right, _ = torch.linalg.qr(torch.randn(p, p, dtype=f0.dtype, generator=generator))
    transform = (left * torch.logspace(0, 4, p, dtype=f0.dtype)) @ right.T
    loss = evaluate_spectral_loss(f0, f1, actions)
    mixed = evaluate_spectral_loss(f0 @ transform, f1 @ transform, actions)
    print(f"{feature_case}: native={loss.item():.12g}; cond-1e4={mixed.item():.12g}")
    torch.testing.assert_close(mixed, loss, rtol=1e-6, atol=0)


def test_spectral_loss_prefers_canonical_state(scalar_transitions):
    batch = scalar_transitions
    losses = [
        evaluate_spectral_loss(*_transition_pair(f), batch.actions).item()
        for f in (batch.canonical, batch.nuisance, batch.strongly_noisy_echo)
    ]
    canonical_loss, nuisance_loss, echo_loss = losses
    print(f"canonical={canonical_loss:.12g}; nuisance={nuisance_loss:.12g}; strongly noisy echo={echo_loss:.12g}")
    assert canonical_loss < 1e-8
    assert nuisance_loss > 0.5
    assert echo_loss > 0.5


def test_noiseless_echo_cannot_carry_the_readout(scalar_transitions):
    batch = scalar_transitions
    features = np.concatenate([batch.nuisance, batch.exact_echo], axis=-1)
    loss = evaluate_spectral_loss(*_transition_pair(features), batch.actions)
    print(f"nuisance + exact echo={loss.item():.12g}")
    assert loss.isfinite() and loss > 0.5
    with pytest.raises(ValueError):
        evaluate_spectral_loss(*_transition_pair(batch.exact_echo), batch.actions)
    with pytest.raises(ValueError):
        evaluate_spectral_loss(*_transition_pair(batch.echo), batch.actions)


def test_noiseless_static_nuisance_cannot_carry_the_readout(scalar_transitions):
    batch = scalar_transitions
    features = np.concatenate([batch.nuisance, batch.exact_static], axis=-1)
    loss = evaluate_spectral_loss(*_transition_pair(features), batch.actions)
    print(f"nuisance + exact static={loss.item():.12g}")
    assert loss.isfinite() and loss > 0.5
    with pytest.raises(ValueError):
        evaluate_spectral_loss(*_transition_pair(batch.exact_static), batch.actions)


def test_inner_solve_escapes_the_noisy_static_trap():
    spec = create_world_spec("SOW-1", seed=2200003)
    data = sample_episodes(spec, n_episodes=108, horizon=5, rng=np.random.default_rng(2200004))
    u = data.canonical_u
    noisy_u = u + np.random.default_rng(2200070).normal(0.0, spec.obs_noise_std, u.shape)
    rng = np.random.default_rng(2200074)
    static = rng.normal(size=(u.shape[0], 1)) + 0.03 * rng.normal(size=u.shape)
    nuisance_echo = (data.batch.obs @ spec.rot_matrix)[..., 4:]
    features = np.concatenate((noisy_u[..., None], nuisance_echo, static[..., None]), axis=-1)
    actions = torch.as_tensor(data.batch.actions.reshape(-1))
    loss, diagnostics = evaluate_spectral_loss(*_transition_pair(features), actions, return_diagnostics=True)
    print(f"noisy static trap={loss.item():.12g}; start gap={diagnostics.start_gap:.12g}")
    assert loss < 0.05
    assert 0.0 <= diagnostics.start_gap < float("inf")


def test_objective_rejects_float32_features(scalar_transitions):
    batch = scalar_transitions
    f0, f1 = (chunk.float() for chunk in _transition_pair(batch.noisy_canonical))
    with pytest.raises(ValueError, match="float64"):
        evaluate_spectral_loss(f0, f1, batch.actions)


def test_neural_evaluation_is_seeded_and_leaves_no_gradients(scalar_transitions):
    actions, observations = scalar_transitions.actions, scalar_transitions.observations
    with torch.enable_grad():
        x0, x1 = (chunk.requires_grad_() for chunk in _transition_pair(observations))
        model = SpectralFeatureMLP(seed=_MODEL_SEED)
        loss, readout = evaluate_spectral_loss(x0, x1, actions, model=model, return_readout=True)
        duplicate = SpectralFeatureMLP(seed=_MODEL_SEED)
        print(f"neural untrained={loss.item():.12g}")
        torch.testing.assert_close(loss, evaluate_spectral_loss(x0, x1, actions, model=duplicate), rtol=0, atol=0)
        assert loss.isfinite()
        assert readout.dtype == torch.float64
        measurement = model(x0).to(readout) @ readout
        assert measurement.shape == actions.shape and not measurement.requires_grad
    assert not loss.requires_grad and not readout.requires_grad
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters())
