"""G-MIXDOG-06: locked neural spectral objective, with no training path."""

from __future__ import annotations

from typing import NamedTuple, NoReturn

import torch
from torch import Tensor, nn

__all__ = [
    "GRADIENT_LOCK_G_MIXDOG_06",
    "EXECUTED_GRADIENT_STEPS_G_MIXDOG_06",
    "SpectralDiagnostics",
    "SpectralFeatureMLP",
    "evaluate_spectral_loss",
    "train_spectral",
]

GRADIENT_LOCK_G_MIXDOG_06 = True
EXECUTED_GRADIENT_STEPS_G_MIXDOG_06 = 0

_LOCK_MESSAGE = "G-MIXDOG-06 is locked pending explicit user approval."
_MIN_EXCITATION = 1e-3
_RANDOM_STARTS = 64
_START_SEED = 2200099
_CONVERGENCE_RTOL = 1e-7
_CONVERGENCE_ATOL = 1e-12


class SpectralDiagnostics(NamedTuple):
    start_gap: float
    n_starts: int
    alternating_steps: int


class SpectralFeatureMLP(nn.Module):
    """Seeded float64 10 -> 32 -> 16 CPU feature map."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self._layers = nn.Sequential(
                nn.Linear(10, 32, dtype=torch.float64), nn.Tanh(), nn.Linear(32, 16, dtype=torch.float64),
            )
        if GRADIENT_LOCK_G_MIXDOG_06:
            self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> SpectralFeatureMLP:
        if mode and GRADIENT_LOCK_G_MIXDOG_06:
            raise PermissionError(_LOCK_MESSAGE)
        return super().train(mode)

    def forward(self, observations: Tensor) -> Tensor:
        with torch.set_grad_enabled(torch.is_grad_enabled() and not GRADIENT_LOCK_G_MIXDOG_06):
            return self._layers(observations)


def train_spectral(*args: object, **kwargs: object) -> NoReturn:
    """Reject training; no optimizer is implemented in this pathway."""
    raise PermissionError(_LOCK_MESSAGE)


def _center(x: Tensor) -> Tensor:
    shifted = x - x[0]
    return shifted - shifted.mean(dim=0)


def _sym(x: Tensor) -> Tensor:
    return (x + x.mT) * 0.5


def _canonical_axes(u: Tensor) -> Tensor:
    # Leverage pivots depend on the sample-space span, not the SVD's choice of axes.
    axes = []
    for _ in range(u.shape[1]):
        pivot = u[u.square().sum(dim=1).argmax()]
        axis = pivot / pivot.norm()
        axes.append(axis)
        u = u - (u @ axis)[:, None] * axis
    return torch.stack(axes, dim=1)


def _whiten(features: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    with torch.no_grad():
        u, singular, right_t = torch.linalg.svd(features, full_matrices=False)
        keep = singular > eps * max(features.shape) * singular[0]
        if not keep.any():
            raise ValueError("No controllable excitation in the transition features.")
        chart = (right_t.T[:, keep] / singular[keep]) @ _canonical_axes(u[:, keep])
        chart = chart * features.shape[0] ** 0.5

    # Re-whiten in the fixed rank chart so the metric stays live for envelope evaluation.
    projected = features @ chart
    chol = torch.linalg.cholesky(projected.T @ projected / features.shape[0])
    white = torch.linalg.solve_triangular(chol, projected.T, upper=False).T
    to_original = torch.linalg.solve_triangular(chol, chart.T, upper=False).T
    return white, to_original


def _slopes(f0: Tensor, f1: Tensor, rows: Tensor, w: Tensor, n_actions: int) -> Tensor:
    z0, z1 = f0 @ w.T, f1 @ w.T
    zeros = w.new_zeros(n_actions, w.shape[0])
    energy = zeros.index_add(0, rows, z0.square())
    cross = zeros.index_add(0, rows, z0 * z1)
    return (cross / torch.where(energy == 0, 1.0, energy)).T


def _residual(f0: Tensor, f1: Tensor, rows: Tensor, slopes: Tensor) -> Tensor:
    return f1 - slopes[..., rows, None] * f0


def _numerator(residual: Tensor, w: Tensor) -> Tensor:
    projected = residual @ w.unsqueeze(-1)
    return projected.square().mean(dim=(-2, -1))


def _schur_readouts(residual: Tensor, w_plus: Tensor, u_zero: Tensor, eps: float) -> Tensor:
    r_plus = residual @ w_plus
    reduced = r_plus
    if u_zero.shape[1]:
        r_zero = residual @ u_zero
        left, singular, right_t = torch.linalg.svd(r_zero, full_matrices=False)
        # Profile in residual space: an exactly singular kernel block needs no ridge penalty.
        resolution = eps * max(residual.shape[-2:]) * torch.linalg.matrix_norm(residual)
        keep = singular > resolution[..., None]
        inverse = keep / torch.where(keep, singular, 1.0)
        correction = right_t.mT @ (inverse[..., None] * (left.mT @ r_plus))
        reduced = r_plus - r_zero @ correction
    _, eigvecs = torch.linalg.eigh(reduced.mT @ reduced / residual.shape[-2])
    v = eigvecs[..., 0]
    w = v @ w_plus.T
    if u_zero.shape[1]:
        w = w - (correction @ v.unsqueeze(-1)).squeeze(-1) @ u_zero.T
    return w


def _supported_energy(s_cp: Tensor, vals: Tensor, basis: Tensor, keep: Tensor, w: Tensor) -> Tensor:
    retained = torch.where(keep, vals, 0.0)
    z = basis.T @ w
    energy = (retained * z.square()).sum()
    # Use the spectral divided difference so repeated kernel eigenvalues need no eigenvector derivative.
    cross = keep[:, None] != keep
    gap = torch.where(cross, vals[:, None] - vals, 1.0)
    derivative = torch.where(cross, (retained[:, None] - retained) / gap, keep[:, None])
    metric_grad = basis @ (derivative * torch.outer(z, z)) @ basis.T
    return energy + ((s_cp - s_cp.detach()) * metric_grad).sum()


def _solve(
    f0: Tensor, f1: Tensor, rows: Tensor, n_actions: int, w_plus: Tensor, u_plus: Tensor, u_zero: Tensor, eps: float,
) -> tuple[Tensor, Tensor, SpectralDiagnostics]:
    p = f0.shape[1]
    axes = torch.eye(p, dtype=f0.dtype, device=f0.device)
    generator = torch.Generator(device=f0.device).manual_seed(_START_SEED)
    random_axes = torch.randn(_RANDOM_STARTS, p, dtype=f0.dtype, device=f0.device, generator=generator)
    # Project canonical-coordinate draws so their slopes do not depend on eigenvector signs.
    random_readouts = (random_axes @ u_plus) @ w_plus.T
    readouts = torch.cat((axes, w_plus.T, random_readouts))
    initial = torch.cat((f0.new_ones(1, n_actions), _slopes(f0, f1, rows, readouts, n_actions)))
    n_starts = initial.shape[0]
    active = torch.arange(n_starts, device=f0.device)
    slopes = initial
    best_slopes = torch.empty_like(initial)
    best_w = f0.new_empty(n_starts, p)
    best_values = f0.new_full((n_starts,), torch.inf)
    steps = 0
    while active.numel():
        w = _schur_readouts(_residual(f0, f1, rows, slopes), w_plus, u_zero, eps)
        slopes = _slopes(f0, f1, rows, w, n_actions)
        values = _numerator(_residual(f0, f1, rows, slopes), w)
        improvement = best_values[active] - values
        better = improvement > 0
        best_w[active[better]] = w[better]
        best_slopes[active[better]] = slopes[better]
        best_values[active[better]] = values[better]
        moving = improvement > _CONVERGENCE_ATOL + _CONVERGENCE_RTOL * values
        active, slopes = active[moving], slopes[moving]
        steps += 1

    top, indices = best_values.topk(2, largest=False)
    best = indices[0]
    return best_w[best], best_slopes[best], SpectralDiagnostics((top[1] - top[0]).item(), n_starts, steps)


def _spectral_loss(x0: Tensor, x1: Tensor, actions: Tensor) -> tuple[Tensor, Tensor, SpectralDiagnostics]:
    if GRADIENT_LOCK_G_MIXDOG_06 and torch.is_grad_enabled():
        raise PermissionError(_LOCK_MESSAGE)
    if x0.ndim != 2 or x0.shape != x1.shape or 0 in x0.shape:
        raise ValueError("Expected two nonempty feature matrices with the same (n, p) shape.")
    n = x0.shape[0]
    if actions.shape != (n,):
        raise ValueError("Expected one action per transition.")

    labels, inverse = actions.unique(return_inverse=True)
    groups = [(inverse == i).nonzero(as_tuple=True)[0] for i in range(labels.numel())]
    indices = torch.cat(groups)
    rows = inverse[indices]
    f0 = torch.cat([_center(x0[group]) for group in groups])
    f1 = torch.cat([_center(x1[group]) for group in groups])
    eps = torch.finfo(x0.dtype).eps
    white, to_original = _whiten(torch.cat((f0, f1)), eps)
    f0, f1 = white.split(n)
    p = f0.shape[1]

    beta = torch.linalg.pinv(f0, rtol=eps * max(f0.shape)) @ f1
    null_residual = f1 - f0 @ beta
    s_null = null_residual.T @ null_residual / n
    s_no_state = f1.T @ f1 / n
    pooled_inverse = torch.linalg.pinv(s_null + s_no_state, hermitian=True, rtol=eps * p)
    s_cp = _sym(s_null @ pooled_inverse @ s_no_state)

    with torch.no_grad():
        vals, basis = torch.linalg.eigh(s_cp)
        keep = vals > _MIN_EXCITATION
        if not keep.any():
            raise ValueError("No controllable excitation in the transition features.")
        u_plus, u_zero = basis[:, keep], basis[:, ~keep]
        w_plus = u_plus / vals[keep].sqrt()
        w, slopes, diagnostics = _solve(f0, f1, rows, labels.numel(), w_plus, u_plus, u_zero, eps)

    # Re-evaluate at fixed inner variables for the approximate envelope gradient.
    energy = _supported_energy(s_cp, vals, basis, keep, w)
    return _numerator(_residual(f0, f1, rows, slopes), w) / energy, to_original @ w, diagnostics


@torch.no_grad()
def evaluate_spectral_loss(
    x0: Tensor,
    x1: Tensor,
    actions: Tensor,
    *,
    model: SpectralFeatureMLP | None = None,
    return_readout: bool = False,
    return_diagnostics: bool = False,
) -> Tensor | tuple[Tensor, Tensor] | tuple[Tensor, SpectralDiagnostics] | tuple[Tensor, Tensor, SpectralDiagnostics]:
    """Evaluate float64 feature pairs, or float64 observation pairs with a model.

    The scalar loss is followed by the float64 readout and/or diagnostics if requested.
    The start gap is the second-best loss minus the best loss, not a global bound.
    A batch without controllable excitation raises ValueError.
    """
    if x0.dtype != torch.float64 or x1.dtype != torch.float64:
        raise ValueError("G-MIXDOG-06 requires float64 inputs.")
    if model is not None:
        x0, x1 = model(x0), model(x1)
    loss, w, diagnostics = _spectral_loss(x0, x1, actions)
    if return_diagnostics:
        return (loss, w, diagnostics) if return_readout else (loss, diagnostics)
    if return_readout:
        return loss, w
    return loss
