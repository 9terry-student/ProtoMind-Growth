"""Compact, immutable reference and latent action-effect cell heads."""
from dataclasses import dataclass, replace

import numpy as np

from track_b_origin.concepts import Cell, Discovery
from track_b_origin.environment import OBS
from track_b_origin.representation import key
from track_b_v03.lifecycle import Bank, snapshot_key


def readonly(values):
    if values is None:
        return None
    owned = np.array(values, copy=True)
    owned.setflags(write=False)
    return owned


@dataclass(frozen=True)
class StableCell(Cell):
    representation: str
    anchor_version: int
    reference: np.ndarray | None
    basis: np.ndarray | None
    offset: np.ndarray | None

    def description(self):
        return dict(super().description(), representation=self.representation,
                    anchor_version=self.anchor_version, reference=self.reference,
                    basis=self.basis, offset=self.offset)


class StableBank(Bank):
    def route(self, x, a, base, *, cells=None, intervention=None):
        from .decision import route
        import torch

        if intervention is not None:
            raise ValueError("Use the explicit v0.4 intervention routes")
        cells = tuple(self.live.values()) if cells is None else tuple(cells)
        from time import perf_counter
        started = perf_counter()
        prediction, winners, scores, _ = route(
            torch.as_tensor(x), torch.as_tensor(a), torch.as_tensor(base), cells
        )
        self.score_rows += len(a)*len(cells)
        self.seconds += perf_counter()-started
        return prediction.numpy(), winners.numpy(), scores.numpy(), cells

    def restore_protection(self):
        for cell in self.snapshots.values():
            for name in ("center", "coefficients", "reference", "basis", "offset"):
                array = getattr(cell, name, None)
                if array is not None:
                    array.setflags(write=False)


def latent_basis(x, y):
    delta = np.asarray(y-x[:, :OBS], dtype=np.float64)
    _, singular, vectors = np.linalg.svd(delta-delta.mean(0), full_matrices=False)
    basis = vectors[:4].T
    explained = np.square(singular[:4]).sum()/max(np.square(singular).sum(), 1e-15)
    return basis, float(explained)


def fit_representation(candidate, bank, model, fit, mode, basis, gate, fitter=None):
    if mode == "residual" or not candidate.children:
        return candidate
    x, a, y = fit.arrays()
    positions = {identity: i for i, identity in enumerate(fit.ids)}
    children = []
    for child in candidate.children:
        rows = [positions[i] for i in child.evidence]
        hx, actions, targets = x[rows], a[rows], y[rows]
        keys = key(hx)
        features = np.column_stack((np.ones(len(rows)), keys-child.center))
        prior = next((p for p in candidate.parents if p.identity == child.identity), None)
        anchored = mode in ("anchored", "combined")
        latent = basis if mode in ("effect", "combined") else None
        reference, offset = None, None
        version = prior.anchor_version if anchored and isinstance(prior, StableCell) else model.updates
        if anchored:
            if isinstance(prior, StableCell) and prior.reference is not None:
                reference = prior.reference
            else:
                baseline = model.predict(hx, actions)[0]
                reference = np.linalg.solve(features.T@features+.05*np.eye(features.shape[1]),
                                            features.T@baseline)
            # Stored reference is a full outcome. In combined mode, only the
            # latent innovation relative to that reference is learned.
            target = targets-features@reference
        else:
            target = targets-hx[:, :OBS]
        if latent is not None:
            offset = target.mean(0)
            target = (target-offset)@latent
        fitter = fitter or Discovery(gate)
        fitted = fitter._fit(child.identity, child.revision, child.action, child.center, child.radius,
                             keys, target, child.evidence)
        children.append(StableCell(
            fitted.identity, fitted.revision, fitted.action, readonly(fitted.center), fitted.radius,
            readonly(fitted.coefficients), fitted.evidence, mode, version,
            readonly(reference), readonly(latent), readonly(offset)))
    return replace(candidate, children=tuple(children))
