"""Frozen graph inference and matched-budget sequence search."""
from dataclasses import dataclass

import numpy as np

from track_b_origin.environment import ACTIONS, OBS
from track_b_origin.representation import advance, key
from track_b_v04.decision import as_numpy, route

from .core import effect, features, rows_for


@dataclass(frozen=True)
class Samples:
    x: np.ndarray
    a: np.ndarray
    y: np.ndarray
    ids: np.ndarray
    source: np.ndarray
    target: np.ndarray
    residual: np.ndarray
    scoring_transform: np.ndarray | None = None


class Prediction:
    def __init__(self, model, cells=(), edges=(), mapping=None, masked=(), dense=None):
        self.model, self.cells, self.edges = model, tuple(cells), tuple(edges)
        self.mapping, self.masked, self.dense = mapping, set(masked), dense
        self.calls = self.rows = self.router_scores = self.edge_checks = 0

    def nodes(self, x, a):
        hx = self.mapping.histories(x) if self.mapping else x
        inputs, actions = self.model.tensors(hx, a)
        base = self.model.predict(hx, a)[0]
        self.calls += 1
        self.rows += len(a)
        self.router_scores += len(a)*len(self.cells)
        # v0.4 routing, including the device implementation and anchored/effect cells.
        import torch
        with torch.no_grad():
            means, ids, _, _ = route(inputs, actions, torch.as_tensor(base, device=inputs.device), self.cells)
        return hx, as_numpy(means), as_numpy(ids)

    def add_edges(self, hx, means, source, target, actions):
        used = np.full(len(hx), -1)
        for e in self.edges:
            self.edge_checks += len(hx)
            if e.token in self.masked:
                continue
            take = rows_for(source, target, (e.source[0], e.target[0]))
            if take.any():
                delta = effect(hx[take], e)
                means[take] += delta
                used[np.flatnonzero(take)[np.any(delta != 0, axis=1)]] = e.identity
        if self.dense:
            means += dense_features(hx, source, actions, self.dense[0]) @ self.dense[1]
        return means, used

    def predict(self, x, a, source):
        hx, means, target = self.nodes(x, a)
        means, used = self.add_edges(hx, means, source, target, a)
        return (self.mapping.outcomes(means).astype(np.float32) if self.mapping else means), target, used

    def samples(self, episodes):
        x = np.concatenate([e.histories() for e in episodes])
        a = np.concatenate([e.actions for e in episodes])
        y = np.concatenate([e.outcomes for e in episodes])
        ids = np.concatenate([e.ids for e in episodes])
        hx, means, target = self.nodes(x, a)
        source = np.roll(target, 1)
        source[np.cumsum([0]+[len(e.actions) for e in episodes[:-1]])] = -1
        expected = y@self.mapping.matrix+self.mapping.bias if self.mapping else y
        return Samples(hx, a, expected, ids, source, target, expected-means,
                       np.linalg.inv(self.mapping.matrix) if self.mapping else None)

    def rollout(self, start, sequences):
        history = np.repeat(start[None], len(sequences), axis=0)
        source = np.full(len(history), -1)
        means, nodes, edges = [], [], []
        for actions in np.asarray(sequences).T:
            pred, source, used = self.predict(history, actions, source)
            history = advance(history, actions, pred)
            means.append(pred)
            nodes.append(source)
            edges.append(used)
        return np.stack(means, axis=1), np.stack(nodes, axis=1), np.stack(edges, axis=1)

    def budget(self):
        return dict(batch_calls=self.calls, prediction_rows=self.rows, router_scores=self.router_scores,
                    edge_checks=self.edge_checks)


def dense_features(x, source, a, projection):
    del source
    width = projection.shape[0]-ACTIONS
    input_ = np.column_stack((x[:, :width], np.eye(ACTIONS)[a]))
    return np.tanh(input_ @ projection)


def matched_head(samples, size, seed):
    if not size:
        return None
    projection = np.random.default_rng(seed).normal(0., .5, (samples.x.shape[1]+ACTIONS, size))
    f = dense_features(samples.x, samples.source, samples.a, projection)
    weights = np.linalg.solve(f.T@f+.4*np.eye(size), f.T@samples.residual)
    return projection, weights


def score(rollout, axis, goal):
    return np.abs(rollout[:, -1, axis]-goal)


def best(rollout, axis, goal):
    return int(np.argmin(score(rollout, axis, goal)))


def reconstruct_masked(model, cells, remaining, start, sequences):
    """Audit-only implementation derives expected effects directly from serialized coefficients."""
    node_path = Prediction(model, cells)
    history = np.repeat(start[None], len(sequences), axis=0)
    prior = np.full(len(history), -1)
    result = []
    for actions in np.asarray(sequences).T:
        hx, means, current = node_path.nodes(history, actions)
        for edge in remaining:
            mask = (prior == edge.source[0]) & (current == edge.target[0])
            mask &= ((hx[:, :OBS] >= edge.lower) & (hx[:, :OBS] <= edge.upper)).all(axis=1)
            if mask.any():
                values = np.einsum("ij,jk->ik", features(hx[mask]), np.asarray(edge.coefficients))
                means[mask] += values
        result.append(means)
        history = advance(history, actions, means)
        prior = current
    return np.stack(result, axis=1)
