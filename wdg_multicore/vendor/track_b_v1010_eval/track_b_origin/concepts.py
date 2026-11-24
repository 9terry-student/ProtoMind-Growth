"""Versioned local residual hypotheses and natural numerical routing."""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from .environment import OBS
from .representation import key


@dataclass(frozen=True)
class Cell:
    identity: int
    revision: int
    action: int
    center: np.ndarray
    radius: float
    coefficients: np.ndarray
    evidence: tuple[str, ...]

    def score(self, keys, actions):
        distance = np.linalg.norm(keys-self.center, axis=-1)
        return np.where(actions == self.action, np.maximum(0., 1.-distance/self.radius), 0.)

    def correction(self, keys, score):
        features = np.column_stack((np.ones(len(keys)), keys-self.center))
        return (features @ self.coefficients) * np.minimum(1., 3*score[:, None])

    def description(self):
        return dict(cell_id=self.identity, revision=self.revision, action=self.action,
                    center=self.center, radius=self.radius, coefficients=self.coefficients,
                    fit_experiences=self.evidence, parameter_count=self.coefficients.size)


@dataclass(frozen=True)
class Intervention:
    mode: str
    identity: int


class Registry:
    def __init__(self):
        self.live = {}
        self.snapshots = {}
        self.next_id = 1

    def publish(self, cell):
        expected = max((rev for identity, rev in self.snapshots if identity == cell.identity), default=0) + 1
        if cell.revision != expected:
            raise ValueError("Revisions must be published in order")
        self.snapshots[cell.identity, cell.revision] = cell
        self.live[cell.identity] = cell

    def snapshot(self, identity, revision):
        return self.snapshots[identity, revision]

    def rollback(self, identity, revision):
        self.live[identity] = self.snapshot(identity, revision)

    def route(self, x, a, base, *, cells=None, intervention=None):
        keys = key(x)
        cells = list(self.live.values()) if cells is None else list(cells)
        if intervention and intervention.mode == "ablate":
            cells = [c for c in cells if c.identity != intervention.identity]
        if intervention and intervention.mode == "replace":
            cells = [replace(c, coefficients=np.zeros_like(c.coefficients))
                     if c.identity == intervention.identity else c for c in cells]
        scores = np.column_stack([c.score(keys, a) for c in cells]) if cells else np.empty((len(a), 0))
        selected = np.full(len(a), -1, dtype=int)
        mean = base.copy()
        if cells:
            winners = scores.argmax(axis=1)
            if intervention and intervention.mode == "force":
                forced = next(i for i, cell in enumerate(cells) if cell.identity == intervention.identity)
                # Interventions may choose a different winner only within numerical support.
                winners[scores[:, forced] > 0.] = forced
            for i, cell in enumerate(cells):
                take = (winners == i) & (scores[:, i] > 0.)
                mean[take] += cell.correction(keys[take], scores[take, i]).astype(mean.dtype)
                selected[take] = cell.identity
        return mean, selected, scores, cells


@dataclass(frozen=True)
class Gate:
    max_live: int = 6
    min_fit: int = 18
    neighbors: int = 40
    min_local_rows: int = 4
    min_improvement: float = 0.035
    max_regression: float = 0.015
    min_signal: float = 0.001
    ridge: float = 0.75


class Discovery:
    def __init__(self, gate):
        self.gate = gate
        self.reviews = 0
        self.fits = 0
        self.fit_rows = 0
        self.seconds = 0.

    def _fit(self, identity, revision, action, center, radius, keys, residual, ids):
        self.fits += 1
        self.fit_rows += len(ids)
        features = np.column_stack((np.ones(len(keys)), keys-center))
        taper = np.clip(3*(1-np.linalg.norm(keys-center, axis=1)/radius), 0., 1.)
        features *= taper[:, None]
        penalty = np.eye(features.shape[1])*self.gate.ridge
        penalty[0, 0] *= 0.25
        coefficients = np.linalg.solve(features.T@features+penalty, features.T@residual)
        return Cell(identity, revision, int(action), center.copy(), radius, coefficients, tuple(ids))

    def review(self, agent, validation, transfer, protected, emit, experience_id):
        begin = perf_counter()
        self._review(agent, validation, transfer, protected, emit, experience_id)
        self.seconds += perf_counter()-begin

    def _review(self, agent, validation, transfer, protected, emit, experience_id):
        self.reviews += 1
        memory, bank, predictor = agent.replay, agent.bank, agent.model
        x, a, y = memory.batch(range(len(memory)))
        base = predictor.predict(x, a)[0]
        corrected, selected, _, _ = bank.route(x, a, base)
        keys = key(x)
        residual = y-corrected
        old = None
        # Refit an existing module periodically using new online observations in its support.
        if bank.live and (self.reviews % 3 == 0 or len(bank.live) >= self.gate.max_live):
            old = list(bank.live.values())[(self.reviews//3) % len(bank.live)]
            take = np.flatnonzero(old.score(keys, a) > 0.)[-2*self.gate.neighbors:]
            previous = set(old.evidence)
            if len(take) < self.gate.min_fit or sum(memory.ids[i] not in previous for i in take) < 8:
                return
            identity, revision, action, center, radius = (
                old.identity, old.revision+1, old.action, old.center, old.radius)
            kind = "revision"
        else:
            kind = "residual" if self.reviews % 2 else "recurrence"
            hypotheses = []
            for anchor in range(max(0, len(a)-128), len(a), 4):
                eligible = np.flatnonzero(a == a[anchor])
                if len(eligible) < self.gate.min_fit:
                    continue
                distance = np.linalg.norm(keys[eligible]-keys[anchor], axis=1)
                nearest = np.argsort(distance, kind="stable")[:self.gate.neighbors]
                take = eligible[nearest]
                values = residual[take]
                signal = float((values.mean(axis=0)**2).mean())
                mse = float((values**2).mean())
                effect = (y[take]-x[take, :OBS]).mean(axis=0)
                repeatability = float((effect**2).mean())
                priority = signal if kind == "residual" else signal * repeatability/(mse+1e-8)
                hypotheses.append((priority, signal, anchor, take, float(distance[nearest[-1]])))
            if not hypotheses:
                return
            _, signal, anchor, take, distance = max(hypotheses, key=lambda item: item[0])
            if signal < self.gate.min_signal:
                return
            identity, revision, action = bank.next_id, 1, a[anchor]
            bank.next_id += 1
            center, radius = keys[anchor], max(0.2, 1.35*distance)
        fit_cells = [c for c in bank.live.values() if c is not old]
        if old is not None:
            residual = y-bank.route(x, a, base, cells=fit_cells)[0]
        cell = self._fit(identity, revision, action, center, radius, keys[take], residual[take],
                         [memory.ids[i] for i in take])
        # Same coefficient count with an input-independent center fixed at initialization.
        fixed = self._fit(identity, revision, action, np.zeros_like(center), radius,
                          keys[take], residual[take], cell.evidence)
        proposed = dict(trigger=kind, cell=cell.description(),
                        online_old_mse=float(((y[take]-corrected[take])**2).mean()),
                        examples=[dict(id=memory.ids[i], backbone=base[i], incumbent=corrected[i],
                                       observed=y[i]) for i in take[:3]],
                        covered_by_other_cells=int((selected[take] >= 0).sum()))
        emit("CONCEPT_PROPOSED", experience_id, identity, "live" if old else "absent", "hold", proposed)

        def compare(dataset):
            vx, va, vy = dataset.arrays()
            vb = predictor.predict(vx, va)[0]
            before = bank.route(vx, va, vb)[0]
            after, routed, _, _ = bank.route(vx, va, vb, cells=[*fit_cells, cell])
            no_cell = bank.route(vx, va, vb, cells=fit_cells)[0]
            fixed_mean = bank.route(vx, va, vb, cells=[*fit_cells, fixed])[0]
            support = routed == identity
            old_error = ((before-vy)**2).mean(axis=1)
            new_error = ((after-vy)**2).mean(axis=1)
            removed = ((no_cell-vy)**2).mean(axis=1)
            fixed_error = ((fixed_mean-vy)**2).mean(axis=1)
            return dict(n=len(va), support=int(support.sum()),
                        matched_ids=[dataset.ids[i] for i in np.flatnonzero(support)],
                        old_mse=float(old_error.mean()), new_mse=float(new_error.mean()),
                        ablated_mse=float(removed.mean()), fixed_expert_mse=float(fixed_error.mean()),
                        local_before=float(old_error[support].mean()) if support.any() else None,
                        local_after=float(new_error[support].mean()) if support.any() else None)

        near, shifted, past = map(compare, (validation, transfer, protected))
        overlap = max((float(np.mean(c.score(keys[take], a[take]) > 0.)) for c in fit_cells), default=0.)
        reasons = []
        if near["support"] < self.gate.min_local_rows:
            reasons.append("low_support")
        elif near["local_after"] >= (1-self.gate.min_improvement)*near["local_before"]:
            reasons.append("insufficient_local_gain")
        if near["new_mse"] >= near["ablated_mse"]:
            reasons.append("no_ablation_gain")
        for name, stats in (("validation", near), ("transfer_dev", shifted), ("protected", past)):
            if stats["new_mse"] > stats["old_mse"]*(1+self.gate.max_regression):
                reasons.append(name+"_regression")
        if overlap > 0.86:
            reasons.append("overlapping_support")
        evidence = dict(validation=near, transfer_dev=shifted, protected=past, overlap=overlap,
                        reasons=reasons, revision=revision, coefficient_count=cell.coefficients.size,
                        fixed_expert_same_fit_rows=len(take))
        emit("CONCEPT_VALIDATED", experience_id, identity, "hold", "hold", evidence)
        if reasons:
            emit("CONCEPT_REJECTED", experience_id, identity, "hold", "rejected", evidence)
            if old and near["ablated_mse"] < 0.97*near["old_mse"] and (
                    shifted["ablated_mse"] < shifted["old_mse"] and
                    past["ablated_mse"] <= past["old_mse"]*(1+self.gate.max_regression)):
                del bank.live[identity]
                emit("CONCEPT_RETIRED", experience_id, identity, old.revision, "retired", evidence)
            return
        bank.publish(cell)
        event = "CONCEPT_REVISED" if old else "CONCEPT_APPROVED"
        emit(event, experience_id, identity, old.revision if old else "hold", revision, evidence)

