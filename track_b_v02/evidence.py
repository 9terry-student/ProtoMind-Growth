"""Numeric-only experience partitions, hypothesis search and admission."""
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from track_b_origin.concepts import Discovery, Registry
from track_b_origin.environment import ACTIONS, OBS
from track_b_origin.memory import Replay
from track_b_origin.representation import key

# Assign whole episodes before observing outcomes. The last three are fresh each cycle.
BLOCKS = ("train", "fit", "train", "fit", "probe", "near", "robust", "past")
APPROVAL = ("near", "robust", "past")


class Evidence(Replay):
    def arrays(self):
        return self.batch(range(len(self)))

    def logical_bytes(self):
        return sum(x.nbytes+y.nbytes+8+len(i.encode()) for x, y, i in zip(self.x, self.y, self.ids))


class CountedRegistry(Registry):
    def __init__(self):
        super().__init__()
        self.score_rows = 0
        self.seconds = 0.

    def route(self, x, a, base, *, cells=None, intervention=None):
        live = self.live if cells is None else cells
        self.score_rows += len(a)*len(live)
        start = perf_counter()
        result = super().route(x, a, base, cells=cells, intervention=intervention)
        self.seconds += perf_counter()-start
        return result


@dataclass
class Proposal:
    cell: object
    old: object
    trigger: str
    anchor: str
    priority: float


class Lifecycle(Discovery):
    def __init__(self, gate, structure):
        super().__init__(gate)
        self.structure = structure
        self.search_rows = 0
        self.search_seconds = 0.
        self.fixed_geometry = {}
        self.decisions = Counter()

    def propose(self, model, bank, fit, cycle, choose_validation):
        begin = perf_counter()
        try:
            return self._propose(model, bank, fit, cycle, choose_validation)
        finally:
            self.search_seconds += perf_counter()-begin

    def _propose(self, model, bank, fit, cycle, choose_validation):
        if self.structure in ("noncell", "no_generation", "capacity"):
            return None
        self.reviews += 1
        x, a, y = fit.arrays()
        keys = key(x)
        base = model.predict(x, a)[0]
        old = None
        if self.structure.startswith("fixed"):
            # Six slots; the sixth is a second region for action 0.
            slot = (cycle-1) % self.gate.max_live + 1
            action = (slot-1) % ACTIONS
            eligible = np.flatnonzero(a == action)
            if len(eligible) < 8:
                return None
            if slot not in self.fixed_geometry:
                center = keys[eligible].mean(axis=0) if self.structure == "fixed_slots" else np.zeros(keys.shape[1])
                if slot == 6 and self.structure == "fixed_geometry":
                    center[0] = 0.8
                radius = (max(0.4, 1.5*float(np.quantile(np.linalg.norm(keys[eligible]-center, axis=1), .8)))
                          if self.structure == "fixed_slots" else 2.0)
                self.fixed_geometry[slot] = (center, radius)
            center, radius = self.fixed_geometry[slot]
            take = eligible[np.argsort(np.linalg.norm(keys[eligible]-center, axis=1), kind="stable")[:self.gate.neighbors]]
            self.search_rows += len(eligible)
            old = bank.live.get(slot)
            revision = max((r for i, r in bank.snapshots if i == slot), default=0)+1
            identity, anchor, priority, trigger = slot, take[0], 0., self.structure
        else:
            corrected = bank.route(x, a, base)[0]
            residual = y-corrected
            proposals = []
            revisiting = bank.live and (cycle % 3 == 0 or len(bank.live) >= self.gate.max_live)
            if revisiting:
                for incumbent in bank.live.values():
                    take = np.flatnonzero(incumbent.score(keys, a) > 0.)[-self.gate.neighbors:]
                    self.search_rows += len(a)
                    if len(take) >= 8 and sum(fit.ids[i] not in incumbent.evidence for i in take) >= 4:
                        priority = float((residual[take]**2).mean())
                        proposals.append((priority, take[-1], take, incumbent.center, incumbent.radius, incumbent))
            if len(bank.live) < self.gate.max_live:
                for anchor in range(max(0, len(a)-128), len(a), 4):
                    eligible = np.flatnonzero(a == a[anchor])
                    if len(eligible) < 8:
                        continue
                    distance = np.linalg.norm(keys[eligible]-keys[anchor], axis=1)
                    self.search_rows += len(eligible)
                    nearest = np.argsort(distance, kind="stable")[:self.gate.neighbors]
                    take = eligible[nearest]
                    signal = float((residual[take].mean(axis=0)**2).mean())
                    if signal < self.gate.min_signal:
                        continue
                    radius = max(0.25, 1.35*float(distance[nearest[-1]]))
                    priority = signal
                    if choose_validation:
                        # Prefer a falsifiable hypothesis with broader support on self observations.
                        coverage = np.mean(np.linalg.norm(keys-keys[anchor], axis=1) < radius)
                        priority *= float(coverage)**.5
                    proposals.append((priority, anchor, take, keys[anchor], radius, None))
            if not proposals:
                return None
            revision_pool = [p for p in proposals if p[-1] is not None]
            priority, anchor, take, center, radius, old = max(revision_pool or proposals, key=lambda p: p[0])
            action = a[anchor] if old is None else old.action
            identity = bank.next_id if old is None else old.identity
            revision = 1 if old is None else max(r for i, r in bank.snapshots if i == identity)+1
            if old is None:
                bank.next_id += 1
            trigger = "revision" if old is not None else "residual"
        retained = [cell for cell in bank.live.values() if cell is not old]
        residual = y-bank.route(x, a, base, cells=retained)[0]
        candidate = self._fit(identity, revision, action, center, radius, keys[take], residual[take],
                              [fit.ids[i] for i in take])
        return Proposal(candidate, old, trigger, fit.ids[anchor], priority)

    def judge(self, model, bank, proposal, splits, use_gate):
        begin = perf_counter()
        cell, old = proposal.cell, proposal.old
        before = list(bank.live.values())
        retained = [c for c in before if c is not old]
        after = [*retained, cell]
        if not use_gate:
            bank.publish(cell)
            self.decisions["ungated"] += 1
            return "ungated", {}, before, after
        ids = [i for split in splits for i in split.ids]
        if len(set(ids)) != len(ids) or set(ids).intersection(cell.evidence):
            raise ValueError("Approval requires disjoint evidence")
        stats = {role: contrast(model, bank, split, before, after, retained, cell.identity)
                 for role, split in zip(APPROVAL, splits, strict=True)}
        near = stats["near"]
        reasons = []
        if near["support"] < self.gate.min_local_rows:
            reasons.append("low_support")
        elif near["local_gain"] <= near["local_before"]*self.gate.min_improvement:
            reasons.append("insufficient_local_gain")
        if near["after_mse"] >= near["removed_mse"]:
            reasons.append("no_ablation_gain")
        for role, values in stats.items():
            if values["after_mse"] > values["before_mse"]*(1+self.gate.max_regression):
                reasons.append(role+"_regression")
        if reasons:
            decision = "rejected"
            if old is not None and near["removed_mse"] < .97*near["before_mse"] and all(
                s["removed_mse"] <= s["before_mse"]*(1+self.gate.max_regression) for s in stats.values()
            ):
                del bank.live[cell.identity]
                decision = "retired"
        else:
            bank.publish(cell)
            decision = "revised" if old is not None else "approved"
        self.seconds += perf_counter()-begin
        self.decisions[decision] += 1
        return decision, {"splits": stats, "reasons": reasons}, before, after


def contrast(model, bank, data, before, after, removed, identity):
    x, a, y = data.arrays()
    base = model.predict(x, a)[0]
    p = bank.route(x, a, base, cells=before)[0]
    q, winners, _, _ = bank.route(x, a, base, cells=after)
    r = bank.route(x, a, base, cells=removed)[0]
    support = winners == identity
    l1, l2, l3 = (((pred-y)**2).mean(axis=1) for pred in (p, q, r))
    return dict(rows=len(a), ids=list(data.ids), matched_ids=[data.ids[i] for i in np.flatnonzero(support)],
                support=int(support.sum()), before_mse=float(l1.mean()), after_mse=float(l2.mean()),
                removed_mse=float(l3.mean()), local_before=float(l1[support].mean()) if support.any() else None,
                local_gain=float((l1-l2)[support].mean()) if support.any() else None)


def validation_action(history, means, base, bank, candidate, counts, rng):
    """Score an actual next action, using only observed history and a frozen hypothesis."""
    from track_b_origin.representation import advance

    x = np.repeat(history[None], ACTIONS, axis=0)
    actions = np.arange(ACTIONS)
    retained = [c for c in bank.live.values() if c.identity != candidate.identity]
    predictions, selected, _, _ = bank.route(x, actions, base, cells=[*retained, candidate])
    disagreement = ((predictions-means)**2).mean(axis=1)
    direct = np.where(selected == candidate.identity, disagreement, 0.)
    next_x = advance(x, actions, means)
    future_support = candidate.score(key(next_x), np.full(ACTIONS, candidate.action))
    bonus = 0.002/np.sqrt(np.asarray(counts)+1)
    utility = direct + .018*future_support + bonus
    explore = rng.random() < .12
    action = int(rng.integers(ACTIONS)) if explore else int(np.argmax(utility))
    return action, utility, direct, future_support, explore
