"""Candidate evaluation and transactional concept registry."""
from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np

from track_b_origin.concepts import Discovery
from track_b_origin.representation import key
from track_b_v02.evidence import CountedRegistry


def snapshot_key(cell):
    return cell.identity, cell.revision


@dataclass
class Candidate:
    operation: str
    parents: tuple
    children: tuple
    anchor: str = ""
    priority: float = 0.


class Bank(CountedRegistry):
    def __init__(self):
        super().__init__()
        self.birth = {}
        self.lineage = {}
        self.protected = set()

    def allocate(self):
        identity = self.next_id
        self.next_id += 1
        return identity

    def publish_candidate(self, candidate, frame):
        """Apply only a gate-approved transaction, retaining immutable archive revisions."""
        parents = {c.identity for c in candidate.parents}
        if len(parents) != len(candidate.parents) or any(
                self.live.get(c.identity) is not c for c in candidate.parents):
            raise ValueError("Candidate parent is stale")
        child_ids = {c.identity for c in candidate.children}
        if len(child_ids) != len(candidate.children):
            raise ValueError("Duplicate child ID")
        if (child_ids & self.live.keys()) - parents:
            raise ValueError("Child collides with unrelated live ID")
        if candidate.operation == "RETIRE" and any(
            identity in parents for identity, _ in self.protected
        ):
            raise ValueError("Retirement would invalidate a protected reference")
        archived = {}
        for cell in candidate.children:
            expected = self.revision(cell.identity)
            if cell.revision != expected:
                raise ValueError("Revision out of order")
            cell = replace(cell, center=cell.center.copy(), coefficients=cell.coefficients.copy())
            cell.center.flags.writeable = cell.coefficients.flags.writeable = False
            archived[snapshot_key(cell)] = cell
        result = proposed(list(self.live.values()), candidate)
        self.live = {c.identity: archived.get(snapshot_key(c), c) for c in result}
        for version, cell in archived.items():
            self.snapshots[version] = cell
            self.lineage[version] = tuple(snapshot_key(c) for c in candidate.parents)
            self.birth[version] = frame

    def revision(self, identity):
        return max((r for i, r in self.snapshots if i == identity), default=0)+1


def proposed(before, candidate):
    children = {c.identity: c for c in candidate.children}
    parents = {c.identity for c in candidate.parents}
    result = [children.pop(c.identity, c) for c in before if c.identity not in parents or c.identity in children]
    return [*result, *children.values()]


def contrast(bank, base, data, before, candidate):
    x, a, y = data.arrays()
    after = proposed(before, candidate)
    parent_ids = {c.identity for c in candidate.parents}
    child_ids = {c.identity for c in candidate.children}
    removed = [c for c in before if c.identity not in parent_ids]
    p, p_ids, _, _ = bank.route(x, a, base, cells=before)
    q, q_ids, _, _ = bank.route(x, a, base, cells=after)
    r, _, _, _ = bank.route(x, a, base, cells=removed)
    keys = key(x)
    geom = np.zeros(len(a), dtype=bool)
    for c in (*candidate.parents, *candidate.children):
        geom |= c.score(keys, a) > 0
    routed = np.isin(q_ids, list(child_ids)) if child_ids else np.isin(p_ids, list(parent_ids))
    losses = [((z-y)**2).mean(axis=1) for z in (p, q, r)]
    first, new, ablated = losses
    def mean(values, mask):
        return float(values[mask].mean()) if mask.any() else None
    return dict(ids=list(data.ids), matched_ids=[data.ids[i] for i in np.flatnonzero(routed)],
                support=int(routed.sum()), child_support={c.identity: int((q_ids==c.identity).sum()) for c in candidate.children}, geometric_support=int(geom.sum()),
                unrouted_support=int((geom & ~routed).sum()),
                before=float(first.mean()), after=float(new.mean()), removed=float(ablated.mean()),
                local_before=mean(first, routed), local_gain=mean(first-new, routed),
                outside_gain=mean(first-new, ~geom), route=np.stack((p_ids,q_ids), axis=-1),
                losses=np.stack(losses, axis=-1))


def reasons(stats, gate, minimum=None, retirement=False):
    near = stats["near"]
    minimum = gate.min_local_rows if minimum is None else minimum
    why = []
    if near["support"] < minimum:
        why.append("low_support")
    elif near["local_gain"] <= gate.min_improvement*near["local_before"]:
        why.append("insufficient_local_gain")
    if not retirement and near["after"] >= near["removed"]:
        why.append("no_ablation_gain")
    why.extend(role+"_regression" for role, s in stats.items()
               if s["after"] > s["before"]*(1+gate.max_regression))
    return why


def assess(model, bank, splits, before, candidate, reserved=()):
    ids = [i for data in splits.values() for i in data.ids]
    evidence = {i for c in candidate.children for i in c.evidence}
    if len(ids) != len(set(ids)) or (evidence | set(reserved)).intersection(ids):
        raise ValueError("Gate evidence overlaps with fit, train or another gate role")
    return {role: contrast(bank, model.predict(*data.arrays()[:2])[0], data, before, candidate)
            for role, data in splits.items()}


class Edits(Discovery):
    def __init__(self, gate):
        super().__init__(gate)
        self.search_rows = 0

    def candidates(self, model, bank, cell, fit, enabled):
        start = perf_counter()
        try:
            return self._candidates(model, bank, cell, fit, enabled)
        finally:
            self.seconds += perf_counter()-start

    def _candidates(self, model, bank, cell, fit, enabled):
        x, a, y = fit.arrays()
        keys = key(x)
        self.search_rows += len(a)
        eligible = np.flatnonzero(cell.score(keys, a) > 0)
        recent = eligible[-self.gate.neighbors:]
        old = set(cell.evidence)
        original = np.array([i for i, name in enumerate(fit.ids) if name in old], dtype=int)
        base = model.predict(x, a)[0]
        cells = list(bank.live.values())
        residual = y-bank.route(x, a, base, cells=[c for c in cells if c is not cell])[0]
        version = bank.revision(cell.identity)

        def fit_one(rows, identity, rev, center, radius, target=residual):
            return self._fit(identity, rev, cell.action, center, radius, keys[rows],
                             target[rows], [fit.ids[i] for i in rows])

        options = []
        if "REFIT" in enabled and len(original) >= 8:
            options.append(Candidate("REFIT", (cell,), (fit_one(
                original, cell.identity, version, cell.center, cell.radius),)))
        if "REVISE" in enabled and len(recent) >= 8 and sum(fit.ids[i] not in old for i in recent) >= 4:
            options.append(Candidate("REVISE", (cell,), (fit_one(
                recent, cell.identity, version, cell.center, cell.radius),)))
        if "SPLIT" in enabled and len(cells) < self.gate.max_live and len(recent) >= 16:
            axis = int(np.argmax(keys[recent].var(axis=0)))
            groups = np.array_split(recent[np.argsort(keys[recent, axis], kind="stable")], 2)
            if float(residual[groups[0]].mean(axis=0) @ residual[groups[1]].mean(axis=0)) < 0:
                children = []
                for rows in groups:
                    center = keys[rows].mean(axis=0)
                    radius = max(.15, 1.15*float(np.linalg.norm(keys[rows]-center, axis=1).max()))
                    children.append(fit_one(rows, bank.allocate(), 1, center, radius))
                options.append(Candidate("SPLIT", (cell,), tuple(children)))
        if "MERGE" in enabled:
            peers = [c for c in cells if c is not cell and c.action == cell.action]
            for peer in peers:
                s1, s2 = (c.score(keys, a) > 0 for c in (cell, peer))
                self.search_rows += len(a)
                if (s1 & s2).sum() < max(8, .4*(s1 | s2).sum()):
                    continue
                rows = np.flatnonzero(s1 | s2)[-self.gate.neighbors:]
                center = keys[rows].mean(axis=0)
                radius = max(.25, 1.15*float(np.linalg.norm(keys[rows]-center, axis=1).max()))
                retained = [c for c in cells if c is not cell and c is not peer]
                target = y-bank.route(x, a, base, cells=retained)[0]
                options.append(Candidate("MERGE", (cell, peer),
                                         (fit_one(rows, bank.allocate(), 1, center, radius, target),)))
                break
        if "RETIRE" in enabled:
            options.append(Candidate("RETIRE", (cell,), ()))
        return options

