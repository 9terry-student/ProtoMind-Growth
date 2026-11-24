"""Versioned relationship memory and numerical inference, independent of simulators."""
from dataclasses import dataclass, replace
from math import sqrt

import numpy as np

from track_b_origin.environment import OBS
from track_b_origin.representation import key


def ref(cell):
    return int(cell.identity), int(cell.revision)


@dataclass(frozen=True)
class Edge:
    identity: int
    revision: int
    source: tuple[int, int]
    target: tuple[int, int]
    method: str
    proposed_at: str
    fit_ids: tuple[str, ...]
    hold_ids: tuple[str, ...]
    coefficients: tuple
    lower: tuple
    upper: tuple
    score: float
    validation: dict
    status: str
    parent: tuple[int, int] | None = None

    @property
    def token(self):
        return self.identity, self.revision


class Relations:
    def __init__(self):
        self.history = {}
        self.live = {}
        self.protected = set()
        self.events = []
        self.usage = {}
        self.impacts = {}

    def record(self, edge, cells):
        if edge.token in self.history or edge.revision < 1:
            raise ValueError("Duplicate or invalid edge revision")
        previous = max((revision for identity, revision in self.history if identity == edge.identity), default=0)
        if edge.revision != previous+1 or edge.parent != ((edge.identity, previous) if previous else None):
            raise ValueError("Missing predecessor")
        independent(edge.fit_ids, edge.hold_ids)
        if edge.source == edge.target:
            raise ValueError("Invalid endpoints or overlapping evidence")
        if edge.status not in {"APPROVED", "HOLD", "REJECTED"}:
            raise ValueError("Invalid disposition")
        if edge.status == "APPROVED" and (
            edge.method != "interaction" or not {edge.source, edge.target} <= {ref(c) for c in cells}
        ):
            raise ValueError("Approval requires current endpoints and predictive evidence")
        self.events.extend(({"edge": edge.token, "state": state} for state in ("PROPOSED", edge.status)))
        self.history[edge.token] = edge
        if edge.status == "APPROVED":
            if edge.identity in self.live:
                self.events.append({"edge": self.live[edge.identity], "state": "REVISED", "by": edge.token})
            self.live[edge.identity] = edge.token

    def invalidate(self, cells):
        valid = {ref(c) for c in cells}
        for identity, token in tuple(self.live.items()):
            edge = self.history[token]
            if not {edge.source, edge.target} <= valid:
                del self.live[identity]
                self.events.append({"edge": token, "state": "HOLD", "reason": "node_revision"})

    def retire(self, identity):
        token = self.live[identity]
        if token in self.protected:
            raise ValueError("Protected relation")
        del self.live[identity]
        self.events.append({"edge": token, "state": "RETIRED"})

    def approved(self, cells):
        valid = {ref(c) for c in cells}
        return tuple(self.history[t] for t in self.live.values()
                     if {self.history[t].source, self.history[t].target} <= valid)


def features(x):
    obs = x[:, :OBS].astype(np.float64)
    return np.column_stack((np.ones(len(obs)), obs, np.maximum(obs, 0.), np.minimum(obs, 0.)**2))


def rows_for(source, target, pair):
    return (source == pair[0]) & (target == pair[1])


def support(x, edge):
    obs = x[:, :OBS]
    return ((obs >= edge.lower) & (obs <= edge.upper)).all(axis=1)


def effect(x, edge):
    return (features(x) @ np.asarray(edge.coefficients)) * support(x, edge)[:, None]


def episode_partition(episodes):
    return {i.rsplit("/", 1)[0] for i in episodes}


def independent(*splits):
    partitions = [episode_partition(split) for split in splits]
    if sum(map(len, partitions)) != len(set().union(*partitions)):
        raise ValueError("Overlapping evidence episodes")


def fit_coefficients(x, residual):
    f = features(x)
    return np.linalg.solve(f.T@f+.4*np.eye(f.shape[1]), f.T@residual)


def validate_fit(prediction, residual, ids):
    before = np.square(residual).mean(axis=1)
    after = np.square(residual-prediction).mean(axis=1)
    episodes = np.array([i.rsplit("/", 1)[0] for i in ids])
    blocks = np.unique(episodes)
    gain = np.array([(before-after)[episodes == ep].mean() for ep in blocks])
    uncertainty = float(gain.std(ddof=1)/sqrt(len(gain))) if len(gain) > 1 else None
    return dict(rows=len(ids), episodes=len(blocks), before=float(before.mean()) if len(ids) else None,
                after=float(after.mean()) if len(ids) else None,
                gain=float(gain.mean()) if len(ids) else None, uncertainty=uncertainty)


def decision(stats):
    if stats["rows"] < 16 or stats["episodes"] < 8:
        return "HOLD"
    if stats["gain"] > max(.00008, .07*stats["before"], 1.64*stats["uncertainty"]):
        return "APPROVED"
    return "REJECTED"


def fit_edge(identity, pair, refs, fit, hold, method="interaction", parent=None):
    independent(fit.ids, hold.ids)
    rows = rows_for(fit.source, fit.target, pair)
    keep = rows_for(hold.source, hold.target, pair)
    x, residual = fit.x[rows], fit.residual[rows]
    coefficients = fit_coefficients(x, residual)
    if method == "coactivation":
        coefficients[1:] = 0.
        coefficients[0] = residual.mean(axis=0)
    lo, hi = x[:, :OBS].min(axis=0), x[:, :OBS].max(axis=0)
    margin = .15*(hi-lo)+.03
    edge = Edge(identity, parent.revision+1 if parent else 1, refs[pair[0]], refs[pair[1]], method,
                fit.ids[np.flatnonzero(rows)[0]], tuple(fit.ids[rows]), tuple(hold.ids[keep]),
                tuple(map(tuple, coefficients)), tuple(lo-margin), tuple(hi+margin),
                float(np.mean(np.square(residual))-np.mean(np.square(residual-features(x)@coefficients))),
                {}, "HOLD", parent.token if parent else None)
    predicted = effect(hold.x[keep], edge)
    stats = validate_fit(predicted, hold.residual[keep], hold.ids[keep])
    stats["within_support"] = int(support(hold.x[keep], edge).sum())
    target_only = fit.target == pair[1]
    pooled = fit_coefficients(fit.x[target_only], fit.residual[target_only])
    stats["target_only_control"] = validate_fit(
        (features(hold.x[keep]) @ pooled)*support(hold.x[keep], edge)[:, None],
        hold.residual[keep], hold.ids[keep])
    stats["constant_control"] = validate_fit(
        residual.mean(axis=0)*support(hold.x[keep], edge)[:, None], hold.residual[keep], hold.ids[keep])
    verdict = decision(stats) if method == "interaction" else "HOLD"
    if verdict == "APPROVED":
        controls = (stats["constant_control"]["gain"], stats["target_only_control"]["gain"])
        if stats["gain"] <= max(controls)+.00003:
            stats["reason"] = "matched_control_explains_hold"
            verdict = "REJECTED"
    stats.setdefault("reason", {"APPROVED": "episode_gain_over_controls", "HOLD": "insufficient_support",
                                "REJECTED": "insufficient_gain"}[verdict] if method=="interaction"
                     else "frequency_control_ineligible")
    return replace(edge, validation=stats, status=verdict)


def propose(cells, fit, hold, registry, maximum=12):
    refs = {c.identity: ref(c) for c in cells}
    observed = np.column_stack((fit.source, fit.target))
    pairs, counts = np.unique(observed, axis=0, return_counts=True)
    eligible = [(tuple(map(int, pair)), int(count)) for pair, count in zip(pairs, counts, strict=True)
                if count >= 16 and pair[0] != pair[1] and all(i in refs for i in pair)]
    # Rank on fit data only. Hold outcomes cannot change the search order.
    def ranking(row):
        pair, _ = row
        mask = rows_for(fit.source, fit.target, pair)
        x, r = fit.x[mask], fit.residual[mask]
        return float(np.mean(r**2)-np.mean((r-features(x)@fit_coefficients(x, r))**2))

    ordered = sorted(eligible, key=ranking, reverse=True)
    for i, (pair, _) in enumerate(ordered[:maximum], 1):
        registry.record(fit_edge(i, pair, refs, fit, hold), cells)
    controls = []
    for i, (pair, _) in enumerate(sorted(eligible, key=lambda r: -r[1])[:maximum], 1):
        edge = fit_edge(maximum+i, pair, refs, fit, hold, "coactivation")
        registry.record(edge, cells)
        controls.append(edge)
    return controls, [{"pair": pair, "frequency": count, "fit_score": ranking((pair, count))}
                      for pair, count in ordered]


def shuffled(edges, cells, frequency, seed, forbidden=()):
    """Preserve edge count, matching activation support where feasible."""
    rng = np.random.default_rng(seed)
    refs = [ref(c) for c in cells]
    forbidden = set(forbidden) | {(e.source, e.target) for e in edges}
    remaining = [(s, t) for s in refs for t in refs if s != t and (s, t) not in forbidden]
    result = []
    for edge in edges:
        if not remaining:
            break
        count = frequency.get((edge.source[0], edge.target[0]), 0)
        rng.shuffle(remaining)
        pair = min(remaining, key=lambda p: abs(frequency.get((p[0][0], p[1][0]), 0)-count))
        remaining.remove(pair)
        result.append(replace(edge, source=pair[0], target=pair[1]))
    return tuple(result)
