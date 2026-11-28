"""NumPy port of v3.1 core_rsl.Core / rank_rsl.RankCore plus v3.2 instrumentation hooks.

The natural lifecycle is unchanged. `self.costs` decomposes process CPU by category (E1); the
v3.1 `resources` counters are kept with identical meaning. Policies for v3.2 subclass `Core` and
override `proposal` only; `step` is shared so admission/certification/route rules stay identical.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import time

import numpy as np

from nn_np import (Adam, BUS, Child, F32, WideTrace, gain, loss, predict, seed, train, weights_hash)
from world_luk import STEPS, byte_hash

COST_KEYS = ("backbone", "replay", "trial_train", "trial_eval", "parent_state", "live_train", "certify_eval",
             "route_eval", "online_eval", "bookkeeping")


class Clock:
    def __init__(self, costs):
        self.costs = costs

    def __call__(self, key):
        return _Tick(self.costs, key)


class _Tick:
    def __init__(self, costs, key):
        self.costs, self.key = costs, key

    def __enter__(self):
        self.t = time.process_time()

    def __exit__(self, *a):
        self.costs[self.key] += time.process_time() - self.t


@dataclass
class Revision:
    key: str
    parent: str | None
    depth: int
    birth: int
    certified: int
    model: Child
    anchor: Child
    witness: tuple
    witness_hash: str
    meta: dict = field(default_factory=dict)


@dataclass
class Candidate:
    model: Child
    optimizer: Adam
    anchor: Child
    parent: str | None
    birth: int
    streak: int = 0
    meta: dict = field(default_factory=dict)


def duplicate(c):
    m = c.model.copy()
    return Candidate(m, c.optimizer.copy_for(m), c.anchor, c.parent, c.birth, c.streak, dict(c.meta))


class BatchGraph:
    """One causal execution per frozen revision per batch; forbids forward references and cycles."""

    def __init__(self, bank, item, counts=None, blocked_edge=None, costs=None, override=None):
        self.bank, self.item, self.cache, self.active = bank, item, {}, set()
        self.counts, self.blocked_edge, self.costs = counts, blocked_edge, costs
        self.override = override or {}

    def run(self, key):
        if key in self.active:
            raise ValueError("Cycle in revision execution")
        if key not in self.cache:
            rev = self.bank[key]
            self.active.add(key)
            parent = rev.parent
            if parent is not None and self.bank[parent].certified >= rev.birth:
                raise ValueError("Parent revision must predate child birth")
            blocked = self.blocked_edge == (key, parent)
            if key in self.override:
                bus = self.override[key]
            else:
                bus = self.bus(None if blocked else parent)
            start = time.process_time()
            self.cache[key] = rev.model.forward(self.item, bus)
            dt = time.process_time() - start
            if self.costs is not None:
                self.costs["parent_state"] += dt
            if self.counts is not None:
                self.counts["state_call_cpu"] += dt
                self.counts["revision_calls"] += 1
                self.counts["revision_steps"] += self.item[1].shape[0] * STEPS
            self.active.remove(key)
        return self.cache[key]

    def bus(self, key):
        return None if key is None else self.run(key)[1]


def revision_key(c, slot):
    stamp = (c.parent, c.model.kind, c.birth, slot, weights_hash(c.model), weights_hash(c.anchor))
    return hashlib.sha256(repr(stamp).encode()).hexdigest()


def new_resources():
    return dict(cpu=0., state_call_cpu=0., revision_calls=0, revision_steps=0, peak_cache_bytes=0,
                backbone_updates=0, candidate_updates=0, replay_updates=0, trial_updates=0,
                selection_transitions=0, validation_transitions=0, train_transitions=0)


class Core:
    """v3.1 RSL lifecycle. arm in RSL, NoComposition, WarmGRU, Window32, WideTrace, MonoReplay."""

    def __init__(self, root, arm):
        self.root, self.arm = root, arm
        kind = {"Window32": "window", "MonoReplay": "wide"}.get(arm, "state")
        init = seed("rsl-base", root)
        self.base = WideTrace(init) if arm == "WideTrace" else Child(kind, init)
        self.base_opt = Adam(self.base, 0.008)
        self.bank, self.live, self.route, self.clock = {}, None, None, 0
        self.replay, self.events = [], []
        self.resources = new_resources()
        self.costs = dict.fromkeys(COST_KEYS, 0.)
        self.tick = Clock(self.costs)
        self.composes = arm in ("RSL",)
        self.lifecycle = arm in ("RSL", "NoComposition")
        self.previous = None

    # ---------------------------------------------------------------- backbone hooks (v3.2)
    def base_predict(self, item):
        return predict(self.base, item)

    def base_train(self, item, n):
        train(self.base, self.base_opt, item, F32(0), None, n)

    def base_anchor(self):
        return self.base.copy()

    # ---------------------------------------------------------------- shared helpers
    def predict(self, item, account=False):
        base = self.base_predict(item)
        if self.route is None:
            return base
        graph = BatchGraph(self.bank, item, self.resources if account else None,
                           costs=self.costs if account else None)
        return base + graph.run(self.route)[0]

    def parents(self):
        return list(reversed(list(self.bank)[-3:])) if self.composes else []

    def new_trial(self, kind, i):
        m = Child(kind, seed("rsl-candidate", self.root, i))
        return m, Adam(m, 0.009)

    def train_trial(self, m, opt, item, bg, bus, n):
        with self.tick("trial_train"):
            train(m, opt, item, bg, bus, n)
        self.resources["trial_updates"] += n

    def eval_trial(self, m, item, bg, bus):
        with self.tick("trial_eval"):
            return gain(bg, predict(m, item, bus), item)

    # ---------------------------------------------------------------- v3.1 proposal (4-update)
    def proposal(self, i, tr, selection):
        train_graph = BatchGraph(self.bank, tr, self.resources, costs=self.costs)
        select_graph = BatchGraph(self.bank, selection, self.resources, costs=self.costs)
        anchor = self.base_anchor()
        with self.tick("trial_eval"):
            tr_base, sel_base = predict(anchor, tr), predict(anchor, selection)
        trials, cands = [], []
        for kind, parent in [("state", None), ("trace", None)] + [("state", p) for p in self.parents()]:
            m, opt = self.new_trial(kind, i)
            self.train_trial(m, opt, tr, tr_base, train_graph.bus(parent), 4)
            g = self.eval_trial(m, selection, sel_base, select_graph.bus(parent))
            depth = 0 if parent is None else self.bank[parent].depth + 1
            trials.append({"kind": kind, "parent": parent, "depth": depth, "gain": g, "score": g - 0.001 * depth})
            cands.append(Candidate(m, opt, anchor, parent, i))
        return self.admit(i, trials, cands)

    def admit(self, i, trials, cands, extra=None):
        sel = max(range(len(trials)), key=lambda k: trials[k]["score"])
        accepted = trials[sel]["gain"] >= 0.004
        ev = {"event": "proposal", "block": i, "trials": trials, "winner": sel, "accepted": accepted}
        if extra:
            ev.update(extra)
        c = cands[sel]
        if accepted:
            ev.update({"birth_weights": weights_hash(c.model), "birth_adam": c.optimizer.hash()})
        self.events.append(ev)
        return c if accepted else None

    # ---------------------------------------------------------------- lifecycle step
    def step(self, tr, selection_batch, validation_batch):
        i = self.clock
        self.clock += 1
        start = time.process_time()
        self.resources["train_transitions"] += tr[1].shape[0] * STEPS
        with self.tick("online_eval"):
            row = {"block": i, "online_prequential": loss(self.predict(tr, account=True), tr)}
        with self.tick("backbone"):
            self.base_train(tr, 3)
        self.resources["backbone_updates"] += 3
        if self.arm == "MonoReplay":
            if self.replay:
                sample = self.replay[seed("rsl-replay", self.root, i) % len(self.replay)]
                with self.tick("replay"):
                    train(self.base, self.base_opt, sample, F32(0), None, 3)
                self.resources["replay_updates"] += 3
            self.replay = (self.replay + [tr])[-12:]
        born, learning_hash, sb = None, None, None
        if self.lifecycle:
            need_trial = self.live is None and i >= 3 and i % 3 == 0 and row["online_prequential"] > 0.045
            if need_trial or self.bank:
                sb = selection_batch()
                self.resources["selection_transitions"] += sb[1].shape[0] * STEPS
            if self.live is not None:
                c = self.live
                tr_bus = BatchGraph(self.bank, tr, self.resources, costs=self.costs).bus(c.parent)
                with self.tick("live_train"):
                    train(c.model, c.optimizer, tr, predict(c.anchor, tr), tr_bus, 9)
                self.resources["candidate_updates"] += 9
                learning_hash = (c.birth, weights_hash(c.model))
                val = validation_batch()
                self.resources["validation_transitions"] += val[1].shape[0] * STEPS
                val_bus = BatchGraph(self.bank, val, self.resources, costs=self.costs).bus(c.parent)
                with self.tick("certify_eval"):
                    effect = predict(c.model, val, val_bus)
                    anchor_gain = gain(predict(c.anchor, val), effect, val)
                    current_gain = gain(self.base_predict(val), effect, val)
                c.streak = c.streak + 1 if anchor_gain >= 0.012 else 0
                age = i - c.birth
                row["validation"] = {"birth": c.birth, "age": age, "gain_anchor": anchor_gain,
                                     "gain_current": current_gain, "streak": c.streak}
                if self.certify_ok(c, anchor_gain, current_gain):
                    self.certify(c, i, val, effect, val_bus)
                elif age >= 12:
                    self.events.append({"event": "expire", "block": i, "birth": c.birth, "parent": c.parent})
                    self.on_expire(c, i)
                    self.live = None
            elif need_trial:
                self.live = self.proposal(i, tr, sb)
                born = self.live
            if self.bank and sb is not None:
                self.choose_route(sb, row)
        self.after_step(i, tr)
        self.previous = tr
        self.resources["cpu"] += time.process_time() - start
        row["resources"] = dict(self.resources)
        row["costs"] = dict(self.costs)
        return row, born, learning_hash

    def certify_ok(self, c, anchor_gain, current_gain):
        return c.streak >= 3 and current_gain > 0.

    def certify(self, c, i, val, effect, val_bus):
        slot = len(self.bank)
        key = revision_key(c, slot)
        depth = 0 if c.parent is None else self.bank[c.parent].depth + 1
        fp = byte_hash([effect, val_bus] if val_bus is not None else [effect])
        self.bank[key] = Revision(key, c.parent, depth, c.birth, i, c.model.copy(), c.anchor, val, fp, dict(c.meta))
        self.events.append({"event": "certify", "block": i, "birth": c.birth, "depth": depth, "key": key,
                            "kind": c.model.kind, "parent": c.parent, "witness_sha256": fp})
        self.live = None

    def on_expire(self, c, i):
        pass

    def after_step(self, i, tr):
        pass

    def route_keys(self):
        return list(self.bank)[-3:]

    def choose_route(self, sb, row):
        with self.tick("route_eval"):
            background = self.base_predict(sb)
        graph = BatchGraph(self.bank, sb, self.resources, costs=self.costs)
        scores_ = {}
        for k in self.route_keys():
            out = graph.run(k)[0]
            with self.tick("route_eval"):
                scores_[k] = gain(background, out, sb)
        best = max(scores_, key=scores_.get)
        self.route = best if scores_[best] > 0. else None
        row["scope_route"], row["scope_scores"] = self.route, scores_


class RankCore(Core):
    """v3.1 RSL-RANK-DEV004: parented proposals give every trial 12 updates (4 cur, 4 prev, 4 cur)."""

    def __init__(self, root, late=True):
        super().__init__(root, "RSL")
        self.late = late

    def proposal(self, i, tr, selection):
        if not self.bank:
            return super().proposal(i, tr, selection)
        graph = BatchGraph(self.bank, tr, self.resources, costs=self.costs)
        prior = BatchGraph(self.bank, self.previous, self.resources, costs=self.costs)
        val = BatchGraph(self.bank, selection, self.resources, costs=self.costs)
        anchor = self.base_anchor()
        with self.tick("trial_eval"):
            tr_bg, prior_bg, val_bg = (predict(anchor, it) for it in (tr, self.previous, selection))
        trials, cands = [], []
        for kind, parent in [("state", None), ("trace", None)] + [("state", k) for k in self.parents()]:
            m, opt = self.new_trial(kind, i)
            tr_bus, val_bus = graph.bus(parent), val.bus(parent)
            self.train_trial(m, opt, tr, tr_bg, tr_bus, 4)
            early = self.eval_trial(m, selection, val_bg, val_bus)
            self.train_trial(m, opt, self.previous, prior_bg, prior.bus(parent), 4)
            self.train_trial(m, opt, tr, tr_bg, tr_bus, 4)
            late = self.eval_trial(m, selection, val_bg, val_bus)
            depth = 0 if parent is None else self.bank[parent].depth + 1
            trials.append({"kind": kind, "parent": parent, "depth": depth, "gain": late, "early": early,
                           "score": (late if self.late else early) - 0.001 * depth})
            cands.append(Candidate(m, opt, anchor, parent, i))
        return self.admit(i, trials, cands)


def load_core_from_checkpoint(ck, root, arm="RSL", cls=Core):
    """Rebuild a Core (bank, backbone, route) from a v3.1 torch checkpoint dict (via ptload)."""
    core = cls(root, arm) if cls is Core else cls(root)
    core.base = Child(core.base.kind, core.base.initial_seed, {k: v for k, v in ck["backbone"].items()})
    core.base_opt = Adam(core.base, 0.008)
    for r in ck["archive"]:
        m = Child(r["kind"], r["initial_seed"], dict(r["state"]))
        a = Child("state", seed("rsl-base", root), dict(r["anchor"]))
        rev = Revision(r["key"], r["parent"], r["depth"], r["birth"], r["certified"], m, a,
                       tuple(np.asarray(x, F32) for x in r["witness"]), r["witness_sha256"])
        core.bank[r["key"]] = rev
    core.route = ck.get("route")
    core.clock = ck.get("clock", 0)
    return core
