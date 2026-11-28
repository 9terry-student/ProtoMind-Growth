"""v3.2 candidate mechanisms, each added alone on top of the v3.1 LateRank lifecycle.

SHCore (Phase C3, H32-EfficientSelection)
    Parented proposals: every program gets 4 updates on the current batch; the no-parent state program
    plus the top-m other programs by 4-update selection gain survive and get +4 (previous batch) +4
    (current) updates; the winner is chosen among survivors by the 12-update score (LateRank rule),
    admission 0.004 unchanged.  Cost 4n + 8(m+1) instead of 12n trial updates.

LearnUseCore (Phase D/F, H32-SeparateValidation, H32-CrossContext)
    A certified Revision may be granted a *learning-use* permission that is separate from its
    predictive route: its exposed state is fed into the backbone's 12 bus channels.  Permission is
    decided by Core-internal prequential evidence only: a shadow backbone (copy + Adam copy) whose
    bus columns are zero-initialized (function-preserving at the start) receives the Revision's
    state and is trained on the same batches as the main backbone for W blocks; each new train batch
    is scored by both *before* training on it.  Adopt iff mean paired prequential improvement >= delta
    and >= 2/3 of blocks favourable; otherwise the permission is refused (the Revision's predictive
    status is untouched).  Re-tests are periodic so a granted permission can be replaced or revoked
    (revocation: shadow with the bus disconnected, same rule).  Anchors are frozen backbone copies
    together with the bus source they were trained with.
"""
from __future__ import annotations

import numpy as np

from core_luk import BatchGraph, Candidate, RankCore
from nn_np import Adam, F32, loss, predict, train

LU_W = 6
LU_DELTA = 0.002
LU_PERIOD = 18


class AnchorView:
    """Frozen backbone + the exact bus source it used (a Revision key or None)."""

    def __init__(self, child, bank, key):
        self.child, self.bank, self.key = child, bank, key
        self.kind = child.kind

    def forward(self, item, bus=None, need_cache=False):
        b = None if self.key is None else BatchGraph(self.bank, item).bus(self.key)
        return self.child.forward(item, b, need_cache)

    def copy(self):
        return AnchorView(self.child.copy(), self.bank, self.key)

    def nparams(self):
        return self.child.nparams()

    @property
    def p(self):
        return self.child.p


class SHCore(RankCore):
    def __init__(self, root, m=1):
        super().__init__(root, True)
        self.m = m

    def proposal(self, i, tr, selection):
        if not self.bank:
            return super().proposal(i, tr, selection)
        graph = BatchGraph(self.bank, tr, self.resources, costs=self.costs)
        prior = BatchGraph(self.bank, self.previous, self.resources, costs=self.costs)
        val = BatchGraph(self.bank, selection, self.resources, costs=self.costs)
        anchor = self.base_anchor()
        with self.tick("trial_eval"):
            tr_bg, prior_bg, val_bg = (predict(anchor, it) for it in (tr, self.previous, selection))
        progs = [("state", None), ("trace", None)] + [("state", k) for k in self.parents()]
        stage = []
        for kind, parent in progs:
            m, opt = self.new_trial(kind, i)
            self.train_trial(m, opt, tr, tr_bg, graph.bus(parent), 4)
            early = self.eval_trial(m, selection, val_bg, val.bus(parent))
            stage.append([kind, parent, m, opt, early])
        others = sorted(range(1, len(stage)), key=lambda k: stage[k][4], reverse=True)[: self.m]
        survivors = [0] + others
        trials, cands = [], []
        for k, (kind, parent, m, opt, early) in enumerate(stage):
            depth = 0 if parent is None else self.bank[parent].depth + 1
            if k in survivors:
                self.train_trial(m, opt, self.previous, prior_bg, prior.bus(parent), 4)
                self.train_trial(m, opt, tr, tr_bg, graph.bus(parent), 4)
                late = self.eval_trial(m, selection, val_bg, val.bus(parent))
                score = late - 0.001 * depth
            else:
                late, score = None, -np.inf
            trials.append({"kind": kind, "parent": parent, "depth": depth, "gain": late if late is not None else -np.inf,
                           "early": early, "score": score, "survived": k in survivors})
            cands.append(Candidate(m, opt, anchor, parent, i))
        return self.admit(i, trials, cands, {"policy": f"SH_{self.m}"})


class LearnUseCore(RankCore):
    def __init__(self, root, w=LU_W, delta=LU_DELTA, period=LU_PERIOD):
        super().__init__(root, True)
        self.costs["learnuse_shadow"] = 0.
        self.costs["learnuse_bus"] = 0.
        self.learn_key = None           # Revision whose state feeds the backbone bus
        self.tested = set()
        self.shadow = None              # dict(model, opt, key, diffs, start)
        self.w, self.delta, self.period = w, delta, period
        self.resources["shadow_updates"] = 0
        self.lu_events = []

    # ---- backbone with optional knowledge bus
    def _bus(self, key, item):
        if key is None:
            return None
        with self.tick("learnuse_bus"):
            return BatchGraph(self.bank, item).bus(key)

    def base_predict(self, item):
        return predict(self.base, item, self._bus(self.learn_key, item))

    def base_train(self, item, n):
        train(self.base, self.base_opt, item, F32(0), self._bus(self.learn_key, item), n)

    def base_anchor(self):
        return AnchorView(self.base.copy(), self.bank, self.learn_key)

    # ---- learning-use permission test
    def _start_shadow(self, key, i):
        m = self.base.copy()
        opt = self.base_opt.copy_for(m)
        for name in ("cell.weight_ih_l0",):
            m.p[name][:, 7:19] = 0.0              # function-preserving: new input channels start at zero
            opt.m[name][:, 7:19] = 0.0
            opt.v[name][:, 7:19] = 0.0
        self.shadow = {"model": m, "opt": opt, "key": key, "diffs": [], "start": i}

    def after_step(self, i, tr):
        pass

    def step(self, tr, selection_batch, validation_batch):
        i = self.clock
        sh = self.shadow
        if sh is not None:
            # paired prequential score on the new batch, before either learner trains on it
            with self.tick("learnuse_shadow"):
                main_l = loss(self.base_predict(tr), tr)
                sh_l = loss(predict(sh["model"], tr, self._bus(sh["key"], tr)), tr)
                sh["diffs"].append(main_l - sh_l)
                train(sh["model"], sh["opt"], tr, F32(0), self._bus(sh["key"], tr), 3)
            self.resources["shadow_updates"] += 3
        row, born, lh = super().step(tr, selection_batch, validation_batch)
        if sh is not None and len(sh["diffs"]) >= self.w:
            d = np.array(sh["diffs"])
            adopt = d.mean() >= self.delta and (d > 0).mean() >= 2 / 3
            ev = {"event": "learnuse_test", "block": i, "key": sh["key"], "previous": self.learn_key,
                  "mean_diff": float(d.mean()), "favourable": float((d > 0).mean()), "adopt": bool(adopt)}
            if adopt:
                self.base, self.base_opt, self.learn_key = sh["model"], sh["opt"], sh["key"]
                self.base_opt.model = self.base
            self.lu_events.append(ev)
            self.events.append(ev)
            self.shadow = None
        elif sh is None and self.bank:
            newest = list(self.bank)[-1]
            if newest not in self.tested and newest != self.learn_key:
                self.tested.add(newest)
                self._start_shadow(newest, i)
            elif self.learn_key is not None and i % self.period == 0:
                self._start_shadow(None, i)       # revocation test: disconnect the bus
        row["learn_key"] = self.learn_key
        return row, born, lh


class ProbeGateCore(RankCore):
    _probe_ctx = None
    """Phase C3: zero-update conditional probe gates parent programs before any trial update.

    For each candidate parent, a weighted ridge regression of the current anchor residual on
    [local, trace, 1] + parent state is fit on the current train batch and scored on the selection
    batch; parents whose R2 gain over [local, trace, 1] is <= 0 are not trialled.  Surviving programs
    follow the unchanged LateRank 12-update rule.  Probe CPU is charged to the Core ('probe')."""

    def __init__(self, root):
        super().__init__(root, True)
        self.costs["probe"] = 0.

    def parents(self):
        base = super().parents()
        if not base or self._probe_ctx is None:
            return base
        tr, selection, anchor = self._probe_ctx
        from oracle_luk import probe_features, resid, ridge_r2
        with self.tick("probe"):
            tr_bg, se_bg = predict(anchor, tr), predict(anchor, selection)
            ytr, wtr = resid(tr, tr_bg)
            yse, wse = resid(selection, se_bg)
            r0 = ridge_r2(probe_features(tr, None), ytr, wtr, probe_features(selection, None), yse, wse)
        keep, scores_ = [], {}
        for k in base:
            gtr, gse = BatchGraph(self.bank, tr, self.resources, costs=self.costs), BatchGraph(self.bank, selection, self.resources, costs=self.costs)
            btr, bse = gtr.bus(k), gse.bus(k)
            with self.tick("probe"):
                d = ridge_r2(probe_features(tr, btr), ytr, wtr, probe_features(selection, bse), yse, wse) - r0
            scores_[k[:16]] = d
            if d > 0:
                keep.append(k)
        self._probe_log = scores_
        return keep

    def proposal(self, i, tr, selection):
        self._probe_ctx = (tr, selection, self.base_anchor()) if self.bank else None
        self._probe_log = {}
        c = super().proposal(i, tr, selection)
        if self.events and self.events[-1].get("event") == "proposal":
            self.events[-1]["probe"] = self._probe_log
        self._probe_ctx = None
        return c


class ProbeChooseCore(RankCore):
    """Exploratory addendum (post hoc from LUK-UTILITY-C001/C002 DEV): when parents are available, the
    zero-update conditional probe *chooses* the program; only the chosen program receives the
    LateRank 12-update trial (4 current, 4 previous, 4 current) and admission uses its 12-update
    selection gain >= 0.004.  Parents with probe gain <= 0 lose to the no-parent state program."""

    def __init__(self, root):
        super().__init__(root, True)
        self.costs["probe"] = 0.

    def proposal(self, i, tr, selection):
        if not self.bank:
            return super().proposal(i, tr, selection)
        from oracle_luk import probe_features, resid, ridge_r2
        anchor = self.base_anchor()
        graph = BatchGraph(self.bank, tr, self.resources, costs=self.costs)
        prior = BatchGraph(self.bank, self.previous, self.resources, costs=self.costs)
        val = BatchGraph(self.bank, selection, self.resources, costs=self.costs)
        with self.tick("trial_eval"):
            tr_bg, prior_bg, val_bg = (predict(anchor, it) for it in (tr, self.previous, selection))
        with self.tick("probe"):
            ytr, wtr = resid(tr, tr_bg)
            yse, wse = resid(selection, val_bg)
            r0 = ridge_r2(probe_features(tr, None), ytr, wtr, probe_features(selection, None), yse, wse)
        probe = {}
        for k in self.parents():
            btr, bse = graph.bus(k), val.bus(k)
            with self.tick("probe"):
                probe[k] = ridge_r2(probe_features(tr, btr), ytr, wtr, probe_features(selection, bse), yse, wse) - r0
        best = max(probe, key=probe.get) if probe else None
        parent = best if best is not None and probe[best] > 0 else None
        m, opt = self.new_trial("state", i)
        self.train_trial(m, opt, tr, tr_bg, graph.bus(parent), 4)
        self.train_trial(m, opt, self.previous, prior_bg, prior.bus(parent), 4)
        self.train_trial(m, opt, tr, tr_bg, graph.bus(parent), 4)
        late = self.eval_trial(m, selection, val_bg, val.bus(parent))
        depth = 0 if parent is None else self.bank[parent].depth + 1
        trials = [{"kind": "state", "parent": parent, "depth": depth, "gain": late, "score": late - 0.001 * depth}]
        return self.admit(i, trials, [Candidate(m, opt, anchor, parent, i)],
                          {"policy": "ProbeChoose", "probe": {k[:16]: v for k, v in probe.items()}})
