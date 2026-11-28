"""Phase C1/C2 dataset: replay natural LateRank lives; at every parented proposal record cheap internal
utility predictors for each program and a researcher-only long-trial oracle.

Natural life is unchanged (verified by event equality with the plain replay). Oracle continuation for
each program starts from its 12-update trial state, trains 12 blocks x 9 updates on the natural
future train batches against the frozen birth anchor (exactly the live-candidate rule), and records
validation anchor gains and independent-stream anchor gains (36 episodes at the birth block).
The Core never sees oracle quantities.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from core_luk import BatchGraph, Candidate, Core, RankCore
from nn_np import Adam, Child, F32, gain, loss, predict, seed, sensory_grad, clip, train
from world_luk import EPISODES, LIFE, make

HOR = 12


def ridge_r2(Ftr, ytr, wtr, Fte, yte, wte, lam=1e-1):
    sw = np.sqrt(wtr)
    A = Ftr * sw
    Y = ytr * sw
    G = A.T @ A + lam * np.eye(A.shape[1])
    W = np.linalg.solve(G, A.T @ Y)
    pred = Fte @ W
    sse = float((((pred - yte) ** 2) * wte).sum())
    sst = float((((yte - (yte * wte).sum(0) / wte.sum()) ** 2) * wte).sum())
    return 1 - sse / max(sst, 1e-12)


def probe_features(item, bus):
    obs, act, trace = item
    local = np.concatenate((obs[:, :-1], act), -1)
    parts = [local, trace, np.ones((*local.shape[:-1], 1), F32)]
    if bus is not None:
        parts.append(bus)
    F = np.concatenate(parts, -1).astype(np.float64)
    return F.reshape(-1, F.shape[-1])


def resid(item, bg):
    y = (item[0][:, 1:] - bg).astype(np.float64).reshape(-1, 4)
    w = np.repeat((1.0 + 3.0 * (np.abs(item[1][..., 2]) > 0.8)).reshape(-1, 1), 1, 1)
    return y, w


class OracleRank(RankCore):
    def __init__(self, root, fam):
        super().__init__(root, True)
        self.fam = fam
        self.records = []
        self.parent_history = {}     # Core-internal: realized live outcome of each parent's admitted children

    def proposal(self, i, tr, selection):
        if not self.bank:
            return super().proposal(i, tr, selection)
        graph = BatchGraph(self.bank, tr)
        prior = BatchGraph(self.bank, self.previous)
        val = BatchGraph(self.bank, selection)
        anchor = self.base.copy()
        tr_bg, prior_bg, val_bg = (predict(anchor, it) for it in (tr, self.previous, selection))
        ytr, wtr = resid(tr, tr_bg)
        yse, wse = resid(selection, val_bg)
        r2_0 = ridge_r2(probe_features(tr, None), ytr, wtr, probe_features(selection, None), yse, wse)
        trials, cands, rec = [], [], []
        programs = [("state", None), ("trace", None)] + [("state", k) for k in self.parents()]
        for kind, parent in programs:
            t0 = time.process_time()
            m, opt = Child(kind, seed("rsl-candidate", self.root, i)), None
            opt = Adam(m, 0.009)
            tr_bus, val_bus = graph.bus(parent), val.bus(parent)
            r = {"kind": kind, "parent": parent, "depth": 0 if parent is None else self.bank[parent].depth + 1}
            t1 = time.process_time()
            if parent is not None:
                r2_1 = ridge_r2(probe_features(tr, tr_bus), ytr, wtr, probe_features(selection, val_bus), yse, wse)
                r["probe_dR2"] = r2_1 - r2_0
            else:
                r["probe_dR2"] = 0.0
            r["probe_cpu"] = time.process_time() - t1
            # in-sample loss before training
            l0 = loss(tr_bg + predict(m, tr, tr_bus), tr)
            gains = {}
            for u in range(1, 5):
                train(m, opt, tr, tr_bg, tr_bus, 1)
                if u in (1, 2, 4):
                    gains[u] = gain(val_bg, predict(m, selection, val_bus), selection)
            r["train_drop4"] = l0 - loss(tr_bg + predict(m, tr, tr_bus), tr)
            m4 = m.copy(); o4 = opt.copy_for(m4)
            train(m, opt, self.previous, prior_bg, prior.bus(parent), 4)
            gains[8] = gain(val_bg, predict(m, selection, val_bus), selection)
            train(m, opt, tr, tr_bg, tr_bus, 4)
            gains[12] = gain(val_bg, predict(m, selection, val_bus), selection)
            r["gains"] = gains
            r["trial_cpu"] = time.process_time() - t0
            r["history_children"] = self.parent_history.get(parent, [])[:] if parent else []
            self.resources["trial_updates"] += 12
            trials.append({"kind": kind, "parent": parent, "depth": r["depth"], "gain": gains[12], "early": gains[4],
                           "score": gains[12] - 0.001 * r["depth"]})
            cands.append(Candidate(m, opt, anchor, parent, i))
            mc = m.copy()
            r["_m12"], r["_o12"], r["_m4"], r["_o4"] = mc, opt.copy_for(mc), m4, o4
            rec.append(r)
        chosen = self.admit(i, trials, cands)
        # researcher-only oracle continuation (deterministic future batches; no Core side effects)
        t0 = time.process_time()
        indep = make(self.fam, self.root, "independent", i, 36)
        ind_bg = predict(anchor, indep)
        ind_bus_cache = {}
        for r in rec:
            for start in ("12", "4"):
                m, opt = r["_m" + start], r["_o" + start]
                vg, ig, streak, first = [], [], 0, None
                for age in range(1, min(HOR, LIFE - 1 - i) + 1):   # right-censored at end of life
                    b = i + age
                    trb = make(self.fam, self.root, "train", b, 8)
                    train(m, opt, trb, predict(anchor, trb), BatchGraph(self.bank, trb).bus(r["parent"]), 9)
                    vb = make(self.fam, self.root, "validation", b, EPISODES["certification"])
                    g = gain(predict(anchor, vb), predict(m, vb, BatchGraph(self.bank, vb).bus(r["parent"])), vb)
                    streak = streak + 1 if g >= 0.012 else 0
                    if streak >= 3 and first is None:
                        first = age
                    vg.append(g)
                    if r["parent"] not in ind_bus_cache:
                        ind_bus_cache[r["parent"]] = BatchGraph(self.bank, indep).bus(r["parent"])
                    ig.append(gain(ind_bg, predict(m, indep, ind_bus_cache[r["parent"]]), indep))
                r["oracle" + start] = {"val": vg, "indep": ig, "first_streak": first, "U": float(np.mean(ig)) if ig else 0.0,
                                       "ages": len(ig)}
            for k in ("_m12", "_o12", "_m4", "_o4"):
                del r[k]
        oracle_cpu = time.process_time() - t0
        self.records.append({"block": i, "programs": rec, "winner": self.events[-1]["winner"],
                             "accepted": self.events[-1]["accepted"], "oracle_cpu": oracle_cpu, "bank_size": len(self.bank)})
        return chosen

    def certify(self, c, i, val, effect, val_bus):
        if c.parent:
            self.parent_history.setdefault(c.parent, []).append({"block": i, "outcome": "certified", "age": i - c.birth})
        return super().certify(c, i, val, effect, val_bus)

    def on_expire(self, c, i):
        if c.parent:
            self.parent_history.setdefault(c.parent, []).append({"block": i, "outcome": "expired", "age": i - c.birth})


def life(job):
    fam, root, ref_events = job
    core = OracleRank(root, fam)
    for b in range(LIFE):
        @lru_cache(maxsize=None)
        def item(s):
            return make(fam, root, s, b, EPISODES["certification" if s == "validation" else s])
        core.step(item("train"), lambda: item("selection"), lambda: item("validation"))
    ev = [(e["event"], e["block"], e.get("accepted"), e.get("depth")) for e in core.events]
    return {"family": fam, "root": root, "records": core.records, "events_match_plain_replay": ev == ref_events,
            "certified": [(e["block"], e["depth"]) for e in core.events if e["event"] == "certify"]}


def plain_events(fam, root):
    from core_luk import RankCore
    core = RankCore(root, True)
    for b in range(LIFE):
        @lru_cache(maxsize=None)
        def item(s):
            return make(fam, root, s, b, EPISODES["certification" if s == "validation" else s])
        core.step(item("train"), lambda: item("selection"), lambda: item("validation"))
    return [(e["event"], e["block"], e.get("accepted"), e.get("depth")) for e in core.events]


def job(args):
    fam, root = args
    return life((fam, root, plain_events(fam, root)))


if __name__ == "__main__":
    roots = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(102701, 102709))
    fams = sys.argv[3].split(",") if len(sys.argv) > 3 else ["SFK_delay_dev", "SFK_integrator_dev"]
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(job, [(f, r) for f in fams for r in roots]))
    json.dump(out, open(sys.argv[1], "w"))
