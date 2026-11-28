"""Phase E1: decomposition of actual lifetime CPU, gradient updates and new exposure for v3.1
LateRank / RSL lifetimes (NumPy replay of the same roots and streams) and strong baselines.

Update counts are platform-invariant; CPU seconds are NumPy-platform process time per category.
Researcher heldout evaluation is timed separately (`evaluator`) and never charged to the Core.
Fate attribution: trial updates of non-selected programs and live updates of expired candidates
are 'failed' cost.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from core_luk import Core, RankCore
from nn_np import scores
from world_luk import EPISODES, LIFE, STEPS, make


class Fate:
    """Mixin: attribute updates to the eventual fate of each program/candidate."""

    def init_fate(self):
        self.fate = {"trial_updates_selected": 0, "trial_updates_rejected": 0, "trial_updates_unadmitted": 0,
                     "live_updates_certified": 0, "live_updates_expired": 0, "live_updates_open": 0,
                     "proposals": 0, "parented_proposals": 0, "admitted": 0, "certified": 0, "expired": 0}
        self._live_upd = 0

    def admit(self, i, trials, cands, extra=None):
        c = super().admit(i, trials, cands, extra)
        n = self.resources["trial_updates"] - self._trial_mark
        per = n / max(len(trials), 1)
        self.fate["proposals"] += 1
        self.fate["parented_proposals"] += int(len(trials) > 2)
        if c is not None:
            self.fate["admitted"] += 1
            self.fate["trial_updates_selected"] += per
            self.fate["trial_updates_rejected"] += n - per
        else:
            self.fate["trial_updates_unadmitted"] += n
        return c

    def proposal(self, i, tr, selection):
        self._trial_mark = self.resources["trial_updates"]
        return super().proposal(i, tr, selection)

    def certify(self, c, i, val, effect, val_bus):
        self.fate["certified"] += 1
        self.fate["live_updates_certified"] += 9 * (i - c.birth)
        return super().certify(c, i, val, effect, val_bus)

    def on_expire(self, c, i):
        self.fate["expired"] += 1
        self.fate["live_updates_expired"] += 9 * (i - c.birth)


class FateRank(Fate, RankCore):
    def __init__(self, root, late=True):
        RankCore.__init__(self, root, late)
        self.init_fate()


class FateCore(Fate, Core):
    def __init__(self, root, arm):
        Core.__init__(self, root, arm)
        self.init_fate()


def life(job):
    fam, root, arm = job
    core = FateRank(root, True) if arm == "LateRank" else FateCore(root, arm)
    ev_cpu = 0.
    curve = []
    for b in range(LIFE):
        @lru_cache(maxsize=None)
        def item(s):
            return make(fam, root, s, b, EPISODES["certification" if s == "validation" else s])
        tr, ho = item("train"), item("heldout")
        t = time.process_time()
        nll = scores(core.predict(ho), ho[0])["nll"]
        ev_cpu += time.process_time() - t
        row, born, _ = core.step(tr, lambda: item("selection"), lambda: item("validation"))
        curve.append({"nll": nll, "cpu": row["resources"]["cpu"],
                      "exposure": row["resources"]["train_transitions"] + row["resources"]["selection_transitions"]
                      + row["resources"]["validation_transitions"]})
    if core.live is not None and hasattr(core, "fate"):
        core.fate["live_updates_open"] += 9 * (core.clock - 1 - core.live.birth)
    r = core.resources
    upd = {"backbone": r["backbone_updates"], "replay": r["replay_updates"], "trial": r["trial_updates"],
           "live_candidate": r["candidate_updates"]}
    return {"family": fam, "root": root, "arm": arm, "costs_cpu": core.costs, "process_cpu": r["cpu"],
            "evaluator_cpu": ev_cpu, "updates": upd, "fate": getattr(core, "fate", None),
            "exposure": {"train": r["train_transitions"], "selection": r["selection_transitions"],
                         "validation": r["validation_transitions"]},
            "revision_calls": r["revision_calls"], "revision_steps": r["revision_steps"],
            "params_backbone": core.base.nparams(),
            "bank_params": sum(rv.model.nparams() + rv.anchor.nparams() for rv in core.bank.values()),
            "mean_nll": sum(c["nll"] for c in curve) / len(curve), "curve": curve,
            "certified": [(e["block"], e["depth"]) for e in core.events if e["event"] == "certify"]}


if __name__ == "__main__":
    fams = ("SFK_delay_dev", "SFK_integrator_dev")
    arms = ("LateRank", "NoComposition", "WarmGRU", "Window32", "MonoReplay", "WideTrace")
    jobs = [(f, r, a) for f in fams for r in range(102701, 102709) for a in arms]
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(life, jobs))
    json.dump(out, open(sys.argv[1], "w"))
