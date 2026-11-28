"""v3.2 lifetime runner: same anonymous open-loop schedule, streams and phase timing as v3.1 on new
registered DEV roots. Every arm sees identical train batches; Core-only CPU and new exposure are
accumulated from block 0; researcher heldout and revision summaries are timed separately."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import median

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from core_luk import BatchGraph, Core, RankCore
from cost_luk import Fate
from nn_np import gain, predict, scores
from policies_luk import LearnUseCore, ProbeChooseCore, ProbeGateCore, SHCore
from world_luk import EPISODES, LIFE, PHASE, READ, byte_hash, counterfactual, make

CONTRACT = json.load(open(__file__.rsplit("/", 2)[0] + "/OMEGA_V32_LUK_DEV_CONTRACT.json"))
SEALED = CONTRACT["roots"]["sealed_never_run"] + [CONTRACT["roots"]["reserved_confirmation_not_run"]]


def check_root(root):
    if any(lo <= root <= hi for lo, hi in SEALED):
        raise ValueError(f"sealed/reserved root {root}")
    for k in ("calibration", "exploration", "replication", "null", "new_context"):
        lo, hi = CONTRACT["roots"][k]
        if lo <= root <= hi:
            return k
    if 102101 <= root <= 102799:
        return "v31_dev"
    raise ValueError(f"unregistered root {root}")


class FRank(Fate, RankCore):
    def __init__(self, root):
        RankCore.__init__(self, root, True)
        self.init_fate()


class FSH(Fate, SHCore):
    def __init__(self, root, m):
        SHCore.__init__(self, root, m)
        self.init_fate()


class FLU(Fate, LearnUseCore):
    def __init__(self, root):
        LearnUseCore.__init__(self, root)
        self.init_fate()


class FPG(Fate, ProbeGateCore):
    def __init__(self, root):
        ProbeGateCore.__init__(self, root)
        self.init_fate()


class FPC(Fate, ProbeChooseCore):
    def __init__(self, root):
        ProbeChooseCore.__init__(self, root)
        self.init_fate()


class FCore(Fate, Core):
    def __init__(self, root, arm):
        Core.__init__(self, root, arm)
        self.init_fate()


class FW32X(Fate, Core):
    """Experience-matched Window32: also trains on the selection-stream batch every block (2x exposure)."""
    def __init__(self, root):
        Core.__init__(self, root, "Window32")
        self.arm_label = "Window32Exp"
        self.init_fate()
        self._sel = None

    def step(self, tr, selection_batch, validation_batch):
        row = super().step(tr, selection_batch, validation_batch)
        sb = selection_batch()
        self.resources["selection_transitions"] += sb[1].shape[0] * 48
        import time as _t
        t = _t.process_time()
        with self.tick("replay"):
            self.base_train(sb, 3)
        self.resources["replay_updates"] += 3
        self.resources["cpu"] += _t.process_time() - t
        return row


def build(arm, root):
    if arm == "LateRank":
        return FRank(root)
    if arm.startswith("SH_"):
        return FSH(root, int(arm[3:]))
    if arm == "LearnUse":
        return FLU(root)
    if arm == "ProbeGate":
        return FPG(root)
    if arm == "ProbeChoose":
        return FPC(root)
    if arm == "Window32Exp":
        return FW32X(root)
    return FCore(root, arm)


def revision_summary(core, fam, root):
    rows = []
    for r in core.bank.values():
        bt = make(fam, root, "independent", r.birth, 36)
        out = BatchGraph(core.bank, bt).run(r.key)[0]
        rows.append({"key": r.key[:16], "parent": r.parent[:16] if r.parent else None, "depth": r.depth, "birth": r.birth,
                     "certified": r.certified, "kind": r.model.kind,
                     "independent_anchor_gain": gain(predict(r.anchor, bt), out, bt)})
    return rows


def life(job):
    fam, root, arm, schedule = job
    stage = check_root(root)
    core = build(arm, root)
    curve, ev_cpu, hashes, inter = [], 0., [], []
    for b in range(LIFE):
        @lru_cache(maxsize=None)
        def item(s):
            return make(fam, root, s, b, EPISODES["certification" if s == "validation" else s])
        tr, ho = item("train"), item("heldout")
        hashes.append(byte_hash(tr[:2]))
        t = time.process_time()
        sc = scores(core.predict(ho), ho[0])
        ev_cpu += time.process_time() - t
        row, born, _ = core.step(tr, lambda: item("selection"), lambda: item("validation"))
        res = row["resources"]
        curve.append({"nll": sc["nll"], "online": row["online_prequential"], "cpu": res["cpu"],
                      "exposure": res["train_transitions"] + res["selection_transitions"] + res["validation_transitions"],
                      "updates": res["backbone_updates"] + res["replay_updates"] + res["trial_updates"] + res["candidate_updates"] + res.get("shadow_updates", 0),
                      "route": row.get("scope_route") is not None, "learn_key": row.get("learn_key") is not None})
        if b % PHASE == PHASE - 1:
            t = time.process_time()
            lo, hi, actual = counterfactual(fam, root, b)
            delta = (core.predict(hi) - core.predict(lo))[:, READ[0]]
            inter.append({"block": b, "effect_mse": float(np.square(delta - actual, dtype=np.float64).mean())})
            ev_cpu += time.process_time() - t
    t = time.process_time()
    revs = revision_summary(core, fam, root) if core.bank else []
    ev_cpu += time.process_time() - t
    r = core.resources
    return {"family": fam, "root": root, "stage": stage, "arm": arm, "curve": curve, "training_hashes": hashes,
            "events": [{k: v for k, v in e.items() if k != "trials"} | ({"trials": [{kk: vv for kk, vv in t.items() if kk in ("kind", "depth", "gain", "early", "survived")} | {"parent": (t["parent"] or "")[:16]} for t in e["trials"]]} if "trials" in e else {}) for e in core.events],
            "revisions": revs, "resources": r, "costs": core.costs, "fate": core.fate, "evaluator_cpu": ev_cpu,
            "intervention": inter, "mean_nll": float(np.mean([c["nll"] for c in curve])),
            "bank_params": sum(rv.model.nparams() for rv in core.bank.values()), "backbone_params": core.base.nparams()}


def main(out, roots, fams, arms, workers=2):
    jobs = [(f, r, a, None) for f in fams for r in roots for a in arms]
    t = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(life, jobs, chunksize=1))
    json.dump({"jobs": len(jobs), "wall": time.time() - t, "results": res}, open(out, "w"))


if __name__ == "__main__":
    lo, hi = map(int, sys.argv[2].split("-"))
    main(sys.argv[1], list(range(lo, hi + 1)), sys.argv[3].split(","), sys.argv[4].split(","))
