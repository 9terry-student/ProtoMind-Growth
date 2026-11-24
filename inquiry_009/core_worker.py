"""Isolated Core worker for H-B-INQUIRY-009 (9 arms on identical physical action budget).

Arms:
  - HARD-008:  008 hard-commit + legacy_008 gate
  - HARD-GATE: Hard-commit + anytime-valid E-process gate
  - SOFT-PRED: Soft provisional model-average for predictions ONLY; actions & gate identical to HARD-008
  - SOFT-ACT:  Soft provisional model-average for predictions AND active selection; legacy_008 gate
  - SOFT-GATE: Soft provisional model-average (predictions & active) + anytime-valid E-process gate
  - RAND-SOFT: Random undirected proposals + soft provisional model-average + E-process gate
  - TREE-A:    Single adaptive decision tree (raw sensors only)
  - TREE-ENS:  5-tree subsampled adaptive tree ensemble (raw sensors only)
  - FIX-BIG-A: Strong fixed subset grammar (order <= 3 + FULL_CELL, 43 masks) + exact VoI_1
"""
import json
from pathlib import Path
from random import Random
import sys
import time

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from learner_007 import FactoredActuation, StructuralSubsetLearner
    from representation_008 import AdaptiveTreeBaseline
    from models import AdaptiveTreeEnsemble, ProvisionalGrowthLearner, byte_footprint_for_any_learner
else:
    from inquiry_007.learner import FactoredActuation, StructuralSubsetLearner
    from inquiry_008.representation import AdaptiveTreeBaseline
    from inquiry_009.models import AdaptiveTreeEnsemble, ProvisionalGrowthLearner, byte_footprint_for_any_learner

ONLINE_ARMS = (
    "HARD-008",
    "HARD-GATE",
    "SOFT-PRED",
    "SOFT-ACT",
    "SOFT-GATE",
    "RAND-SOFT",
    "TREE-A",
    "TREE-ENS",
    "FIX-BIG-A",
)


def bits_of(idx, k):
    return [(idx >> (k - 1 - j)) & 1 for j in range(k)]


def idx_of(bits):
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


class Worker:
    def __init__(self, arm, n_sensors, n_actions, max_actions, warmup_probes, contract):
        if arm not in ONLINE_ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.arm = arm
        self.k = int(n_sensors)
        self.n_actions = int(n_actions)
        self.n_ctx = 1 << self.k
        self.max_actions = int(max_actions)
        self.warmup_probes = int(warmup_probes)
        self.contract = contract

        self.actuation = FactoredActuation(self.k)
        self.sealed_blocked_known = set()
        self.rng = Random(934099)

        if arm == "FIX-BIG-A":
            self.learner = StructuralSubsetLearner(self.k, self.n_actions, contract["fix_big_learner"])
        elif arm == "TREE-A":
            self.learner = AdaptiveTreeBaseline(self.k, self.n_actions, contract["tree_baseline"])
        elif arm == "TREE-ENS":
            self.learner = AdaptiveTreeEnsemble(self.k, self.n_actions, contract["tree_ensemble"])
        elif arm == "HARD-008":
            self.learner = ProvisionalGrowthLearner(
                self.k, self.n_actions, contract["growth"],
                use_soft_pred=False, use_soft_act=False, gate_mode="legacy_008", random_proposals=False,
            )
        elif arm == "HARD-GATE":
            self.learner = ProvisionalGrowthLearner(
                self.k, self.n_actions, contract["growth"],
                use_soft_pred=False, use_soft_act=False, gate_mode="e_process", random_proposals=False,
            )
        elif arm == "SOFT-PRED":
            self.learner = ProvisionalGrowthLearner(
                self.k, self.n_actions, contract["growth"],
                use_soft_pred=True, use_soft_act=False, gate_mode="legacy_008", random_proposals=False,
            )
        elif arm == "SOFT-ACT":
            self.learner = ProvisionalGrowthLearner(
                self.k, self.n_actions, contract["growth"],
                use_soft_pred=True, use_soft_act=True, gate_mode="legacy_008", random_proposals=False,
            )
        elif arm == "SOFT-GATE":
            self.learner = ProvisionalGrowthLearner(
                self.k, self.n_actions, contract["growth"],
                use_soft_pred=True, use_soft_act=True, gate_mode="e_process", random_proposals=False,
            )
        elif arm == "RAND-SOFT":
            self.learner = ProvisionalGrowthLearner(
                self.k, self.n_actions, contract["growth"],
                use_soft_pred=True, use_soft_act=True, gate_mode="e_process", random_proposals=True,
            )

        self.slot_index = 0
        self.used_actions = 0
        self.pending = None

    @property
    def remaining_actions(self):
        return self.max_actions - self.used_actions

    def _warmup_commands(self, step):
        cmd = [0] * self.k
        idx = step % (self.k + 1)
        if idx < self.k:
            cmd[idx] = 1
        return cmd

    def _effective_reach_and_costs(self):
        reach, costs = self.actuation.reach_and_cost_vectors()
        if self.sealed_blocked_known:
            reach = reach.copy()
            for c in self.sealed_blocked_known:
                reach[c] = 0.0
        return reach, costs

    def intent(self):
        idx = self.slot_index
        if self.remaining_actions < 2:
            self.pending = {"done": True, "index": idx}
            return {
                "index": idx, "done": True, "commands": None, "probe": None,
                "target_idx": None, "origin": "BUDGET_EXHAUSTED",
            }

        if idx < self.warmup_probes:
            cmd = self._warmup_commands(idx)
            cost = 2 + sum(cmd)
            if cost > self.remaining_actions:
                cmd = [0] * self.k
                cost = 2
            probe = idx % self.n_actions
            self.pending = {
                "done": False, "index": idx, "phase": "WARMUP",
                "commands": cmd, "probe": probe, "target_idx": None, "cost": cost, "origin": "WARMUP",
            }
            return {
                "index": idx, "done": False, "commands": cmd, "probe": probe,
                "target_idx": None, "origin": "WARMUP",
            }

        reach, costs = self._effective_reach_and_costs()
        affordable = (costs <= self.remaining_actions) & (reach >= 0.08)
        if not np.any(affordable):
            affordable = (costs <= self.remaining_actions) & (reach > 0.0)
            if not np.any(affordable):
                affordable = costs <= self.remaining_actions

        if self.arm == "FIX-BIG-A":
            voi = self.learner.expected_voi_grid()
            scores = np.where(affordable[:, None], (reach[:, None] * voi) / costs[:, None], -1.0)
        else:
            vgrid = self.learner.active_variance_grid()
            scores = np.where(affordable[:, None], (reach[:, None] * vgrid) / costs[:, None], -1.0)

        c_best, a_best = divmod(int(np.argmax(scores)), self.n_actions)
        target_idx, probe = int(c_best), int(a_best)
        cmd = self.actuation.commands_for_context(target_idx)
        cost = 2 + sum(cmd)
        if cost > self.remaining_actions:
            cmd = [0] * self.k
            target_idx = 0
            cost = 2

        self.pending = {
            "done": False, "index": idx, "phase": "ACTIVE",
            "commands": cmd, "probe": probe, "target_idx": target_idx, "cost": cost, "origin": self.arm,
        }
        return {
            "index": idx, "done": False, "commands": cmd, "probe": probe,
            "target_idx": target_idx, "target_context": bits_of(target_idx, self.k), "origin": self.arm,
        }

    def prepare_probe(self, events, context, sealed_blocked):
        p = self.pending
        self.actuation.observe_events(events)
        c_real = idx_of(context)
        action = p["probe"]
        p_pred = self.learner.predict_cell(c_real, action)
        p_cons = (
            float(self.learner.predict_consolidated_action(action)[c_real])
            if isinstance(self.learner, ProvisionalGrowthLearner)
            else p_pred
        )
        was_unseen = int(self.learner.cell_visits[c_real, action]) == 0
        p["realized_idx"] = c_real
        p["sealed_blocked"] = bool(sealed_blocked)
        if sealed_blocked:
            self.sealed_blocked_known.add(c_real)
            p["actual_cost"] = p["cost"] - 1
        else:
            p["actual_cost"] = p["cost"]
        return {
            "context": list(context),
            "realized_idx": c_real,
            "action": action,
            "predicted_prob": p_pred,
            "consolidated_prob": p_cons,
            "was_unseen": was_unseen,
            "sealed_blocked": bool(sealed_blocked),
            "target_hit": (p["target_idx"] is not None and p["target_idx"] == c_real),
        }

    def observe(self, outcome):
        p = self.pending
        self.pending = None
        self.used_actions += p["actual_cost"]
        self.slot_index += 1
        if p["sealed_blocked"] or outcome is None:
            return {
                "used_actions": self.used_actions,
                "remaining_actions": self.remaining_actions,
                "sealed_blocked": True,
                "consolidated": None,
            }
        c_real = p["realized_idx"]
        action = p["probe"]
        if isinstance(self.learner, ProvisionalGrowthLearner):
            info = self.learner.observe(c_real, action, outcome, step=self.slot_index - 1)
            consolidated = info.get("consolidated")
        else:
            self.learner.observe(c_real, action, outcome)
            consolidated = None
        return {
            "used_actions": self.used_actions,
            "remaining_actions": self.remaining_actions,
            "sealed_blocked": False,
            "consolidated": consolidated,
        }

    def _storage_with_bytes(self):
        st = self.learner.storage()
        if "total_serialized_bytes" not in st:
            st = {**st, **byte_footprint_for_any_learner(self.learner)}
        return st

    def readout(self):
        out = {
            "used_actions": self.used_actions,
            "total_observations": self.learner.total_observations,
            "forecasts": self.learner.predict_grid(),
            "storage": self._storage_with_bytes(),
        }
        if isinstance(self.learner, ProvisionalGrowthLearner):
            out["consolidated_forecasts"] = self.learner.predict_consolidated_grid()
            out["soft_forecasts"] = self.learner.predict_soft_grid()
        return out

    def summary(self):
        out = {
            "used_actions": self.used_actions,
            "remaining_actions": self.remaining_actions,
            "storage": self._storage_with_bytes(),
            "sealed_blocked_discovered": sorted(self.sealed_blocked_known),
        }
        if isinstance(self.learner, ProvisionalGrowthLearner):
            out["growth_export"] = self.learner.export_state()
        return out


def main():
    t0 = time.process_time()
    worker = None
    for line in sys.stdin:
        msg = json.loads(line)
        op = msg["op"]
        if op == "init":
            worker = Worker(
                arm=msg["arm"],
                n_sensors=msg["n_sensors"],
                n_actions=msg["n_actions"],
                max_actions=msg["max_actions"],
                warmup_probes=msg["warmup_probes"],
                contract=msg["contract"],
            )
            out = worker._storage_with_bytes()
        elif op == "intent":
            out = worker.intent()
        elif op == "prepare_probe":
            out = worker.prepare_probe(msg["events"], msg["context"], msg["sealed_blocked"])
        elif op == "observe":
            out = worker.observe(msg["outcome"])
        elif op == "readout":
            out = worker.readout()
        elif op == "summary":
            out = worker.summary()
        elif op == "finish":
            out = {"cpu_seconds": time.process_time() - t0}
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
            break
        else:
            raise ValueError(f"unknown op: {op}")
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
