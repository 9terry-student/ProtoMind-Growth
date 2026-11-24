"""Isolated Core worker for H-B-INQUIRY-008: Cold-Start Representation Formation & Controls.

Supports all 7 online arms on identical physical action budget (NO early stopping):
  - FIX-A:     Fixed low-order subset grammar (order <= 2, 22 masks) + exact VoI_1 active learning
  - FIX-BIG-A: Fixed larger subset grammar (order <= 3 + FULL, 43 masks) + exact VoI_1 active learning
  - TREE-A:    Strong standard adaptive decision tree (raw sensors only) + active variance exploration
  - GROW-A:    Cold-start counterexample-driven growth (SPLIT + REUSE + PRUNE) + generic active
  - GROW-Q:    Identical growth engine + competing-representation question targeting
  - GROW-R:    Identical growth engine + random/balanced reachable exploration
  - RAND-GROW: Identical candidate proposal budget, random undirected proposals + generic active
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
    from representation import AdaptiveTreeBaseline, CounterexampleGrowthLearner
else:
    from inquiry_007.learner import FactoredActuation, StructuralSubsetLearner
    from inquiry_008.representation import AdaptiveTreeBaseline, CounterexampleGrowthLearner


ONLINE_ARMS = ("FIX-A", "FIX-BIG-A", "TREE-A", "GROW-A", "GROW-Q", "GROW-R", "RAND-GROW")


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
        self.rng = Random(934088)

        if arm == "FIX-A":
            self.learner = StructuralSubsetLearner(self.k, self.n_actions, contract["fix_small_learner"])
        elif arm == "FIX-BIG-A":
            self.learner = StructuralSubsetLearner(self.k, self.n_actions, contract["fix_big_learner"])
        elif arm == "TREE-A":
            self.learner = AdaptiveTreeBaseline(self.k, self.n_actions, contract["tree_baseline"])
        elif arm in ("GROW-A", "GROW-Q", "GROW-R"):
            self.learner = CounterexampleGrowthLearner(
                self.k, self.n_actions, contract["growth"], random_proposals=False
            )
        elif arm == "RAND-GROW":
            self.learner = CounterexampleGrowthLearner(
                self.k, self.n_actions, contract["growth"], random_proposals=True
            )

        self.slot_index = 0
        self.used_actions = 0
        self.pending = None

    @property
    def remaining_actions(self):
        return self.max_actions - self.used_actions

    def _warmup_commands(self, step):
        """Identical blind low-weight warmup schedule across all 7 arms (Hamming weight <= 1)."""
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
                "index": idx,
                "done": True,
                "commands": None,
                "probe": None,
                "target_idx": None,
                "origin": "BUDGET_EXHAUSTED",
                "question": None,
            }

        if idx < self.warmup_probes:
            cmd = self._warmup_commands(idx)
            cost = 2 + sum(cmd)
            if cost > self.remaining_actions:
                cmd = [0] * self.k
                cost = 2
            probe = idx % self.n_actions
            self.pending = {
                "done": False,
                "index": idx,
                "phase": "WARMUP",
                "commands": cmd,
                "probe": probe,
                "target_idx": None,
                "cost": cost,
                "origin": "WARMUP",
                "question": None,
            }
            return {
                "index": idx,
                "done": False,
                "commands": cmd,
                "probe": probe,
                "target_idx": None,
                "origin": "WARMUP",
                "question": None,
            }

        reach, costs = self._effective_reach_and_costs()
        affordable = (costs <= self.remaining_actions) & (reach >= 0.08)
        if not np.any(affordable):
            affordable = (costs <= self.remaining_actions) & (reach > 0.0)
            if not np.any(affordable):
                affordable = costs <= self.remaining_actions

        question = None
        target_idx = None
        probe = None
        origin = self.arm

        if self.arm in ("FIX-A", "FIX-BIG-A"):
            voi = self.learner.expected_voi_grid()
            scores = np.where(affordable[:, None], (reach[:, None] * voi) / costs[:, None], -1.0)
            c_best, a_best = divmod(int(np.argmax(scores)), self.n_actions)
            target_idx, probe = int(c_best), int(a_best)
            origin = "FIXED_ACTIVE"

        elif self.arm == "TREE-A":
            vgrid = self.learner.active_variance_grid()
            scores = np.where(affordable[:, None], (reach[:, None] * vgrid) / costs[:, None], -1.0)
            c_best, a_best = divmod(int(np.argmax(scores)), self.n_actions)
            target_idx, probe = int(c_best), int(a_best)
            origin = "TREE_ACTIVE"

        elif self.arm == "GROW-Q":
            q = self.learner.competing_question_choice(reach, costs, self.remaining_actions, min_reach=0.08)
            if q is not None:
                question = q
                target_idx = q["target_idx"]
                probe = q["action"]
                origin = "GROW_COMPETING_QUESTION"
            else:
                vgrid = self.learner.active_variance_grid()
                scores = np.where(affordable[:, None], (reach[:, None] * vgrid) / costs[:, None], -1.0)
                c_best, a_best = divmod(int(np.argmax(scores)), self.n_actions)
                target_idx, probe = int(c_best), int(a_best)
                origin = "GROW_ACTIVE_FALLBACK"

        elif self.arm in ("GROW-A", "RAND-GROW"):
            vgrid = self.learner.active_variance_grid()
            scores = np.where(affordable[:, None], (reach[:, None] * vgrid) / costs[:, None], -1.0)
            c_best, a_best = divmod(int(np.argmax(scores)), self.n_actions)
            target_idx, probe = int(c_best), int(a_best)
            origin = "GROW_ACTIVE" if self.arm == "GROW-A" else "RAND_GROW_ACTIVE"

        elif self.arm == "GROW-R":
            aff_idx = np.where(affordable)[0]
            target_idx = int(aff_idx[self.rng.randrange(len(aff_idx))])
            probe = int(self.rng.randrange(self.n_actions))
            origin = "GROW_RANDOM"

        cmd = self.actuation.commands_for_context(target_idx)
        cost = 2 + sum(cmd)
        if cost > self.remaining_actions:
            cmd = [0] * self.k
            target_idx = 0
            cost = 2

        self.pending = {
            "done": False,
            "index": idx,
            "phase": "ACTIVE",
            "commands": cmd,
            "probe": probe,
            "target_idx": target_idx,
            "cost": cost,
            "origin": origin,
            "question": question,
        }
        return {
            "index": idx,
            "done": False,
            "commands": cmd,
            "probe": probe,
            "target_idx": target_idx,
            "target_context": bits_of(target_idx, self.k),
            "origin": origin,
            "question": question,
        }

    def prepare_probe(self, events, context, sealed_blocked):
        p = self.pending
        self.actuation.observe_events(events)
        c_real = idx_of(context)
        action = p["probe"]
        p_pred = self.learner.predict_cell(c_real, action)
        was_unseen = int(self.learner.cell_visits[c_real, action]) == 0
        p["realized_idx"] = c_real
        p["sealed_blocked"] = bool(sealed_blocked)
        if sealed_blocked:
            # Physically blocked holdout context: no probe executed, only setup cost charged!
            self.sealed_blocked_known.add(c_real)
            p["actual_cost"] = p["cost"] - 1  # setup only, no probe bit revealed
        else:
            p["actual_cost"] = p["cost"]
        return {
            "context": list(context),
            "realized_idx": c_real,
            "action": action,
            "predicted_prob": p_pred,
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
                "promoted": None,
            }
        c_real = p["realized_idx"]
        action = p["probe"]
        if isinstance(self.learner, CounterexampleGrowthLearner):
            info = self.learner.observe(c_real, action, outcome, step=self.slot_index - 1)
            promoted = info.get("promoted")
        else:
            self.learner.observe(c_real, action, outcome)
            promoted = None
        return {
            "used_actions": self.used_actions,
            "remaining_actions": self.remaining_actions,
            "sealed_blocked": False,
            "promoted": promoted,
        }

    def readout(self):
        return {
            "used_actions": self.used_actions,
            "total_observations": self.learner.total_observations,
            "forecasts": self.learner.predict_grid(),
            "storage": self.learner.storage(),
        }

    def summary(self):
        out = {
            "used_actions": self.used_actions,
            "remaining_actions": self.remaining_actions,
            "storage": self.learner.storage(),
            "sealed_blocked_discovered": sorted(self.sealed_blocked_known),
        }
        if isinstance(self.learner, CounterexampleGrowthLearner):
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
            out = worker.learner.storage()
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
