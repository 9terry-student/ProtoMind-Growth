"""Staged numerical Core, reusing the prior Track B cell learner and question grammar."""
import itertools
import json
import math
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    # The staged directory has only the inherited learner, this worker and the evidence gate.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prior import ACTIONS, Cells, information, mix, question_from
    from evidence import assess
else:
    from world_discovery_b.core import ACTIONS, Cells, information, mix, question_from
    from .evidence import assess


def weights(learner, adjustment):
    logits = [(x + y) / 2 for x, y in zip(learner.evidence, adjustment)]
    largest = max(logits)
    masses = [math.exp(value - largest) for value in logits]
    return [mass / sum(masses) for mass in masses]


class Inquiry:
    def __init__(self, arm, gate, blocks, warmup, trials, checkpoints):
        self.arm, self.gate = arm, gate
        self.blocks, self.warmup, self.trials, self.checkpoints = blocks, warmup, trials, checkpoints
        self.learner = Cells()
        self.adjustment = [0.0] * len(self.learner.evidence)
        self.visits = [0] * len(ACTIONS)
        self.action_retry_at = [0] * len(ACTIONS)
        self.seen = set()
        self.samples = []
        self.snapshots = {}
        self.block = 0
        self.plan = None
        self.pending = None
        self.parent = None
        self.readout_started = False
        self.snapshots[0] = self.snapshot()

    def snapshot(self):
        return self.learner.snapshot(), self.adjustment.copy()

    def forecast(self, context, adjustment=None):
        adjustment = self.adjustment if adjustment is None else adjustment
        return mix(self.learner.member_predictions(context), weights(self.learner, adjustment))

    def scores(self, context):
        member = self.learner.member_predictions(context)
        w = weights(self.learner, self.adjustment)
        acquisition = [information(row, w) + 0.04 / math.sqrt(1 + self.visits[a])
                       for a, row in enumerate(member)]
        active = max(ACTIONS, key=lambda a: (acquisition[a], -a))
        coverage = min(ACTIONS, key=lambda a: (self.visits[a], a))
        return member, w, acquisition, active, coverage

    def repeat_plan(self, anchor, action, member, w, question):
        candidates = [x for x in sorted(self.seen) if x != tuple(anchor)]
        if not candidates:
            return None
        first = member[action]
        pairs = [tuple(question["models"])] if question else list(itertools.combinations(range(len(w)), 2))
        best_plan = None
        best_score = -1.0
        for other in candidates:
            second = self.learner.member_predictions(other)[action]
            for i, j in pairs:
                model_gap = abs((first[i] - second[i]) - (first[j] - second[j]))
                score = math.sqrt(w[i] * w[j]) * (model_gap + 0.01 * abs(first[i] - first[j]))
                if score > best_score:
                    best_score = score
                    pair = (i, j) if question else tuple(sorted((i, j), key=lambda k: (-w[k], k)))
                    best_plan = {"contexts": [anchor, list(other)], "action": action, "models": pair,
                                 "predictions": [[first[k], second[k]] for k in pair], "score": score}
        return best_plan

    def begin(self, anchor):
        if self.plan is not None or self.block >= self.blocks:
            raise ValueError("block already open or run ended")
        member, w, acquisition, active, coverage = self.scores(anchor)
        raw = chosen = None
        followup = None
        repeat = None
        if self.block < self.warmup:
            action = 0
        else:
            if self.arm in ("Q-R", "Q-U", "Q-P"):
                raw = question_from(anchor, w, member, self.visits)
                eligible = ([n if self.block >= limit else 0
                             for n, limit in zip(self.visits, self.action_retry_at)]
                            if self.arm == "Q-R" else self.visits)
                chosen = question_from(anchor, w, member, eligible)
            used = chosen if self.arm in ("Q-R", "Q-U") else None
            action = used["action"] if used else coverage if self.arm == "Q−" else active
            if self.arm in ("Q-R", "A-R", "Q-P"):
                repeat = self.repeat_plan(anchor, action, member, w, used)
            if self.parent is not None and self.arm == "Q-R" and used is not None:
                old = self.parent["old_adjustment"]
                old_question = question_from(anchor, weights(self.learner, old), member, eligible)
                followup = {
                    "parent_block": self.parent["block"], "parent_verdict": self.parent["verdict"],
                    "same_action_without_revision_p": self.forecast(anchor, old)[action],
                    "same_action_with_revision_p": self.forecast(anchor)[action],
                    "without_revision_question": old_question,
                    "question_changed": old_question is None or
                    (old_question["action"], old_question["models"]) != (used["action"], used["models"]),
                }
        self.plan = {"block": self.block, "anchor": anchor, "first_action": action, "active": active,
                     "coverage": coverage, "acquisition": acquisition,
                     "anchor_forecasts": mix(member, w), "raw_question": raw, "question": chosen,
                     "question_used": chosen is not None and self.arm in ("Q-R", "Q-U"),
                     "repeat": repeat, "followup": followup,
                     "retry_after": self.action_retry_at.copy()}
        return self.plan

    def choose(self, context, trial):
        if self.plan is None or self.pending is not None or len(self.samples) != trial:
            raise ValueError("out-of-order trial")
        member, w, _, active, coverage = self.scores(context)
        repeat = self.plan["repeat"]
        condition = trial % 2 if repeat else None
        matched = repeat is not None and context == repeat["contexts"][condition]
        if self.block < self.warmup:
            action = trial % len(ACTIONS)
        elif repeat is not None:
            action = repeat["action"]
        elif trial == 0:
            action = self.plan["first_action"]
        else:
            action = coverage if self.arm == "Q−" else active
        self.pending = {"context": context, "action": action, "match": matched, "condition": condition,
                        "current_p": mix(member, w)[action],
                        "fixed_pair_p": ([row[condition] for row in repeat["predictions"]] if matched else None)}
        return self.pending

    def observe(self, bit):
        row = self.pending
        self.learner.observe(row["context"], row["action"], bit)
        self.visits[row["action"]] += 1
        self.seen.add(tuple(row["context"]))
        self.samples.append({"condition": row["condition"], "matched": row["match"], "bit": bit})
        self.pending = None

    def end(self):
        if self.plan is None or self.pending is not None or len(self.samples) != self.trials:
            raise ValueError("unfinished block")
        repeat = self.plan["repeat"]
        self.parent = None
        result = {"verdict": "NOT_TESTED", "reason": "NO_REPEAT_ARM_OR_WARMUP",
                  "before": None, "after": None, "adjustment": self.adjustment.copy()}
        if repeat is not None:
            action = repeat["action"]
            before = [self.forecast(x)[action] for x in repeat["contexts"]]
            result = assess(repeat, self.samples, self.gate)
            if result["verdict"] != "ABSTAIN":
                self.parent = {"block": self.block, "verdict": result["verdict"],
                               "old_adjustment": self.adjustment.copy()}
                self.adjustment[result["winner"]] += min(
                    self.gate["max_weight_adjustment"], result["ll_delta"])
            elif (self.arm == "Q-R" and self.plan["question_used"] and
                  result["reason"] in ("INSUFFICIENT_SEPARATION", "NO_ADEQUATE_DISTINCT_WINNER",
                                       "PREDICTED_CONTRAST_MISSES")):
                self.action_retry_at[action] = self.block + 1 + self.gate["abstain_cooldown_blocks"]
            result.update(before=before, after=[self.forecast(x)[action] for x in repeat["contexts"]],
                          adjustment=self.adjustment.copy())
        elif self.arm in ("Q-R", "A-R", "Q-P") and self.block >= self.warmup:
            result.update(verdict="ABSTAIN", reason="NO_ALTERNATE_CONTEXT")
        self.block += 1
        self.plan = None
        self.samples = []
        if self.block in self.checkpoints:
            self.snapshots[self.block] = self.snapshot()
        result["storage"] = {**self.learner.storage(), "contexts": len(self.seen),
                             "checkpoint_copies": len(self.snapshots),
                             "current_counts": sum(self.visits)}
        return result

    def readout(self, contexts):
        if self.block != self.blocks or self.plan is not None or self.readout_started:
            raise ValueError("readout is terminal and requires finished interaction")
        self.readout_started = True
        return {step: [mix(learner.member_predictions(x), weights(learner, offset)) for x in contexts]
                for step, (learner, offset) in self.snapshots.items()}


def worker():
    model = None
    started = time.process_time()
    for line in sys.stdin:
        request = json.loads(line)
        command = request.pop("op")
        if model is not None and model.readout_started and command != "finish":
            raise ValueError("cannot send observations after readout")
        if command == "init":
            if model is not None:
                raise ValueError("already initialized")
            model = Inquiry(**request)
            result = {"storage": model.learner.storage()}
        elif command == "finish":
            print(json.dumps({"cpu_seconds": time.process_time() - started}, allow_nan=False), flush=True)
            return
        else:
            methods = {"begin": model.begin, "choose": model.choose, "observe": model.observe,
                       "end": model.end, "readout": model.readout}
            result = methods[command](**request)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    worker()
