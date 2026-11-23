"""Cold-start worker. Wire inputs are numeric contexts, actions and observed bits."""
import itertools
import json
import math
from random import Random
import sys
import time


ACTIONS = range(4)
MASKS = [mask for size in range(3) for mask in itertools.combinations(range(4), size)]
SHAPES = (2, 2, 5, 2)


def entropy(probability):
    return -probability * math.log(probability) - (1 - probability) * math.log1p(-probability)


def mix(members, weights):
    return [sum(w * p for w, p in zip(weights, row)) for row in members]


def information(row, weights):
    return entropy(sum(w * p for w, p in zip(weights, row))) - sum(
        w * entropy(p) for w, p in zip(weights, row)
    )


class Cells:
    def __init__(self):
        self.tables = [{} for _ in MASKS]
        self.evidence = [0.0] * len(MASKS)

    def weights(self):
        maximum = max(self.evidence)
        logits = [math.exp((score - maximum) / 2) for score in self.evidence]
        return [value / sum(logits) for value in logits]

    def counts(self, context, action):
        return [table.get((action, *(context[k] for k in mask)), (0, 0))
                for mask, table in zip(MASKS, self.tables)]

    def member_predictions(self, context):
        return [[(ones + 0.5) / (n + 1) for n, ones in self.counts(context, action)]
                for action in ACTIONS]

    def observe(self, context, action, bit):
        before = self.weights()
        for i, (mask, table) in enumerate(zip(MASKS, self.tables)):
            key = (action, *(context[k] for k in mask))
            n, ones = table.get(key, (0, 0))
            p = (ones + 0.5) / (n + 1)
            self.evidence[i] += math.log(p if bit else 1 - p)
            table[key] = (n + 1, ones + bit)
        return before, self.weights()

    def snapshot(self):
        clone = Cells()
        clone.tables = [table.copy() for table in self.tables]
        clone.evidence = self.evidence.copy()
        return clone

    def storage(self):
        bound = sum(4 * math.prod(SHAPES[i] for i in mask) for mask in MASKS)
        return {"cells_used": sum(map(len, self.tables)), "cell_slots_bound": bound}


class Neural:
    """Three independently initialized two-layer MLPs with online replay and Adam."""
    def __init__(self):
        import numpy as np

        self.np = np
        self.rng = np.random.default_rng(934071)
        self.parameters = []
        self.moments = []
        self.variances = []
        self.updates = 0
        self.inputs = np.zeros((72, 15))
        self.labels = np.zeros((72, 1))
        self.length = 0
        for fan_in, fan_out in ((15, 32), (32, 24), (24, 1)):
            self.parameters.extend([
                self.rng.normal(0, math.sqrt(2 / (fan_in + fan_out)), (3, fan_in, fan_out)),
                np.zeros((3, 1, fan_out)),
            ])
        self.moments = [np.zeros_like(p) for p in self.parameters]
        self.variances = [np.zeros_like(p) for p in self.parameters]

    def features(self, context, action):
        row = self.np.zeros(15)
        offset = 0
        for i, width in zip((*context, action), (*SHAPES, 4)):
            row[offset + i] = 1.0
            offset += width
        return row

    def forward(self, inputs, parameters):
        w1, b1, w2, b2, w3, b3 = parameters
        a = self.np.tanh(inputs @ w1 + b1)
        b = self.np.tanh(a @ w2 + b2)
        p = 1 / (1 + self.np.exp(-self.np.clip(b @ w3 + b3, -15, 15)))
        return a, b, p

    def member_predictions(self, context, parameters=None):
        rows = self.np.stack([self.features(context, action) for action in ACTIONS])
        _, _, p = self.forward(rows, self.parameters if parameters is None else parameters)
        return p[:, :, 0].T.tolist()

    def weights(self):
        return [1 / 3] * 3

    def observe(self, context, action, bit):
        self.inputs[self.length] = self.features(context, action)
        self.labels[self.length, 0] = bit
        self.length += 1
        for _ in range(5):
            ids = self.rng.integers(0, self.length, (3, min(16, self.length)))
            x, y = self.inputs[ids], self.labels[ids]
            a, b, p = self.forward(x, self.parameters)
            d3 = (p - y) / x.shape[1]
            d2 = (d3 @ self.parameters[4].transpose(0, 2, 1)) * (1 - b**2)
            d1 = (d2 @ self.parameters[2].transpose(0, 2, 1)) * (1 - a**2)
            gradients = []
            for source, gradient in ((x, d1), (a, d2), (b, d3)):
                gradients.extend((source.transpose(0, 2, 1) @ gradient,
                                  gradient.sum(axis=1, keepdims=True)))
            self.updates += 1
            for parameter, m, v, gradient in zip(
                self.parameters, self.moments, self.variances, gradients
            ):
                m[:] = 0.9 * m + 0.1 * gradient
                v[:] = 0.999 * v + 0.001 * gradient**2
                corrected_m = m / (1 - 0.9**self.updates)
                corrected_v = v / (1 - 0.999**self.updates)
                parameter -= 0.008 * corrected_m / (self.np.sqrt(corrected_v) + 1e-8)
        return self.weights(), self.weights()

    def snapshot(self):
        parameters = [p.copy() for p in self.parameters]
        return NeuralSnapshot(self, parameters)

    def storage(self):
        memory = [*self.parameters, *self.moments, *self.variances, self.inputs, self.labels]
        return {"parameters": sum(p.size for p in self.parameters), "adam_updates": self.updates,
                "training_array_bytes": sum(p.nbytes for p in memory)}


class NeuralSnapshot:
    def __init__(self, source, parameters):
        self.source = source
        self.parameters = parameters

    def weights(self):
        return self.source.weights()

    def member_predictions(self, context):
        return self.source.member_predictions(context, self.parameters)


def question_from(context, weights, candidates, visits):
    # The learner chooses the question and its pair using only its current evidence.
    best = None
    for action, row in enumerate(candidates):
        for a, b in itertools.combinations(range(len(weights)), 2):
            gap = abs(row[a] - row[b])
            if min(weights[a], weights[b]) < 0.04 or gap < 0.22 or visits[action] < 2:
                continue
            score = (weights[a] * weights[b]) ** 0.5 * gap / math.sqrt(1 + visits[action])
            if best is None or score > best["score"]:
                first, second = sorted((a, b), key=lambda i: (-weights[i], i))
                best = {
                    "context": context, "action": action,
                    "models": [first, second], "feature_masks": [MASKS[first], MASKS[second]],
                    "predictions": [row[first], row[second]],
                    "weights": [weights[first], weights[second]],
                    "score": score, "gap": gap, "prior_visits": visits[action],
                    "origin": "PROTOMIND_CORE_GENERATED",
                }
    return best


class Policy:
    def __init__(self, arm):
        self.arm = arm
        self.learner = Neural() if arm == "mlp" else Cells()
        self.visits = [0] * 4
        self.rng = Random(934071)
        self.stale = None
        self.parent = None
        self.pending = None

    def choose(self, context, step, forced_action):
        weights = self.learner.weights()
        members = self.learner.member_predictions(context)
        predictions = mix(members, weights)
        active = [information(row, weights) + 0.04 / (1 + count) ** 0.5
                  for row, count in zip(members, self.visits)]
        offsets = [self.rng.random() for _ in ACTIONS]
        coverage_action = min(ACTIONS, key=lambda a: (self.visits[a], offsets[a]))
        generic_action = max(ACTIONS, key=lambda a: (active[a], offsets[a]))
        question = None
        action = forced_action
        if action is None:
            if self.arm == "question":
                question = question_from(context, weights, members, self.visits)
                action = coverage_action if question is None else question["action"]
                if question is not None:
                    question["parent_refutation_step"] = self.parent
            elif self.arm == "ablated":
                action = coverage_action
            elif self.arm in ("active", "mlp"):
                action = generic_action
            elif self.arm == "random":
                action = max(ACTIONS, key=lambda a: offsets[a])
            elif self.arm == "fixed":
                action = step % 4
            else:
                raise ValueError(self.arm)
        before = None if self.stale is None else mix(
            self.stale.member_predictions(context), self.stale.weights()
        )
        decision = {"action": action, "predictions": predictions, "members": members,
                    "weights": weights, "generic_scores": active, "visits": self.visits.copy(),
                    "coverage_action": coverage_action, "generic_action": generic_action,
                    "before_previous_update": before, "question": question}
        self.pending = (context, step, decision)
        return decision

    def observe(self, bit):
        context, step, decision = self.pending
        self.pending = None
        self.stale = self.learner.snapshot()
        action = decision["action"]
        before, after = self.learner.observe(context, action, bit)
        self.visits[action] += 1
        question = decision["question"]
        self.parent = None
        evidence = None
        contradicted = False
        if question is not None:
            first, second = question["predictions"]
            p_first, p_second = (first, second) if bit else (1 - first, 1 - second)
            evidence = math.log(p_second / p_first)
            contradicted = p_first <= 0.25 and p_second >= 0.5
            if contradicted:
                self.parent = step
        next_predictions = mix(self.learner.member_predictions(context), after)
        return {"weights_before": before, "weights_after": after, "counterevidence": contradicted,
                "log_bayes_factor_for_second": evidence, "revised_predictions": next_predictions,
                "storage": self.learner.storage()}


def worker():
    policy = None
    snapshots = {}
    steps = 0
    readout_started = False
    start = time.process_time()
    for line in sys.stdin:
        request = json.loads(line)
        command = request["op"]
        if readout_started and command != "finish":
            raise ValueError("readout is terminal")
        if command == "init":
            if policy is not None:
                raise ValueError("worker was already initialized")
            policy = Policy(request["arm"])
            result = {"initial": policy.learner.storage(), "cpu_seconds": time.process_time() - start}
        elif command == "choose":
            result = policy.choose(request["context"], request["step"], request["forced_action"])
        elif command == "observe":
            result = policy.observe(request["bit"])
            steps += 1
        elif command == "checkpoint":
            if steps != request["step"] or policy.pending is not None:
                raise ValueError("checkpoint does not match completed observations")
            snapshots[steps] = policy.learner.snapshot()
            result = {"step": steps, "storage": policy.learner.storage()}
        elif command == "readout":
            if steps != 72 or policy.pending is not None:
                raise ValueError("readout before the end of interaction")
            readout_started = True
            result = {step: [mix(model.member_predictions(x), model.weights())
                             for x in request["contexts"]]
                      for step, model in snapshots.items()}
        elif command == "finish":
            print(json.dumps({"cpu_seconds": time.process_time() - start}, allow_nan=False), flush=True)
            return
        else:
            raise ValueError(command)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    worker()
