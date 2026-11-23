"""Number-only command planner and frozen-mask learner, staged apart from the simulator."""
import itertools
import json
import math
from pathlib import Path
from random import Random
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prior import ACTIONS, Cells, information, mix
    from gate import assess, still_possible
else:
    from world_discovery_b.core import ACTIONS, Cells, information, mix
    from .gate import assess, still_possible


GRID = [(a, b, 0, 0) for a in range(2) for b in range(2)]
COMMANDS = tuple(itertools.product(range(3), repeat=2))


def normalized(learner, offset):
    logits = [(a + b) / 2 for a, b in zip(learner.evidence, offset)]
    maximum = max(logits)
    values = [math.exp(x - maximum) for x in logits]
    return [x / sum(values) for x in values]


class Actuation:
    def __init__(self):
        self.local = [[[0]*4 for _ in range(4)] for _ in range(3)]
        self.pooled = [[0]*4 for _ in range(3)]

    def observe(self, command, source, result):
        a, b = GRID.index(tuple(source)), GRID.index(tuple(result))
        self.local[command][a][a ^ b] += 1
        self.pooled[command][a ^ b] += 1

    def predict(self, command, state, end):
        base = self.pooled[command]
        prior = (base[state ^ end] + 0.25) / (sum(base) + 1)
        row = self.local[command][state]
        return (row[state ^ end] + 1.5 * prior) / (sum(row) + 1.5)

    def routes(self):
        estimates = {path: [sum(self.predict(path[0], 0, mid) * self.predict(path[1], mid, end)
                                for mid in range(4)) for end in range(4)] for path in COMMANDS}
        chosen = [max(COMMANDS, key=lambda p: (estimates[p][i], -sum(x != 0 for x in p)))
                  for i in range(4)]
        return [(list(path), estimates[path][i]) for i, path in enumerate(chosen)]


def pair_record(i, j, w, target, anchor):
    ids = sorted((i, j), key=lambda k: (-w[k], k))
    return ids, [[target[k], anchor[k]] for k in ids]


class Inquiry:
    def __init__(self, policy, sequential, contract):
        self.policy, self.sequential, self.contract = policy, sequential, contract
        self.learner = Cells()
        self.shadow_reallocation = Cells()
        self.shadow_access = Cells()
        self.offset = [0.0]*len(self.learner.evidence)
        self.routes = Actuation()
        self.counts = [[0]*4 for _ in GRID]
        self.total = 0
        self.theory = None
        self.early = None
        self.previous_review = None
        self.samples = [[], []]
        self.scope_serial = 0
        self.warm_seen = set()
        self.pending = None
        self.readout_started = False
        self.snapshots = {0: self.snapshot()}
        self.rng = Random(340019)
        self.cutoff = contract["alpha"] / (contract["epochs"] * len(contract["looks"]))

    def snapshot(self):
        return ([m.snapshot() for m in (self.learner, self.shadow_reallocation, self.shadow_access)],
                self.offset.copy())

    def forecast(self, context):
        return mix(self.learner.member_predictions(context), normalized(self.learner, self.offset))

    def candidate(self, reallocated):
        routes = self.routes.routes()
        members = [self.learner.member_predictions(x) for x in GRID]
        w = normalized(self.learner, self.offset)
        opts = self.contract["objective"]
        ranked = []
        for target in range(4):
            path, reach = routes[target]
            for action in ACTIONS:
                support = self.counts[target][action]
                novelty = sum(self.counts[target]) == 0
                factor = reach * (1.6 if novelty else 1.0) / math.sqrt(1 + support / 4)
                if reallocated:
                    factor *= 1.5 if support == 0 else 1.0
                score = factor * (information(members[target][action], w) + 0.05)
                ranked.append([score, target, action, novelty, factor])
        if self.policy == "R":
            point = self.rng.choice(ranked)
        else:
            point = max(ranked, key=lambda row: row[0])
        question = None
        anchors = [i for i in range(4) if sum(self.counts[i])]
        if self.policy == "Q":
            best = -1.0
            for _, target, action, novelty, factor in ranked:
                t = members[target][action]
                for anchor in anchors:
                    if target == anchor or self.counts[anchor][action] < 2:
                        continue
                    a = members[anchor][action]
                    for i, j in itertools.combinations(range(len(w)), 2):
                        target_gap = abs(t[i] - t[j])
                        if (min(w[i], w[j]) < opts["min_weight"] or target_gap < opts["target_min_gap"]
                            or abs(a[i] - a[j]) > opts["anchor_max_gap"]):
                            continue
                        gap = abs((t[i] - a[i]) - (t[j] - a[j]))
                        score = factor * gap * math.sqrt(w[i] * w[j])
                        if score > best:
                            best = score
                            pair, probabilities = pair_record(i, j, w, t, a)
                            question = (target, action, anchor, pair, probabilities, score, novelty)
        if question is not None:
            target, action, anchor, pair, probabilities, score, novelty = question
            origin = "CORE_COMPETING_PREDICTIONS"
        else:
            score, target, action, novelty, _ = point
            choices = [i for i in anchors if i != target]
            if not choices:
                raise ValueError("warmup did not provide two observed settings")
            t = members[target][action]
            if self.policy == "R":
                anchor = self.rng.choice(choices)
                i, j = self.rng.sample(range(len(w)), 2)
            else:
                anchor, i, j = max(
                    itertools.product(choices, range(len(w)), range(len(w))),
                    key=lambda v: math.sqrt(w[v[1]] * w[v[2]]) *
                    abs((t[v[1]] - members[v[0]][action][v[1]]) -
                        (t[v[2]] - members[v[0]][action][v[2]])) if v[1] < v[2] else -1.0,
                )
            pair, probabilities = pair_record(i, j, w, t, members[anchor][action])
            origin = "RANDOM" if self.policy == "R" else "GENERIC_ACQUISITION"
        return {"contexts": [list(GRID[target]), list(GRID[anchor])],
                "paths": [routes[target][0], routes[anchor][0]],
                "reach": [routes[target][1], routes[anchor][1]], "action": action,
                "pair": pair, "pair_probabilities": probabilities, "origin": origin,
                "score": score, "prior_weights": [w[k] for k in pair],
                "target_gap": abs(probabilities[0][0] - probabilities[1][0]), "novel_target": novelty}

    def intent(self):
        c = self.contract
        if self.pending is not None or self.total >= c["checkpoints"][-1]:
            raise ValueError("invalid intent stage")
        index = self.total - c["warmup"]
        epoch, slot = divmod(index, c["slots"])
        proposal = new_theory = None
        reallocated = False
        if index < 0:
            commands = ((0, 0), (1, 0), (2, 0))[(self.total // 4) % 3]
            target = None
            action = self.total % 4
            phase, condition = "WARMUP", None
        else:
            if slot == 0:
                self.samples = [[], []]
                self.early = None
                self.theory = self.candidate(reallocated=False)
                self.scope_serial += 1
                new_theory = self.theory
            if self.early is None:
                proposal = self.theory
                condition = slot % 2
                phase = "NEW_CONDITION" if sum(self.counts[GRID.index(tuple(proposal["contexts"][condition]))]) == 0 else "REPEAT"
            else:
                proposal = self.candidate(reallocated=True)
                condition = 0
                reallocated = True
                phase = "SWITCH" if slot == self.early["look"] else (
                    "NEW_CONDITION" if proposal["novel_target"] else "REPEAT")
            target = proposal["contexts"][condition]
            commands = proposal["paths"][condition]
            action = proposal["action"]
        self.pending = {"index": self.total, "epoch": epoch if index >= 0 else None,
                        "slot": slot if index >= 0 else None, "phase": phase, "theory": new_theory,
                        "decision": proposal, "commands": commands, "target": target, "probe": action,
                        "reallocated": reallocated, "condition": condition, "parent": self.previous_review,
                        "predicted_target_p": self.forecast(target)[action] if target is not None else None}
        return self.pending

    def prepare_probe(self, events, context):
        for (command, before, after) in events:
            self.routes.observe(command, before, after)
        p = self.pending
        action = p["probe"]
        row = self.learner.member_predictions(context)[action]
        pair = p["decision"]["pair"] if p["decision"] is not None else None
        w = normalized(self.learner, self.offset)
        p["realized"] = context
        p["realized_new"] = sum(self.counts[GRID.index(tuple(context))]) == 0
        return {"context": context, "action": action, "mixed_p": self.forecast(context)[action],
                "pair_p": [row[i] for i in pair] if pair else None,
                "pair_weights": [w[i] for i in pair] if pair else None,
                "fixed_pair_p": [r[p["condition"]] for r in p["decision"]["pair_probabilities"]]
                if p["target"] == context and pair else None, "realized_new": p["realized_new"]}

    def observe(self, outcome):
        c, p = self.contract, self.pending
        x, a = p["realized"], p["probe"]
        self.learner.observe(x, a, outcome)
        if not p["reallocated"]:
            self.shadow_reallocation.observe(x, a, outcome)
        if p["index"] < c["warmup"] or tuple(x) in self.warm_seen:
            self.shadow_access.observe(x, a, outcome)
        self.counts[GRID.index(tuple(x))][a] += 1
        theory = p["decision"]
        pair = theory["pair"] if theory else None
        review = None
        if p["epoch"] is not None and not p["reallocated"]:
            if p["target"] == x:
                self.samples[p["condition"]].append(outcome)
            look = p["slot"] + 1
            if look == c["slots"] or self.sequential and look in c["looks"]:
                review = assess(self.theory, self.samples, c["gate"], self.cutoff)
                stop = "HORIZON" if look == c["slots"] else None
                if review["winner"] is not None:
                    stop = "VERIFIED" if look < c["slots"] else "HORIZON"
                    self.offset[review["winner"]] += min(review["ll_margin"], 2.0)
                elif look < c["slots"] and any(not side for side in self.samples):
                    stop = "ACCESS_FUTILITY"
                elif look < c["slots"] and not still_possible(
                    self.samples, (c["slots"] - look) // 2, c["gate"], self.cutoff
                ):
                    stop = "EVIDENCE_FUTILITY"
                review.update(look=look, stop=stop, scope_serial=self.scope_serial,
                              decision=review["verdict"] if stop else "CONTINUE")
                if stop:
                    self.previous_review = {"epoch": p["epoch"], "look": look, "verdict": review["verdict"],
                                            "reason": stop, "winner": review["winner"]}
                    if look < c["slots"]:
                        self.early = review
        self.total += 1
        if self.total == c["warmup"]:
            self.warm_seen = {x for x, row in zip(GRID, self.counts) if sum(row)}
        if self.total in c["checkpoints"]:
            self.snapshots[self.total] = self.snapshot()
        self.pending = None
        w = normalized(self.learner, self.offset)
        return {"review": review, "mixed_after": self.forecast(x)[a],
                "pair_weights_after": [w[i] for i in pair] if pair else None,
                "cells": self.learner.storage(), "counts": self.counts}

    def readout(self, contexts):
        if self.total != self.contract["checkpoints"][-1] or self.readout_started:
            raise ValueError("readout must occur once after learning")
        self.readout_started = True
        names = ("full", "without_reallocation", "without_new_conditions")
        return {t: {name: [mix(model.member_predictions(x), normalized(model, offset)) for x in contexts]
                    for name, model in zip(names, models)}
                for t, (models, offset) in self.snapshots.items()}


def worker():
    model = None
    start = time.process_time()
    for line in sys.stdin:
        request = json.loads(line)
        op = request.pop("op")
        if op == "finish":
            print(json.dumps({"cpu_seconds": time.process_time() - start}), flush=True)
            return
        if model is not None and model.readout_started:
            raise ValueError("readout terminated learning")
        if op == "init":
            model = Inquiry(**request)
            result = model.learner.storage()
        else:
            handlers = {"intent": model.intent, "prepare_probe": model.prepare_probe,
                        "observe": model.observe, "readout": model.readout}
            result = handlers[op](**request)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    worker()
