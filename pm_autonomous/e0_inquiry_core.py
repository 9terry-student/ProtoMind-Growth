"""Observation-only Core for the E0 inquiry pilot. Worker protocol uses numeric sensor I/O."""
from hashlib import sha256
from itertools import groupby
import json
from math import isfinite
import sys
from time import process_time_ns

SCHEMA = "pm_e0_self_inquiry_v1"
SOURCE = "PROTOMIND_CORE_GENERATED"
MIN_SIDE = 2
GAP = 0.10
MARGIN = 0.0025


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return sha256(encode(value)).hexdigest()


def mean(values):
    return sum(values) / len(values)


def side(obs, sensor, cut):
    return int(obs[sensor] >= cut)


def fallback(table, obs, actions):
    return max(range(actions), key=lambda a: (
        sum((v - x)**2 for v, x in zip(table["routed"][a], obs)), -a))


def prediction(rule, obs):
    return obs[rule["target"]] + rule["delta"][side(obs, rule["sensor"], rule["cut"])]


class InquiryCore:
    def __init__(self, width, actions):
        self.width = width
        self.actions = actions
        self.samples = []
        self.receipts = {}
        self.knowledge = {}
        self.revision = 0
        self.pending = None
        self.prepared = None

    def checkpoint(self):
        if self.pending is not None:
            raise ValueError("checkpoint requires an observed action")
        return {
            "schema": SCHEMA, "width": self.width, "actions": self.actions,
            "samples": self.samples, "receipts": self.receipts,
            "knowledge": self.knowledge, "revision": self.revision,
        }

    @classmethod
    def restore(cls, checkpoint):
        if checkpoint["schema"] != SCHEMA:
            raise ValueError("checkpoint schema")
        core = cls(checkpoint["width"], checkpoint["actions"])
        for name in ("samples", "receipts", "knowledge", "revision"):
            setattr(core, name, checkpoint[name])
        return core

    def _validate(self, obs):
        if len(obs) != self.width or any(type(x) not in (float, int) or not isfinite(x) for x in obs):
            raise ValueError("invalid observation")

    def _rows(self, action):
        return [(i, x, y) for i, (x, a, y) in enumerate(self.samples) if a == action]

    def predict(self, obs):
        self._validate(obs)
        base, routed, used = [], [], []
        for action in range(self.actions):
            rows = self._rows(action)
            values = [obs[j] + (mean([y[j] - x[j] for _, x, y in rows]) if rows else 0)
                      for j in range(self.width)]
            base.append(values)
            routed.append(values.copy())
        for key, rule in self.knowledge.items():
            routed[rule["action"]][rule["target"]] = prediction(rule, obs)
            used.append(key)
        return {"baseline": base, "routed": routed, "applied_rules": sorted(used)}

    def _candidates(self, obs, table):
        for action in range(self.actions):
            rows = self._rows(action)
            if len(rows) < 2 * MIN_SIDE:
                continue
            for sensor in range(self.width):
                ordered = sorted(rows, key=lambda row: row[1][sensor])
                # One balanced boundary per sensor, anchored to unlabelled experience.
                groups = [list(g) for _, g in groupby(ordered, key=lambda row: row[1][sensor])]
                ends = [sum(map(len, groups[:i])) for i in range(1, len(groups))]
                splits = [i for i in ends if MIN_SIDE <= i <= len(rows) - MIN_SIDE]
                if not splits:
                    continue
                split = min(splits, key=lambda i: (abs(2 * i - len(rows)), i))
                cut = (ordered[split-1][1][sensor] + ordered[split][1][sensor]) / 2
                sides = (ordered[:split], ordered[split:])
                for target in range(self.width):
                    old = self.knowledge.get(f"{action}:{target}")
                    if old is not None:
                        continue
                    values = [[y[target] - x[target] for _, x, y in group] for group in sides]
                    deltas = [mean(group) for group in values]
                    rule = {"action": action, "target": target, "sensor": sensor, "cut": cut, "delta": deltas}
                    key = f"{action}:{target}:{sensor}"
                    previous = self.receipts.get(key, {"sides": [], "refutations": 0})
                    residual_gain = sum((v - table["baseline"][action][target] + obs[target])**2 - (v - deltas[i])**2
                                        for i, group in enumerate(values) for v in group) / len(rows)
                    evidence = {"anchor_indices": [group[len(group)//2][0] for group in sides],
                                "support_indices": sorted(i for i, _, _ in rows), "residual_gain": residual_gain}
                    if "rule" in previous:
                        rule, evidence = previous["rule"], previous["evidence"]
                    local = side(obs, sensor, rule["cut"])
                    pooled = table["baseline"][action][target]
                    conditional = prediction(rule, obs)
                    gap = abs(conditional - pooled)
                    if gap < GAP:
                        continue
                    if evidence["residual_gain"] < MARGIN:
                        continue
                    yield {
                        "rule": rule, "key": key, "local_side": local, "predictions": [pooled, conditional],
                        "evidence": {**evidence, "prediction_gap": gap},
                        "score": gap * (2 if local not in previous["sides"] else 1) /
                                 (1 + previous["refutations"]),
                    }

    def _questions(self, candidates, obs, step, state_sha):
        return [
            {"id": digest([state_sha, step, c]), "source": SOURCE, "generated_at": step,
             "state_sha256": state_sha, "observation": obs, "revision": self.revision,
             "interventions": [c["rule"]["action"]],
             "verification": {"operation": "compare_squared_error", "margin": MARGIN,
                              "target": c["rule"]["target"]},
             "status": "generated", **c}
            for c in candidates
        ]

    def prepare(self, obs, step, generate=True):
        """Freeze diagnosis and any generated question before policy delivery."""
        if self.pending is not None or self.prepared is not None:
            raise ValueError("unfinished decision")
        self._validate(obs)
        state_sha = digest(self.checkpoint())
        table = self.predict(obs)
        candidates = list(self._candidates(obs, table))
        questions = self._questions(candidates, obs, step, state_sha) if generate else []
        selected = max(questions, key=lambda q: q["score"], default=None)
        self.prepared = (obs, step, state_sha, table, candidates, questions, selected)
        return {"state_sha256": state_sha, "predictions": table, "candidates": candidates,
                "questions": questions, "selected": selected,
                "generation_status": ("NOT_REQUESTED" if not generate else
                                      "GENERATED" if selected else "ABANDONED_NO_CANDIDATE")}

    def decide(self, obs, step, policy, draw, external=None):
        selected = self.prepare(obs, step, generate=policy in ("A", "C"))["selected"]
        # Applied before action selection. C rotates the action and the target, severing
        # their connection to the original residual while preserving a question-shaped input.
        if selected and policy == "C":
            action = (selected["rule"]["action"] + 1) % self.actions
            target = (selected["rule"]["target"] + 1) % self.width
            effective = {"source": "SUBSTITUTED_CONTROL", "parent_id": selected["id"],
                         "interventions": [action], "target": target}
        elif policy == "D":
            effective = external
        else:
            effective = selected
        return self.act(policy, draw, effective)

    def act(self, policy, draw, effective):
        """Use the supplied question at the actual selection boundary."""
        if self.prepared is None:
            raise ValueError("decision not prepared")
        obs, step, state_sha, table, candidates, questions, selected = self.prepared
        self.prepared = None
        if effective:
            action = effective["interventions"][0]
        elif policy == "F":
            errors = []
            for a, row in enumerate(table["routed"]):
                history = self._rows(a)
                distances = [mean([(y[j] - x[j] - row[j] + obs[j])**2
                                   for j in range(self.width)]) for _, x, y in history[-8:]]
                errors.append(mean(distances) if distances else 0)
            action = max(range(self.actions), key=lambda a: (errors[a], -a))
        elif policy in ("A", "B", "C", "D"):
            action = fallback(table, obs, self.actions)
        else:
            action = draw
        if not 0 <= action < self.actions:
            raise ValueError("action out of range")
        receipt = {"step": step, "policy": policy, "state_sha256": state_sha, "input": obs,
                   "revision": self.revision, "action": action, "draw": draw,
                   "predictions": table, "questions": questions,
                   "selected_id": selected["id"] if selected else None,
                   "effective": effective,
                   "policy_input_sha256": digest({"policy": policy, "draw": draw, "effective": effective}),
                   "selection_status": "selected" if effective else "none"}
        self.pending = (receipt, [c for c in candidates if c["rule"]["action"] == action])
        return receipt

    def observe(self, obs):
        if self.pending is None:
            raise ValueError("observation without action")
        self._validate(obs)
        before, candidates = self.pending
        action = before["action"]
        updates, comparisons = [], []
        # The same learner and evidence standard operate in all six arms.
        for candidate in candidates:
            rule = candidate["rule"]
            key = candidate["key"]
            target = rule["target"]
            base, alternative = candidate["predictions"]
            effect = (obs[target] - base)**2 - (obs[target] - alternative)**2
            bucket = self.receipts.setdefault(key, {"sides": [], "refutations": 0})
            if effect >= MARGIN:
                if "rule" not in bucket:
                    bucket["rule"] = rule
                    bucket["evidence"] = {k: v for k, v in candidate["evidence"].items() if k != "prediction_gap"}
                bucket["sides"] = sorted(set(bucket["sides"] + [candidate["local_side"]]))
            elif effect <= -MARGIN:
                bucket["refutations"] += 1
            comparisons.append({"key": key, "effect": effect, "local_side": candidate["local_side"]})
            claim = f"{action}:{target}"
            if (effect >= MARGIN and bucket["sides"] == [0, 1]
                    and not bucket["refutations"] and claim not in self.knowledge):
                self.knowledge[claim] = rule
                self.revision += 1
                updates.append({"claim": claim, "candidate_key": key, "revision": self.revision, "rule": rule})
        self.samples.append([before["input"], action, obs])
        self.pending = None
        return {"step": before["step"], "observation": obs, "comparisons": comparisons, "updates": updates,
                "revision": self.revision, "executed_question_id": before["selected_id"]
                if before["policy"] == "A" else None, "post_state_sha256": digest(self.checkpoint())}


def main():
    core = None
    for line in sys.stdin:
        request = json.loads(line)
        command = request.pop("command")
        if command == "init":
            core = InquiryCore(**request)
            response = core.checkpoint()
        elif command == "restore":
            core = InquiryCore.restore(**request)
            response = core.checkpoint()
        elif command in ("checkpoint", "predict", "decide", "observe", "prepare", "act"):
            response = getattr(core, command)(**request)
        elif command == "reuse_action":
            obs = request["obs"]
            table = core.predict(obs)
            response = {"predictions": table, "action": fallback(table, obs, core.actions)}
        else:
            raise ValueError("unknown command")
        print(encode({"result": response, "cpu_ns": process_time_ns()}).decode(), flush=True)


if __name__ == "__main__":
    main()
