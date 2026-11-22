"""Fixed InquiryCore development assay for COUNTEREVIDENCE-POLICIES-001."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from random import Random
import sys


ARMS = ("retain", "revise", "withdraw", "dormant")
REGIMES = ("stable", "persistent", "temporary")
POSITIONS = (12, 24, 36, 48)
WIDTH, ACTIONS = 3, 3
MARGIN = 0.01


def checksum(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def average(values):
    return fsum(values) / len(values)


@dataclass(frozen=True)
class Rule:
    sensor: int
    cut: float
    deltas: tuple

    def side(self, obs):
        return int(obs[self.sensor] >= self.cut)

    def predict(self, obs, target):
        return obs[target] + self.deltas[self.side(obs)]


def fit_rule(rows, target, original_structure):
    structures = [original_structure] if original_structure is not None else []
    if original_structure is None:
        for sensor in range(WIDTH):
            ordered = sorted({obs[sensor] for obs, _ in rows})
            structures.extend((sensor, (left + right) / 2) for left, right in zip(ordered, ordered[1:]))
    fitted = []
    for sensor, cut in structures:
        sides = [[], []]
        for obs, label in rows:
            sides[int(obs[sensor] >= cut)].append(label - obs[target])
        if min(map(len, sides)) < 2:
            continue
        means = tuple(average(side) for side in sides)
        error = fsum((delta - means[i]) ** 2 for i, side in enumerate(sides) for delta in side)
        fitted.append((error, sensor, cut, means))
    if not fitted:
        return None
    _, sensor, cut, means = min(fitted)
    return Rule(sensor, cut, means)


class Policy:
    """Receives only numeric learning observations, the fixed action and pooled readout."""

    def __init__(self, name, selected):
        if name not in ARMS:
            raise ValueError("unknown arm")
        self.name = name
        self.action, self.target, self.active = selected if selected is not None else (None, None, None)
        self.structure = ((self.active.sensor, self.active.cut)
                          if self.active is not None and name == "revise" else None)
        self.cached = None
        self.candidate = None
        self.state = "active" if selected is not None else "untargeted"
        self.bad_windows = 0
        self.good_windows = 0
        self.fit = []
        self.window = []
        self.pending = None
        self.events = []
        self.withdrawn = False
        self.evidence_count = 0
        self.fit_observations = 0
        self.validation_observations = 0

    def before_feedback(self, obs, action, pooled):
        if self.pending is not None:
            raise ValueError("feedback missing")
        if action != self.action:
            return
        probe = self.active if self.state == "active" else self.cached if self.state == "sleep" else self.candidate
        self.pending = (tuple(obs), pooled, probe.predict(obs, self.target) if probe else None,
                        probe.side(obs) if probe else None)

    def after_feedback(self, action, feedback):
        if action != self.action:
            return
        if self.pending is None:
            raise ValueError("feedback without pre-observation prediction")
        obs, pooled, proposed, side = self.pending
        self.pending = None
        self.evidence_count += int(self.state != "active")
        target = feedback[self.target]
        if self.state == "fit":
            self.fit_observations += 1
            self.fit.append((obs, target))
            if len(self.fit) == 8:
                self.candidate = fit_rule(self.fit, self.target, self.structure)
                self.fit.clear()
                self.state = "validate"
            return
        gain = None if proposed is None else (target - pooled) ** 2 - (target - proposed) ** 2
        self.validation_observations += int(self.state in {"validate", "sleep"})
        self.window.append((gain, side))
        if len(self.window) < 4:
            return
        measured = [value for value, _ in self.window if value is not None]
        mean = average(measured) if len(measured) == 4 else None
        split = sorted(side for _, side in self.window if side is not None)
        passed = mean is not None and mean >= MARGIN and split == [0, 0, 1, 1]
        self.window.clear()

        if self.state == "active":
            self.bad_windows = self.bad_windows + 1 if mean is not None and mean <= -MARGIN else 0
            if self.bad_windows == 2:
                self._alarm()
        elif self.state == "validate":
            self.active = self.candidate if passed else None
            self.candidate = None
            self.state = "active" if passed else "fit"
            self.events.append("candidate_committed" if passed else "candidate_rejected")
        elif self.state == "sleep":
            self.good_windows = self.good_windows + 1 if passed else 0
            if self.good_windows == 2:
                self.active, self.cached = self.cached, None
                self.state = "active"
                self.good_windows = 0
                self.events.append("reactivated")

    def _alarm(self):
        self.bad_windows = 0
        self.events.append("alarm")
        if self.name == "retain":
            return
        self.events.append("deactivated")
        if self.name == "dormant":
            self.cached = self.active
            self.state = "sleep"
        else:
            self.state = "fit"
        if self.name == "withdraw":
            self.withdrawn = True
        self.active = None


def public_prediction(core, name, action, target, active, obs):
    table = core.predict(obs)
    routed = table["routed"]
    if action is not None and name != "retain":
        routed[action][target] = active.predict(obs, target) if active else table["baseline"][action][target]
    return routed


def native_step(core, index, obs, action, feedback):
    expected = core.decide(list(obs), index, "E", action)["action"]
    if expected != action:
        raise ValueError("forced action diverged")
    core.observe(list(feedback))


def select_rule(core):
    if not core.knowledge:
        return None
    old = core.knowledge[min(core.knowledge)]
    return (old["action"], old["target"], Rule(old["sensor"], old["cut"], tuple(old["delta"])))


def purge_target(core, action, target):
    """Remove the retired claim and candidate receipts before native routing or candidate selection."""
    claim = f"{action}:{target}"
    core.knowledge.pop(claim, None)
    for key in tuple(core.receipts):
        if key.startswith(claim + ":"):
            core.receipts.pop(key)


def unchanged_native_state(core, selected):
    state = core.checkpoint()
    if selected is None:
        return checksum(state)
    claim = f"{selected[0]}:{selected[1]}"
    return checksum({"samples": state["samples"],
                     "knowledge": {k: v for k, v in state["knowledge"].items() if k != claim},
                     "receipts": {k: v for k, v in state["receipts"].items() if not k.startswith(claim + ":")}})


def rng_for(root, label):
    return Random(int(checksum([root, label]), 16))


def make_world(root):
    """Keep the environment, regime labels and both RNG streams outside the learner."""
    world = rng_for(root, "world")
    sensor, signal_action = world.randrange(2), world.randrange(ACTIONS)
    cut = world.uniform(-0.10, 0.10)
    strength = world.uniform(0.55, 0.80) * world.choice((-1, 1))
    offsets = [world.uniform(-0.12, 0.12) for _ in range(ACTIONS)]
    warm_rng = rng_for(root, "warm")
    train_rng = rng_for(root, "train")
    eval_rng = rng_for(root, "eval")
    warm = []
    for index in range(48):
        quadrant = (index // ACTIONS) % 4
        warm.append(tuple(warm_rng.uniform(0.25, 0.95) * (1 if quadrant & (1 << axis) else -1)
                          for axis in range(2)) + (warm_rng.uniform(-1, 1),))
    train = [tuple(train_rng.uniform(-1, 1) for _ in range(WIDTH)) for _ in range(96)]
    heldout = [[tuple(eval_rng.uniform(-1, 1) for _ in range(WIDTH)) for _ in range(12)] for _ in range(8)]

    def outcomes(obs, action, reverse):
        effect = 0.0
        if action == signal_action:
            effect = strength * (1 if obs[sensor] >= cut else -1) * (-1 if reverse else 1)
        return (obs[0], obs[1], obs[2] + offsets[action] + effect)

    return warm, train, heldout, outcomes


def withdrawal_core_type(core_type):
    class DevelopmentCore(core_type):
        withdrawn_claim = None

        def _candidates(self, obs, table):
            if self.withdrawn_claim is None:
                yield from super()._candidates(obs, table)
                return
            # Membership skips the selected cell before fitting. No rule information is supplied
            # and the sentinel is absent from native prediction, feedback, and checkpoints.
            knowledge = self.knowledge
            self.knowledge = {**knowledge, self.withdrawn_claim: {}}
            try:
                yield from super()._candidates(obs, table)
            finally:
                self.knowledge = knowledge

    return DevelopmentCore


def train_arm(core_type, initial, arm, selected, stream):
    component = withdrawal_core_type(core_type) if arm == "withdraw" else core_type
    core = component.restore(deepcopy(initial))
    initial_hash = checksum(core.checkpoint())
    policy = Policy(arm, selected)
    snapshots = []
    dormancy_steps = 0
    matched_actions = 0
    unselected_trace = []
    for index, (obs, action, feedback) in enumerate(stream, 1):
        dormancy_steps += int(policy.state == "sleep")
        if action == policy.action:
            base = core.predict(list(obs))["baseline"][action][policy.target]
            policy.before_feedback(obs, action, base)
        native_step(core, 47 + index, obs, action, feedback)
        matched_actions += 1
        policy.after_feedback(action, feedback)
        if policy.withdrawn and core.withdrawn_claim is None:
            purge_target(core, policy.action, policy.target)
            core.withdrawn_claim = f"{policy.action}:{policy.target}"
        if policy.withdrawn and (core.withdrawn_claim in core.knowledge
                                 or any(key.startswith(core.withdrawn_claim + ":") for key in core.receipts)):
            raise ValueError("withdrawn rule or candidate reached native state")
        unselected_trace.append(unchanged_native_state(core, selected))
        if (index - 1) % 48 + 1 in POSITIONS:
            snapshots.append((deepcopy(core.checkpoint()), policy.active))
    diagnostics = {"dormancy_steps": dormancy_steps, "evidence_count": policy.evidence_count,
                   "fit_observations": policy.fit_observations, "validation_observations": policy.validation_observations,
                   "matched_actions": matched_actions, "events": tuple(policy.events)}
    return snapshots, diagnostics, initial_hash, checksum(unselected_trace)


def evaluate_arm(core_type, snapshots, arm, selected, evaluation):
    """Called after training. Only copies of checkpoints and immutable rules reach the evaluator."""
    action, target = selected[:2] if selected is not None else (None, None)
    errors = []
    for (snapshot, active), block in zip(snapshots, evaluation, strict=True):
        core = core_type.restore(deepcopy(snapshot))
        before = checksum(core.checkpoint())
        squared = []
        for obs, outputs in block:
            estimates = public_prediction(core, arm, action, target, active, list(obs))
            squared.extend((estimate - actual) ** 2 for row, reference in zip(estimates, outputs, strict=True)
                           for estimate, actual in zip(row, reference, strict=True))
        if checksum(core.checkpoint()) != before:
            raise ValueError("evaluation mutated frozen learning state")
        errors.append({"sse": fsum(squared), "n": len(squared)})
    return errors


def direction(regime, index):
    return regime == "persistent" or (regime == "temporary" and index < 48)


def run_root(core_type, root, *, evaluation_transform=None):
    warm, train, heldout, outcomes = make_world(root)
    all_obs = warm + train + [obs for block in heldout for obs in block]
    distinct = len(set(all_obs)) == len(all_obs)
    core = core_type(WIDTH, ACTIONS)
    for index, obs in enumerate(warm):
        action = index % ACTIONS
        native_step(core, index, obs, action, outcomes(obs, action, False))
    initial = core.checkpoint()
    selected = select_rule(core)
    trained = {}
    for regime in REGIMES:
        stream = [(obs, index % ACTIONS, outcomes(obs, index % ACTIONS, direction(regime, index)))
                  for index, obs in enumerate(train)]
        trained[regime] = {arm: train_arm(core_type, initial, arm, selected, stream) for arm in ARMS}
    cells = {}
    for regime, arms in trained.items():
        eval_blocks = [[(obs, [outcomes(obs, action, direction(regime, 48 * (block_idx // 4)))
                               for action in range(ACTIONS)]) for obs in block]
                       for block_idx, block in enumerate(heldout)]
        if evaluation_transform is not None:
            eval_blocks = evaluation_transform(eval_blocks)
        cells[regime] = {
            arm: {"errors": evaluate_arm(core_type, snaps, arm, selected, eval_blocks),
                  "training_sha256": checksum([[checksum(state), asdict(rule) if rule else None] for state, rule in snaps]),
                  "unselected_trajectory_sha256": final, "observations": len(train), "initial_sha256": start,
                  **diagnostics}
            for arm, (snaps, diagnostics, start, final) in arms.items()
        }
    return {"root": root, "selected_rule": selected is not None, "distinct_observations": distinct, "cells": cells}


def main():
    from protomind_inquiry_core import InquiryCore

    blob = Path(sys.argv[1]).read_bytes()
    if sha256(blob).hexdigest() != sys.argv[2]:
        raise ValueError("input hash")
    packet = json.loads(blob)
    roots = packet["roots"]
    if (packet["mode"] == "PREFLIGHT" and roots != [1]) or (
            packet["mode"] == "DEVELOPMENT" and (len(set(roots)) != 12 or len(roots) != 12
                                               or any(type(root) is not int or not 10**12 <= root < 2**63 for root in roots))
    ) or packet["mode"] not in {"PREFLIGHT", "DEVELOPMENT"}:
        raise ValueError("unregistered roots")
    output = {"input_sha256": sys.argv[2], "mode": packet["mode"],
              "roots": [run_root(InquiryCore, root) for root in roots]}
    print(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
