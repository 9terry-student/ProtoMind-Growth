"""Fixed paired comparison of alarms around the original InquiryCore readout."""

from copy import deepcopy
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import sys

from pm_autonomous.counterevidence_assay import checksum, make_world, native_step, select_rule


ARMS = ("original", "delayed", "fresh_loss", "fresh_signed", "supported_signed", "no_alarm")
REGIMES = ("stable", "persistent", "temporary", "covariate")
EVALUATION_STEPS = (12, 24, 36, 48, 60, 72, 84, 96)
MARGIN = 0.01


def average(items):
    return fsum(items) / len(items)


def alarm_events(blocks, contrast, support):
    """Use only completed blocks and the immutable warm-up support of each side."""
    alarm = dict.fromkeys(ARMS)
    adverse = [average([row[3] for row in block]) >= MARGIN for block in blocks]
    unsupported = 0
    checks = 0
    signed_checks = 0
    for index, (block, bad) in enumerate(zip(blocks, adverse, strict=True)):
        end = (index + 1) * 4
        if index >= 1 and adverse[index-1] and bad and alarm["original"] is None:
            alarm["original"] = end
        if index < 2 or not all(adverse[index-2:index]):
            continue
        checks += 1
        if alarm["delayed"] is None:
            alarm["delayed"] = end
        if not bad:
            continue
        if alarm["fresh_loss"] is None:
            alarm["fresh_loss"] = end
        signed_checks += 1
        sides = [[row[2] for row in block if row[0] == side] for side in (0, 1)]
        supported = [[row[2] for row in block if row[0] == side and support[side] is not None
                      and support[side][0] <= row[1] <= support[side][1]] for side in (0, 1)]
        unsupported += int(not all(supported))
        for arm, samples in (("fresh_signed", sides), ("supported_signed", supported)):
            if (alarm[arm] is None and all(samples)
                    and (average(samples[1]) - average(samples[0])) * contrast < 0):
                alarm[arm] = end
    return {"alarms": alarm, "checks": {"original": len(blocks), "delayed": len(blocks),
                                       "fresh_loss": len(blocks) + checks,
                                       "fresh_signed": len(blocks) + checks + 4 * signed_checks,
                                       "supported_signed": len(blocks) + checks + 8 * signed_checks,
                                       "no_alarm": 0},
            "fresh_checks": checks, "insufficient_context_checks": unsupported}


def transform(obs, regime):
    return (obs[0] + .55, obs[1] + .55, obs[2]) if regime == "covariate" else obs


def reversed_at(regime, index):
    return regime == "persistent" or (regime == "temporary" and index < 48)


def learn(core_type, initial, selected, stream):
    core = core_type.restore(deepcopy(initial))
    action, target, rule = selected if selected is not None else (None, None, None)
    support = []
    for side in (0, 1):
        values = [obs[rule.sensor] for obs, act, _ in initial["samples"]
                  if rule is not None and act == action and rule.side(obs) == side]
        support.append((min(values), max(values)) if values else None)
    snapshots, blocks, pending = [], [], []
    for ix, (obs, act, feedback) in enumerate(stream, 1):
        if act == action:
            pooled = core.predict(list(obs))["baseline"][act][target]
            prediction = rule.predict(obs, target)
            actual = feedback[target]
            pending.append((rule.side(obs), obs[rule.sensor], actual - obs[target],
                            (actual - prediction) ** 2 - (actual - pooled) ** 2))
            if len(pending) == 4:
                blocks.append(pending)
                pending = []
        native_step(core, 47 + ix, obs, act, feedback)
        if ix in EVALUATION_STEPS:
            snapshots.append((deepcopy(core.checkpoint()), len(blocks) * 4 + len(pending)))
    contrast = rule.deltas[1] - rule.deltas[0] if rule is not None else 0.0
    decisions = alarm_events(blocks, contrast, support)
    return snapshots, decisions, checksum(core.checkpoint())


def evaluate(core_type, snapshots, selected, decisions, evaluation):
    action, target = selected[:2] if selected is not None else (None, None)
    errors = {arm: [] for arm in ARMS}
    access = {arm: [] for arm in ARMS}
    stored_states = []
    for (state, count), block in zip(snapshots, evaluation, strict=True):
        core = core_type.restore(deepcopy(state))
        mark = checksum(core.checkpoint())
        stored = selected is not None and f"{action}:{target}" in core.knowledge
        stored_states.append(stored)
        loss, difference = [], []
        for obs, truth in block:
            table = core.predict(list(obs))
            loss.extend((prediction - observed) ** 2 for predictions, actual in zip(table["routed"], truth, strict=True)
                        for prediction, observed in zip(predictions, actual, strict=True))
            if selected is not None:
                label = truth[action][target]
                difference.append((table["baseline"][action][target] - label)**2
                                  - (table["routed"][action][target] - label)**2)
        total, penalty = fsum(loss), fsum(difference)
        for arm in ARMS:
            tripped = decisions[arm] is not None and decisions[arm] <= count
            access[arm].append(stored and not tripped)
            errors[arm].append({"sse": max(0., total + (penalty if tripped else 0.)), "n": len(loss)})
        if checksum(core.checkpoint()) != mark:
            raise ValueError("evaluation changed the learning checkpoint")
    return {arm: {"errors": errors[arm], "access_checkpoints": sum(access[arm]),
                  "stored_checkpoints": sum(stored_states), "alarm": decisions[arm],
                  "access_by_checkpoint": access[arm], "stored_by_checkpoint": stored_states} for arm in ARMS}


def run_root(core_type, root, *, evaluation_transform=None):
    warm, train, heldout, transition = make_world(root)
    core = core_type(3, 3)
    for ix, obs in enumerate(warm):
        native_step(core, ix, obs, ix % 3, transition(obs, ix % 3, False))
    initial = core.checkpoint()
    selected = select_rule(core)
    result = {}
    for regime in REGIMES:
        inputs = [transform(obs, regime) for obs in train]
        stream = [(obs, ix % 3, transition(obs, ix % 3, reversed_at(regime, ix))) for ix, obs in enumerate(inputs)]
        transformed_eval = [[transform(obs, regime) for obs in block] for block in heldout]
        all_input = warm + inputs + [obs for block in transformed_eval for obs in block]
        distinct = len(set(all_input)) == len(all_input)
        snapshots, decisions, last = learn(core_type, initial, selected, stream)
        evaluation = [[(obs, [transition(obs, a, reversed_at(regime, (ix // 4) * 48)) for a in range(3)])
                       for obs in block] for ix, block in enumerate(transformed_eval)]
        if evaluation_transform is not None:
            evaluation = evaluation_transform(evaluation)
        arms = evaluate(core_type, snapshots, selected, decisions["alarms"], evaluation)
        for arm, row in arms.items():
            row["evidence_checks"] = decisions["checks"][arm]
        result[regime] = {
            "arms": arms,
            "feedback_count": len(stream), "learning_sha256": last, "observation_sha256": checksum(stream),
            "initial_sha256": checksum(initial), "distinct_observations": distinct,
            "fresh_checks": decisions["fresh_checks"], "insufficient_context_checks": decisions["insufficient_context_checks"],
        }
    return {"root": root, "selected_rule": selected is not None, "regimes": result}


def main():
    from protomind_inquiry_core import InquiryCore

    raw = Path(sys.argv[1]).read_bytes()
    if sha256(raw).hexdigest() != sys.argv[2]:
        raise ValueError("input digest")
    packet = json.loads(raw)
    roots = packet["roots"]
    if not (packet["mode"] == "PREFLIGHT" and roots == [1]
            or packet["mode"] == "DEVELOPMENT" and len(roots) == len(set(roots)) == 24
            and all(type(root) is int and 10**12 <= root < 2**63 for root in roots)):
        raise ValueError("unregistered roots")
    print(json.dumps({"input_sha256": sys.argv[2], "mode": packet["mode"],
                      "roots": [run_root(InquiryCore, root) for root in roots]}, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
