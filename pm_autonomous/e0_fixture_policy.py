"""Fixed public policy used only by the E0 synthetic interface fixture."""

import hashlib
import json
import sys


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def policy(packet):
    stage = packet["stage"]
    if stage == "diagnose":
        return {"ambiguity": packet["public"]["observation"]["ambiguity"]}
    if stage == "generate":
        if packet["diagnosis"]["ambiguity"] == 0:
            return {"status": "ABANDONED", "reason": "NO_AMBIGUITY"}
        question = {"candidate": "probe_left", "prediction": [0, 1]}
        prior = packet["public"]["prior_question"]
        return {"status": "GENERATED", "question": question,
                "duplicate_of": digest(prior) if prior == question else None}
    if stage == "act":
        actions = packet["public"]["candidates"]
        if packet["selection"] == "UNIFORM_INDEX":
            action = actions[packet["public"]["stream"]["draw"] % len(actions)]
        elif packet["selection"] == "DIRECT_ERROR":
            action = max(actions, key=lambda name: packet["public"]["observation"]["prediction_error"][name])
        elif packet["question"] is None:
            action = actions[0]
        else:
            action = packet["question"]["candidate"]
        return {"action": action, "consumed_input_sha256": digest(packet)}
    if stage == "reuse":
        action = packet["rule"]["action"] if packet["rule"] else packet["followup"]["candidates"][0]
        return {"action": action, "consumed_input_sha256": digest(packet)}
    raise ValueError("unknown synthetic role stage")


with open(sys.argv[1], encoding="utf-8") as packet_file:
    raw = packet_file.read()
print(json.dumps({"input_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                  "result": policy(json.loads(raw))}, sort_keys=True))
