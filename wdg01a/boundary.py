"""Strict learner ingress and durable-report data without secret values."""
from .common import check, digest

LANES = ("data", "prompts", "teacher_signals", "rewards", "model_initialization",
         "memory", "training_loss", "evaluation_path")
SOURCE = "PUBLIC_ENVIRONMENT"
DISABLED = "DISABLED"


class LeakageRejected(ValueError):
    def __init__(self, channel, envelope):
        self.evidence = {"status": "LEAKAGE_REJECTED", "channel": channel,
                         "rejected_input_sha256": digest(envelope)}
        super().__init__(f"learner ingress rejected: {channel}")


def bit(value):
    return type(value) is int and value in (0, 1)


def valid_message(message):
    return (type(message) is dict and set(message) == {"observation", "actions", "tick"}
            and type(message["tick"]) is int and 0 <= message["tick"] <= 16
            and type(message["observation"]) is list and 1 <= len(message["observation"]) <= 2
            and all(bit(x) for x in message["observation"])
            and type(message["actions"]) is list and message["actions"] == [0, 1]
            and all(bit(x) for x in message["actions"]))


def public_payload(envelope):
    if type(envelope) is not dict or set(envelope) != set(LANES):
        raise LeakageRejected("UNKNOWN_CHANNEL", envelope)
    for channel in LANES:
        source = envelope[channel]
        if channel == "data":
            allowed = type(source) is dict and set(source) == {"origin", "value"} and (
                source["origin"] == SOURCE and valid_message(source["value"]))
        else:
            allowed = source == {"origin": DISABLED, "value": None}
        if not allowed:
            raise LeakageRejected(channel, envelope)
    return envelope["data"]["value"]


def envelope(message):
    return {channel: {"origin": SOURCE, "value": message} if channel == "data"
            else {"origin": DISABLED, "value": None} for channel in LANES}


def action_from_learner(reply, actions):
    check(type(reply) is dict and set(reply) == {"action"} and bit(reply["action"])
          and reply["action"] in actions, "invalid learner action")
    return reply["action"]
