"""Evaluator-side generator. The Core worker never imports this module."""
from dataclasses import dataclass
from hashlib import sha256
from random import Random


def stream(world_id, purpose):
    return Random(int.from_bytes(sha256(f"{world_id}/{purpose}".encode()).digest(), "big"))


@dataclass(frozen=True)
class World:
    kind: str
    world_id: str
    order: tuple
    cue_axis: int
    polarity: int

    @classmethod
    def generate(cls, kind, world_id):
        rng = stream(world_id, "oracle-v1")
        order = list(range(4))
        rng.shuffle(order)
        return cls(kind, world_id, tuple(order), rng.randrange(2), rng.randrange(2))

    def probability(self, context, action):
        left, right, previous_action, previous_bit = context
        if self.kind == "iid_null":
            return 0.5
        role = self.order.index(action)
        cue = (left, right)[self.cue_axis]
        if role == 3:
            return 0.5
        if role == 2:
            return 0.5 if previous_action == 4 else 0.10 + 0.80 * previous_bit
        if self.kind == "context_gate":
            signal = cue ^ self.polarity ^ role
        elif self.kind == "history_switch":
            prior_role = self.order.index(previous_action) if previous_action != 4 else 3
            signal = (int(prior_role in (0, 2)) & cue) ^ self.polarity ^ role
        else:
            raise ValueError(self.kind)
        return 0.06 + 0.88 * signal

    def training_inputs(self, steps):
        rng = stream(self.world_id, "cues-v1")
        cue_pairs = ((0, 0), (0, 1), (1, 0))
        return [rng.choice(cue_pairs) for _ in range(steps)]

    def outcome(self, context, action, uniform):
        return int(uniform < self.probability(context, action))

    def future_inputs(self):
        # A new cue conjunction, paired with the complete noninitial history grid.
        return [[1, 1, action, bit] for action in range(4) for bit in range(2)]

    def warmup(self):
        rng = stream(self.world_id, "warmup-v1")
        order = list(range(4))
        rng.shuffle(order)
        return order

    def reset_context(self):
        return 4, 0
