"""Evaluator-side simulator. Functions receive domain-separated seeded RNG streams."""
from dataclasses import dataclass

from world_discovery_b.worlds import stream


@dataclass(frozen=True)
class World:
    family: str
    ident: str
    order: tuple
    sign: int

    @classmethod
    def generate(cls, family, ident):
        rng = stream(ident, "ri2-mechanism")
        order = list(range(4))
        rng.shuffle(order)
        return cls(family, ident, tuple(order), rng.randrange(2))

    def setup(self, request, rng):
        # Use the same number of random draws on every trial across policy arms.
        cue = rng.choice(((0, 0), (0, 1), (1, 0)))
        setting = rng.randrange(5)
        meter = rng.randrange(2)
        if request is None:
            return [*cue, setting, meter]
        if self.family == "actuator" and request[2:] == [3, 1]:
            # Meter 1 can occur spontaneously under setting 3 but does not survive a commanded reset.
            return [*request[:3], 0]
        return list(request)

    def probability(self, context, action):
        left, right, setting, meter = context
        if self.family == "iid_null":
            return 0.5
        role = self.order.index(action)
        if role == 3:
            return 0.5
        if role == 2:
            return 0.15 + 0.7 * meter
        if self.family == "parity":
            state = left ^ right
        elif self.family == "actuator":
            # Hidden latch in this scope is regenerated independently per probe.
            if left == 1 and setting == 4:
                return 0.5
            state = (setting in (1, 3)) and right
        else:
            raise ValueError(self.family)
        return 0.06 + 0.88 * (state ^ self.sign ^ role)

    def observe(self, context, action, rng):
        # Independent draws are consumed even when the hidden latch does not matter to this probe.
        latch, uniform = rng.randrange(2), rng.random()
        if self.family == "actuator" and context[0] == 1 and context[2] == 4 and action in self.order[:2]:
            return int(uniform < 0.06 + 0.88 * latch)
        return int(uniform < self.probability(context, action))

    def readout_inputs(self):
        return [[1, 1, setting, meter] for setting in range(5) for meter in range(2)]
