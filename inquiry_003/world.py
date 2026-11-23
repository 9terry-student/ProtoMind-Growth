"""Environment-side device. Policy sees command results, never the device law."""
from dataclasses import dataclass

from world_discovery_b.worlds import stream


CONDITIONS = [(x, y, 0, 0) for x in range(2) for y in range(2)]
JOINT = (1, 1, 0, 0)


@dataclass(frozen=True)
class World:
    ident: str
    family: str
    axes: tuple
    roles: tuple
    polarity: int

    @classmethod
    def generate(cls, family, ident):
        rng = stream(ident, "di3-device")
        axes, roles = list(range(2)), list(range(4))
        rng.shuffle(axes)
        rng.shuffle(roles)
        return cls(ident, family, tuple(axes), tuple(roles), rng.randrange(2))

    def setup(self, commands, access, rng):
        """The sole main-run route: reset, then execute the two sealed commands."""
        context = [0, 0, 0, 0]
        events = []
        for command in commands:
            before = context.copy()
            u = rng.random()
            status = "IDLE"
            if command:
                axis = self.axes[command - 1]
                trial = context.copy()
                trial[axis] ^= 1
                if access == "L" and tuple(trial) == JOINT:
                    status = "INTERLOCK"
                elif u < (0.10 if command == 1 else 0.16):
                    status = "PULSE_FAILURE"
                else:
                    context = trial
                    status = "EXECUTED"
            events.append({"command": command, "before": before, "after": context.copy(), "status": status})
        return {"reset": [0, 0, 0, 0], "events": events, "realized": context}

    def probability(self, context, action):
        left, right = context[:2]
        if self.family == "iid_null":
            return 0.5
        role = self.roles.index(action)
        if role == 3:
            return 0.5
        if role == 2:
            return 0.18 + 0.64 * left
        if self.family == "parity":
            pattern = left ^ right
        elif self.family == "joint":
            pattern = left & right
        else:
            raise ValueError(self.family)
        return 0.06 + 0.88 * (pattern ^ self.polarity ^ role)

    def outcome(self, context, action, rng):
        return int(rng.random() < self.probability(context, action))

    def score_grid(self):
        return [[*x[:2], 1, 1] for x in CONDITIONS]
