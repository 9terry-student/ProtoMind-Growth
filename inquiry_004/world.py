"""Environment-side device for H-B-INQUIRY-004. Policy sees only numeric transitions and bits."""
from dataclasses import dataclass

from world_discovery_b.worlds import stream

CONDITIONS = [(x, y, 0, 0) for x in range(2) for y in range(2)]
JOINT = (1, 1, 0, 0)


@dataclass(frozen=True)
class World:
    ident: str
    family: str
    law: str
    access_mode: str
    axes: tuple
    roles: tuple
    polarity: int

    @classmethod
    def generate(cls, family, ident):
        rng = stream(ident, "di4-device")
        axes, roles = list(range(2)), list(range(4))
        rng.shuffle(axes)
        rng.shuffle(roles)
        polarity = rng.randrange(2)
        idx = int(ident[-2:])
        if family == "iid_null":
            law = "null"
        else:
            law = "parity" if idx % 2 == 1 else "joint"
        if family in ("open_learnable", "mixed_noise", "iid_null"):
            access_mode = "OPEN"
        elif family == "blocked":
            access_mode = "BLOCKED"
        elif family == "low_prob":
            access_mode = "LOW_PROB"
        elif family == "drifting":
            access_mode = "BLOCKED_TO_OPEN" if idx <= 2 else "OPEN_TO_BLOCKED"
        else:
            raise ValueError(f"unknown family: {family}")
        return cls(ident, family, law, access_mode, tuple(axes), tuple(roles), polarity)

    def is_joint_blocked(self, step):
        if self.access_mode == "BLOCKED":
            return True
        if self.access_mode == "BLOCKED_TO_OPEN":
            return step < 120
        if self.access_mode == "OPEN_TO_BLOCKED":
            return step >= 120
        return False

    def true_joint_reachability(self, step):
        if self.is_joint_blocked(step):
            return 0.0
        base = (1.0 - 0.10) * (1.0 - 0.16)
        if self.access_mode == "LOW_PROB":
            return base * 0.30
        return base

    def setup(self, commands, step, rng):
        """Reset, then execute the two sealed commands with step-indexed physical access."""
        context = [0, 0, 0, 0]
        events = []
        for command in commands:
            before = context.copy()
            u = rng.random()
            v = rng.random()
            status = "IDLE"
            if command:
                axis = self.axes[command - 1]
                trial = context.copy()
                trial[axis] ^= 1
                if tuple(trial) == JOINT and self.is_joint_blocked(step):
                    status = "INTERLOCK"
                elif u < (0.10 if command == 1 else 0.16):
                    status = "PULSE_FAILURE"
                elif tuple(trial) == JOINT and self.access_mode == "LOW_PROB" and v >= 0.30:
                    status = "LOW_PROB_MISS"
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
        pattern = (left ^ right) if self.law == "parity" else (left & right)
        if self.family == "mixed_noise":
            if role == 0:
                return 0.06 + 0.88 * (pattern ^ self.polarity)
            if role == 1:
                return 0.18 + 0.64 * left
            return 0.5
        if role == 3:
            return 0.5
        if role == 2:
            return 0.18 + 0.64 * left
        return 0.06 + 0.88 * (pattern ^ self.polarity ^ role)

    def outcome(self, context, action, rng):
        return int(rng.random() < self.probability(context, action))

    def score_grid(self):
        return [[*x[:2], 1, 1] for x in CONDITIONS]

    def discoverable_actions(self):
        if self.family == "iid_null":
            return []
        if self.family == "mixed_noise":
            return [self.roles[0], self.roles[1]]
        return [self.roles[0], self.roles[1], self.roles[2]]

    def joint_discoverable_actions(self):
        if self.family == "iid_null" or self.access_mode == "BLOCKED":
            return []
        if self.family == "mixed_noise":
            return [self.roles[0], self.roles[1]]
        return [self.roles[0], self.roles[1], self.roles[2]]
