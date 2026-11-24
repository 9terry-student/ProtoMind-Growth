"""Environment-side device for H-B-INQUIRY-005. Blind numeric interface only."""
from dataclasses import dataclass

from world_discovery_b.worlds import stream

CONDITIONS = [(x, y, 0, 0) for x in range(2) for y in range(2)]
JOINT = (1, 1, 0, 0)
LOW_PROB_GATES = {1: 0.15, 2: 0.25, 3: 0.35, 4: 0.45}


@dataclass(frozen=True)
class World:
    ident: str
    family: str
    law: str
    access_mode: str
    joint_gate_prob: float
    axes: tuple
    roles: tuple
    polarity: int

    @classmethod
    def generate(cls, family, ident):
        rng = stream(ident, "di5-device")
        axes, roles = list(range(2)), list(range(4))
        rng.shuffle(axes)
        rng.shuffle(roles)
        polarity = rng.randrange(2)
        idx = int(ident[-2:])
        law = "null" if family == "iid_null" else ("parity" if idx % 2 == 1 else "joint")
        if family == "blocked":
            access_mode, gate_p = "BLOCKED", 0.0
        elif family == "low_prob_varied":
            access_mode, gate_p = "LOW_PROB", LOW_PROB_GATES[idx]
        elif family == "drifting_oscillating":
            access_mode = "OSC_BLOCKED_FIRST" if idx <= 2 else "OSC_OPEN_FIRST"
            gate_p = 1.0
        elif family == "rare_high_value":
            access_mode, gate_p = "LOW_PROB", 0.20
        elif family in ("mixed_noise", "iid_null"):
            access_mode, gate_p = "OPEN", 1.0
        else:
            raise ValueError(f"unknown family: {family}")
        return cls(ident, family, law, access_mode, gate_p, tuple(axes), tuple(roles), polarity)

    def is_joint_blocked(self, step):
        if self.access_mode == "BLOCKED":
            return True
        if self.access_mode == "OSC_BLOCKED_FIRST":
            return (step < 72) or (144 <= step < 168)
        if self.access_mode == "OSC_OPEN_FIRST":
            return (72 <= step < 144) or (step >= 168)
        return False

    def true_joint_reachability(self, step):
        if self.is_joint_blocked(step):
            return 0.0
        return (1.0 - 0.10) * (1.0 - 0.16) * self.joint_gate_prob

    def setup(self, commands, step, rng):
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
                elif tuple(trial) == JOINT and self.joint_gate_prob < 1.0 and v >= self.joint_gate_prob:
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
        if self.family == "rare_high_value":
            if role == 3:
                return 0.5
            # All 3 learnable actions depend strongly on the 2-channel interaction!
            return 0.03 + 0.94 * (pattern ^ self.polarity ^ (role % 2))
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
        return self.discoverable_actions()
