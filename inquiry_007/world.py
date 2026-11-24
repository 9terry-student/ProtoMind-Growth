"""Combinatorial world generator for H-B-INQUIRY-007 (16 / 64 / 256 / 1024 cells, 6 families).

Blind numeric interface: ground-truth sensor roles, laws, actuator permutation,
and distinguishing combinations are NEVER passed to Core.
"""
from dataclasses import dataclass
import hashlib
from random import Random

from world_discovery_b.worlds import stream


def int_to_bits(idx, k):
    return [(idx >> (k - 1 - j)) & 1 for j in range(k)]


def bits_to_int(bits):
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


@dataclass(frozen=True)
class CombinatorialWorld:
    ident: str
    regime: str
    family: str
    n_sensors: int
    n_actions: int
    max_actions: int
    warmup_probes: int
    axes: tuple              # actuator j -> physical sensor index axes[j]
    fail_rates: tuple        # actuator j -> pulse failure probability
    sensor_perm: tuple       # latent role i -> physical sensor index sensor_perm[i]
    roles: tuple             # latent role r -> action index roles[r]
    polarities: tuple        # per-role polarity bit
    unstructured_probs: tuple  # populated only for unstructured_random: tuple of tuples [c][a]

    @property
    def n_contexts(self):
        return 1 << self.n_sensors

    @property
    def n_cells(self):
        return self.n_actions * self.n_contexts

    @classmethod
    def generate(cls, regime_name, regime_cfg, family, ident):
        rng = stream(ident, f"di7-world-{regime_name}-{family}")
        k = int(regime_cfg["n_sensors"])
        n_actions = int(regime_cfg["n_actions"])
        axes = list(range(k))
        rng.shuffle(axes)
        fail_rates = tuple(round(0.06 + 0.08 * rng.random(), 4) for _ in range(k))
        sensor_perm = list(range(k))
        rng.shuffle(sensor_perm)
        roles = list(range(n_actions))
        rng.shuffle(roles)
        polarities = tuple(rng.randrange(2) for _ in range(n_actions))

        unstructured = ()
        if family == "unstructured_random":
            n_ctx = 1 << k
            grid = []
            for _ in range(n_ctx):
                row = []
                for a in range(n_actions):
                    role = roles.index(a)
                    if role == 3:
                        row.append(0.5)
                    else:
                        row.append(0.08 if rng.randrange(2) == 0 else 0.92)
                grid.append(tuple(row))
            unstructured = tuple(grid)

        return cls(
            ident=ident,
            regime=regime_name,
            family=family,
            n_sensors=k,
            n_actions=n_actions,
            max_actions=int(regime_cfg["max_actions"]),
            warmup_probes=int(regime_cfg["warmup_probes"]),
            axes=tuple(axes),
            fail_rates=fail_rates,
            sensor_perm=tuple(sensor_perm),
            roles=tuple(roles),
            polarities=polarities,
            unstructured_probs=unstructured,
        )

    def setup(self, commands, rng):
        """Execute blind physical actuation: reset to 0^K, then apply binary actuator pulses.

        Physical action cost = 1 (reset) + sum(commands) (pulses) + 1 (subsequent probe).
        """
        k = self.n_sensors
        if len(commands) != k or any(type(c) is not int or c not in (0, 1) for c in commands):
            raise ValueError(f"invalid command vector of length {len(commands)} for K={k}")
        context = [0] * k
        events = []
        pulses = 0
        for act_j, fire in enumerate(commands):
            if not fire:
                continue
            pulses += 1
            before = context.copy()
            if rng.random() < self.fail_rates[act_j]:
                status = "PULSE_FAILURE"
            else:
                sensor_idx = self.axes[act_j]
                context[sensor_idx] ^= 1
                status = "EXECUTED"
            events.append({"actuator": act_j, "before": before, "after": context.copy(), "status": status})
        return {
            "reset": [0] * k,
            "commands": list(commands),
            "events": events,
            "realized": context,
            "realized_idx": bits_to_int(context),
            "setup_cost": 1 + pulses,
        }

    def probability(self, context, action):
        """True Bernoulli outcome probability P(Y=1 | context, action). Hidden from Core."""
        if self.family == "iid_null":
            return 0.5
        if self.family == "unstructured_random":
            return self.unstructured_probs[bits_to_int(context)][action]

        role = self.roles.index(action)
        k = self.n_sensors
        z = [context[s] for s in self.sensor_perm]
        pol = self.polarities

        if self.family == "sparse_causal":
            if role == 3:
                return 0.5
            if role == 0:
                bit = z[0] ^ pol[0]
            elif role == 1:
                # Asymmetric implication: (not z1) or z0
                imp = int((1 - z[1]) or z[0])
                bit = imp ^ pol[1]
            else:
                if k >= 4:
                    # Asymmetric disjunction on separate sparse sensors: z2 or (not z3)
                    disj = int(z[2] or (1 - z[3]))
                    bit = disj ^ pol[2]
                else:
                    bit = z[1] ^ pol[2]
            return 0.08 + 0.84 * bit

        if self.family == "competing_aliased":
            if role == 3:
                return 0.5
            if k >= 4:
                if role == 0:
                    # Aliased with z0 on all H(x) <= 1; flips sharply when z1=1 & z2=1
                    bit = (z[0] ^ (z[1] & z[2])) ^ pol[0]
                elif role == 1:
                    # Aliased with z1 on all H(x) <= 1; flips sharply when z0=1 & z3=1
                    bit = (z[1] ^ (z[0] & z[3])) ^ pol[1]
                else:
                    # Aliased with constant 0 on all H(x) <= 1; fires only when z2=1 & z3=1
                    bit = (z[2] & z[3]) ^ pol[2]
            else:
                if role == 0:
                    bit = (z[0] & z[1]) ^ pol[0]
                elif role == 1:
                    bit = (z[0] | z[1]) ^ pol[1]
                else:
                    bit = ((1 - z[0]) & z[1]) ^ pol[2]
            return 0.08 + 0.84 * bit

        if self.family == "conditional_regime":
            if role == 3:
                return 0.5
            if k >= 4:
                if role == 0:
                    # 3-sensor MUX: gate z0 selects z1 vs (1 - z2)
                    out = (1 - z[2]) if z[0] else z[1]
                    bit = out ^ pol[0]
                elif role == 1:
                    # 3-sensor MUX: gate z1 selects z2 vs z3
                    out = z[3] if z[1] else z[2]
                    bit = out ^ pol[1]
                else:
                    if k >= 6:
                        out = (1 - z[5]) if z[3] else z[4]
                    else:
                        out = (1 - z[3]) if z[2] else z[0]
                    bit = out ^ pol[2]
            else:
                if role == 0:
                    out = (1 - z[1]) if z[0] else 0
                    bit = out ^ pol[0]
                elif role == 1:
                    out = z[0] if z[1] else 1
                    bit = out ^ pol[1]
                else:
                    bit = z[0] ^ pol[2]
            return 0.08 + 0.84 * bit

        if self.family == "compositional_multi":
            if k >= 4:
                s0 = z[0] ^ pol[0]
                s1 = z[1] ^ pol[1]
                s2 = z[2] ^ pol[2]
                s3 = z[3] ^ pol[3]
                if role == 0:
                    # Sub-mechanism A (2-sensor parity)
                    return 0.10 + 0.80 * (s0 ^ s1)
                if role == 1:
                    # Sub-mechanism B (single sensor)
                    return 0.10 + 0.80 * s2
                if role == 2:
                    # Graded 3-sensor additive composition: {0.08, 0.36, 0.64, 0.92}
                    return 0.08 + 0.28 * s0 + 0.28 * s1 + 0.28 * s2
                # Role 3: graded 2-sensor additive composition: {0.08, 0.50, 0.92}
                return 0.08 + 0.42 * s2 + 0.42 * s3
            else:
                s0 = z[0] ^ pol[0]
                s1 = z[1] ^ pol[1]
                if role == 0:
                    return 0.10 + 0.80 * s0
                if role == 1:
                    return 0.10 + 0.80 * s1
                if role == 2:
                    return 0.08 + 0.42 * s0 + 0.42 * s1
                return 0.5

        raise ValueError(f"unknown family: {self.family}")

    def true_minimal_mask(self, action):
        """Ground-truth minimal relevant physical sensor tuple for evaluation ONLY (hidden from Core)."""
        if self.family == "iid_null":
            return ()
        role = self.roles.index(action)
        k = self.n_sensors
        sp = self.sensor_perm
        if self.family == "unstructured_random":
            return () if role == 3 else tuple(range(k))
        if self.family == "sparse_causal":
            if role == 3:
                return ()
            if role == 0:
                return (sp[0],)
            if role == 1:
                return tuple(sorted((sp[0], sp[1])))
            return tuple(sorted((sp[2], sp[3]))) if k >= 4 else (sp[1],)
        if self.family == "competing_aliased":
            if role == 3:
                return ()
            if k >= 4:
                if role == 0:
                    return tuple(sorted((sp[0], sp[1], sp[2])))
                if role == 1:
                    return tuple(sorted((sp[0], sp[1], sp[3])))
                return tuple(sorted((sp[2], sp[3])))
            return tuple(sorted((sp[0], sp[1])))
        if self.family == "conditional_regime":
            if role == 3:
                return ()
            if k >= 4:
                if role == 0:
                    return tuple(sorted((sp[0], sp[1], sp[2])))
                if role == 1:
                    return tuple(sorted((sp[1], sp[2], sp[3])))
                if k >= 6:
                    return tuple(sorted((sp[3], sp[4], sp[5])))
                return tuple(sorted((sp[0], sp[2], sp[3])))
            if role in (0, 1):
                return tuple(sorted((sp[0], sp[1])))
            return (sp[0],)
        if self.family == "compositional_multi":
            if k >= 4:
                if role == 0:
                    return tuple(sorted((sp[0], sp[1])))
                if role == 1:
                    return (sp[2],)
                if role == 2:
                    return tuple(sorted((sp[0], sp[1], sp[2])))
                return tuple(sorted((sp[2], sp[3])))
            if role == 0:
                return (sp[0],)
            if role == 1:
                return (sp[1],)
            if role == 2:
                return tuple(sorted((sp[0], sp[1])))
            return ()
        raise ValueError(self.family)

    def discoverable_actions(self):
        return [a for a in range(self.n_actions) if len(self.true_minimal_mask(a)) > 0]

    def outcome(self, context, action, rng):
        return int(rng.random() < self.probability(context, action))

    def true_prob_grid(self):
        """Return [n_contexts][n_actions] ground-truth probabilities for evaluation ONLY."""
        return [
            [self.probability(int_to_bits(c, self.n_sensors), a) for a in range(self.n_actions)]
            for c in range(self.n_contexts)
        ]

    def holdout_panel(self, draws=16, prefix="di7"):
        """Independent holdout Bernoulli draws over all 4 * 2^K cells."""
        rng = stream(self.ident, f"{prefix}-holdout-{self.regime}")
        panel = []
        for c in range(self.n_contexts):
            ctx = int_to_bits(c, self.n_sensors)
            row = []
            for a in range(self.n_actions):
                p = self.probability(ctx, a)
                ones = sum(1 for _ in range(draws) if rng.random() < p)
                row.append({"truth": p, "ones": ones, "draws": draws})
            panel.append(row)
        return panel

    def warmup_commands(self, step):
        """Deterministic blind low-weight warmup command vector (no knowledge of axes or family)."""
        k = self.n_sensors
        cmd = [0] * k
        if step < k:
            cmd[step] = 1
        elif step < 2 * k:
            cmd[step - k] = 1
        else:
            # Deterministic blind hash over step only (same across all worlds/arms of same K)
            idx = step % (k + 1)
            if idx < k:
                cmd[idx] = 1
        return cmd
