"""Environment generator for H-B-INQUIRY-008: 6-sensor (64 ctx x 4 act = 256 cells)
with a pre-fixed, physically blocked shared sealed holdout panel (16 ctx = 64 cells)
and 7 independent falsification world families.

Ground-truth laws, sensor permutations, shift timing, and holdout list are NEVER passed to Core.
"""
from dataclasses import dataclass
import numpy as np

from world_discovery_b.worlds import stream


def int_to_bits(idx, k=6):
    return [(idx >> (k - 1 - j)) & 1 for j in range(k)]


def bits_to_int(bits):
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


@dataclass(frozen=True)
class RepresentationWorld:
    ident: str
    family: str
    n_sensors: int
    n_actions: int
    max_actions: int
    warmup_probes: int
    shift_action: int           # used only for regime_revision
    axes: tuple                 # actuator j -> physical sensor axes[j]
    fail_rates: tuple           # actuator j -> pulse failure prob
    sensor_perm: tuple          # latent sensor role i -> physical sensor sensor_perm[i]
    roles: tuple                # latent action role r -> action index roles[r]
    polarities: tuple           # per-role polarity
    sealed_contexts: tuple      # 16 sorted context indices strictly blocked from live probing
    unstructured_probs: tuple   # only for unstructured_random

    @property
    def n_contexts(self):
        return 1 << self.n_sensors

    @property
    def n_cells(self):
        return self.n_actions * self.n_contexts

    @property
    def sealed_set(self):
        return set(self.sealed_contexts)

    @property
    def live_contexts(self):
        s = self.sealed_set
        return [c for c in range(self.n_contexts) if c not in s]

    @classmethod
    def generate(cls, family, ident, world_spec):
        rng = stream(ident, f"di8-world-{family}")
        k = int(world_spec["n_sensors"])
        n_actions = int(world_spec["n_actions"])
        n_ctx = 1 << k
        max_actions = int(world_spec["max_actions"])
        warmup_probes = int(world_spec["warmup_probes"])
        shift_action = int(round(max_actions * float(world_spec["shift_action_fraction"])))

        axes = list(range(k))
        rng.shuffle(axes)
        fail_rates = tuple(round(0.05 + 0.07 * rng.random(), 4) for _ in range(k))
        sensor_perm = list(range(k))
        rng.shuffle(sensor_perm)
        roles = list(range(n_actions))
        rng.shuffle(roles)
        polarities = tuple(rng.randrange(2) for _ in range(n_actions))

        # Select 16 sealed holdout contexts stratified by Hamming weight (NEVER include all-zero or 1-bit warmup anchors)
        # Exclude Hamming weight 0 and 1 (7 contexts) so warmup is never blocked, draw 16 balanced from weight >= 2
        candidates_by_w = {}
        for c in range(n_ctx):
            w = bin(c).count("1")
            if w >= 2:
                candidates_by_w.setdefault(w, []).append(c)
        sealed = []
        # Stratified draw: weight 2 (4), weight 3 (5), weight 4 (4), weight 5+6 (3) -> 16 contexts
        quotas = [(2, 4), (3, 5), (4, 4)]
        for w, q in quotas:
            pool = list(candidates_by_w[w])
            rng.shuffle(pool)
            sealed.extend(pool[:q])
        high_pool = list(candidates_by_w.get(5, [])) + list(candidates_by_w.get(6, []))
        rng.shuffle(high_pool)
        sealed.extend(high_pool[:3])
        sealed = tuple(sorted(sealed))
        assert len(sealed) == int(world_spec["n_sealed_holdout_contexts"])

        unstructured = ()
        if family == "unstructured_random":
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
            family=family,
            n_sensors=k,
            n_actions=n_actions,
            max_actions=max_actions,
            warmup_probes=warmup_probes,
            shift_action=shift_action,
            axes=tuple(axes),
            fail_rates=fail_rates,
            sensor_perm=tuple(sensor_perm),
            roles=tuple(roles),
            polarities=polarities,
            sealed_contexts=sealed,
            unstructured_probs=unstructured,
        )

    def setup(self, commands, rng):
        """Blind physical actuation. If realized context is in sealed holdout panel,
        block probing (SEALED_BLOCKED) so zero holdout outcome is ever revealed.
        """
        k = self.n_sensors
        if len(commands) != k or any(type(c) is not int or c not in (0, 1) for c in commands):
            raise ValueError(f"invalid command vector for K={k}")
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
        c_idx = bits_to_int(context)
        sealed_blocked = c_idx in self.sealed_set
        return {
            "reset": [0] * k,
            "commands": list(commands),
            "events": events,
            "realized": context,
            "realized_idx": c_idx,
            "setup_cost": 1 + pulses,
            "sealed_blocked": sealed_blocked,
        }

    def probability(self, context, action, used_actions=None):
        """True Bernoulli outcome probability. Hidden from Core.
        For regime_revision: used_actions=None evaluates POST-SHIFT truth (evaluation target).
        """
        if self.family == "iid_null":
            return 0.5
        if self.family == "unstructured_random":
            return self.unstructured_probs[bits_to_int(context)][action]

        role = self.roles.index(action)
        z = [context[s] for s in self.sensor_perm]
        pol = self.polarities

        if self.family == "low_order_fixed":
            if role == 3:
                return 0.5
            if role == 0:
                bit = z[0] ^ pol[0]
            elif role == 1:
                bit = int((1 - z[1]) or z[0]) ^ pol[1]
            else:
                bit = int(z[2] and (1 - z[3])) ^ pol[2]
            return 0.08 + 0.84 * bit

        if self.family == "high_order_interaction":
            if role == 3:
                return 0.5
            if role == 0:
                # 4-sensor DNF: (z0 & z1) | (z2 & z3) — non-expressible by order <= 2
                out = int((z[0] and z[1]) or (z[2] and z[3]))
                bit = out ^ pol[0]
            elif role == 1:
                # 4-sensor 2-level cascade: if (z0 & z1) then z2 else (1 - z3)
                out = z[2] if (z[0] and z[1]) else (1 - z[3])
                bit = out ^ pol[1]
            else:
                # 4-sensor hierarchical veto: z1 & (z2 | z4) & (1 - z5)
                out = int(z[1] and (z[2] or z[4]) and (1 - z[5]))
                bit = out ^ pol[2]
            return 0.08 + 0.84 * bit

        if self.family == "conditional_regime_deep":
            if role == 3:
                return 0.5
            if role == 0:
                # 4-sensor depth-3 conditional cascade: if z0==0: z1 else (if z2==0: z3 else 1-z4)
                out = z[1] if z[0] == 0 else (z[3] if z[2] == 0 else (1 - z[4]))
                bit = out ^ pol[0]
            elif role == 1:
                # 4-sensor conditional interaction: if z1==0: (z2 & z3) else (1 - z4)
                out = int(z[2] and z[3]) if z[1] == 0 else (1 - z[4])
                bit = out ^ pol[1]
            else:
                # 3-sensor conditional switch: if z0==1: z4 else z5
                out = z[4] if z[0] == 1 else z[5]
                bit = out ^ pol[2]
            return 0.08 + 0.84 * bit

        if self.family == "compositional_reuse":
            # Latent sub-mechanisms:
            # R_A (3 sensors): if z0==1 then z1 else z2
            r_a = z[1] if z[0] == 1 else z[2]
            # R_B (2 sensors): z3 & (1 - z4)
            r_b = int(z[3] and (1 - z[4]))
            if role == 0:
                bit = r_a ^ pol[0]
            elif role == 1:
                bit = r_b ^ pol[1]
            elif role == 2:
                # 5-sensor recomposition R_A XOR R_B -> depth-2 if reusing verified (R_A, R_B)!
                bit = (r_a ^ r_b) ^ pol[2]
            else:
                # 5-sensor recomposition R_A OR R_B -> depth-2 if reusing verified (R_A, R_B)!
                bit = int(r_a or r_b) ^ pol[3]
            return 0.08 + 0.84 * bit

        if self.family == "regime_revision":
            pre_shift = (used_actions is not None) and (used_actions < self.shift_action)
            if role == 3:
                return 0.5
            if pre_shift:
                if role == 0:
                    bit = z[0] ^ pol[0]
                elif role == 1:
                    bit = z[1] ^ pol[1]
                else:
                    bit = z[2] ^ pol[2]
            else:
                # Hidden structural revision on roles 0 and 1; role 2 stays invariant
                if role == 0:
                    # Adds conditional override on z3
                    out = (1 - z[0]) if z[3] == 1 else z[0]
                    bit = out ^ pol[0]
                elif role == 1:
                    # Shifts to conditional regime on z4 -> z2 vs (1 - z1)
                    out = z[2] if z[4] == 1 else (1 - z[1])
                    bit = out ^ pol[1]
                else:
                    bit = z[2] ^ pol[2]
            return 0.08 + 0.84 * bit

        raise ValueError(f"unknown family: {self.family}")

    def outcome(self, context, action, rng, used_actions=None):
        return int(rng.random() < self.probability(context, action, used_actions=used_actions))

    def true_prob_grid(self, used_actions=None):
        return [
            [self.probability(int_to_bits(c, self.n_sensors), a, used_actions=used_actions) for a in range(self.n_actions)]
            for c in range(self.n_contexts)
        ]

    def true_semantic_sensors(self, action):
        """Exact set of physical sensors that functionally affect probability(context, action)
        under evaluation (post-shift) truth.
        """
        grid = self.true_prob_grid(used_actions=None)
        deps = []
        for s in range(self.n_sensors):
            bit_mask = 1 << (self.n_sensors - 1 - s)
            max_diff = max(abs(grid[c][action] - grid[c ^ bit_mask][action]) for c in range(self.n_contexts))
            if max_diff >= 0.10:
                deps.append(s)
        return tuple(deps)

    def discoverable_actions(self):
        return [a for a in range(self.n_actions) if len(self.true_semantic_sensors(a)) > 0]

    def sealed_holdout_panel(self, draws=16, prefix="di8"):
        """Independent Bernoulli draws strictly on the 16 shared sealed holdout contexts."""
        rng = stream(self.ident, f"{prefix}-sealed-holdout")
        panel = {}
        for c in self.sealed_contexts:
            ctx = int_to_bits(c, self.n_sensors)
            row = []
            for a in range(self.n_actions):
                p = self.probability(ctx, a, used_actions=None)
                ones = sum(1 for _ in range(draws) if rng.random() < p)
                row.append({"truth": p, "ones": ones, "draws": draws})
            panel[c] = row
        return panel

    def full_holdout_panel(self, draws=16, prefix="di8"):
        """Independent Bernoulli draws over all 64 contexts (sealed panel uses exact same RNG stream)."""
        sealed = self.sealed_holdout_panel(draws=draws, prefix=prefix)
        rng_live = stream(self.ident, f"{prefix}-live-eval")
        full = []
        for c in range(self.n_contexts):
            if c in sealed:
                full.append(sealed[c])
            else:
                ctx = int_to_bits(c, self.n_sensors)
                row = []
                for a in range(self.n_actions):
                    p = self.probability(ctx, a, used_actions=None)
                    ones = sum(1 for _ in range(draws) if rng_live.random() < p)
                    row.append({"truth": p, "ones": ones, "draws": draws})
                full.append(row)
        return full
