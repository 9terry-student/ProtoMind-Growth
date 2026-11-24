"""External 8-family world generator for H-B-INQUIRY-015. Never exposed to the learner."""
from dataclasses import dataclass
import math

from inquiry_010.world import bit, relation
from world_discovery_b.worlds import stream


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def nonadditive_3bit(rng):
    """3-bit Boolean table guaranteed non-additive (high 3-way/2-way XOR interaction)."""
    # Use parity/XOR over (f, g, b2) plus a random non-degenerate 2-bit shift so linear logit cannot fit
    flip = rng.randrange(2)
    mode = rng.randrange(3)
    tbl = []
    for idx in range(8):
        f = (idx >> 2) & 1
        g = (idx >> 1) & 1
        b2 = idx & 1
        if mode == 0:
            val = (f ^ g ^ b2) ^ flip
        elif mode == 1:
            val = ((f ^ g) if b2 == 0 else (1 - (f ^ g))) ^ flip
        else:
            val = ((f & g) ^ b2) ^ flip
        tbl.append(val)
    return tuple(tbl)


@dataclass(frozen=True)
class World15:
    ident: str
    family: str
    axes: tuple
    sources: tuple
    alternate: tuple
    target_maps: tuple
    raw_indep_maps: tuple
    extrap_weights: tuple
    extrap_weights_a3: tuple
    nonadd_tables: tuple
    extrap_triple: tuple
    sealed: tuple
    true_extrap_contexts: tuple

    @classmethod
    def generate(cls, ident, family, nsealed=20):
        rng = stream(ident, "di15-physical")
        axes = list(range(6))
        rng.shuffle(axes)
        first, second = relation(rng), relation(rng)
        alternate = relation(rng)
        while alternate == first:
            alternate = relation(rng)
        targets = (relation(rng), relation(rng), relation(rng))
        while targets[1] == targets[2]:
            targets = (targets[0], targets[1], relation(rng))
        raw_indep_maps = (relation(rng), relation(rng))
        while raw_indep_maps[0] == raw_indep_maps[1]:
            raw_indep_maps = (raw_indep_maps[0], relation(rng))

        signs2 = tuple(1 if rng.randrange(2) else -1 for _ in range(3))
        signs3 = tuple(1 if rng.randrange(2) else -1 for _ in range(3))
        extrap_weights = tuple(1.4 * s for s in signs2)
        extrap_weights_a3 = tuple(1.4 * s for s in signs3)
        nonadd_tables = (nonadditive_3bit(rng), nonadditive_3bit(rng))

        # Group contexts by phase-1 true (f1, g1, b2) triple
        a, b, c, d, e, _ = axes
        triple_groups = {}
        for x in range(64):
            f1 = alternate[2 * bit(x, a) + bit(x, b)]
            g1 = second[2 * bit(x, c) + bit(x, d)]
            b2 = bit(x, e)
            triple_groups.setdefault((f1, g1, b2), []).append(x)

        def triple_score(item):
            (f1, g1, b2), xs = item
            logit = extrap_weights[0] * (2 * f1 - 1) + extrap_weights[1] * (2 * g1 - 1) + extrap_weights[2] * (2 * b2 - 1)
            in_range = 4 <= len(xs) <= 8
            return (1 if in_range else 0, abs(logit), len(xs), (f1, g1, b2))

        extrap_triple, extrap_xs = max(triple_groups.items(), key=triple_score)

        keys = list(range(64))
        stream(ident, "di15-split").shuffle(keys)
        if family in ("additive_comp", "mixed_comp"):
            held = list(extrap_xs)
            rem = [x for x in keys if x not in held]
            sealed = tuple(sorted(held + rem[: nsealed - len(held)]))
            true_extrap_contexts = tuple(sorted(held))
        else:
            sealed = tuple(sorted(keys[:nsealed]))
            true_extrap_contexts = ()

        return cls(
            ident=ident,
            family=family,
            axes=tuple(axes),
            sources=(first, second),
            alternate=alternate,
            target_maps=targets,
            raw_indep_maps=raw_indep_maps,
            extrap_weights=extrap_weights,
            extrap_weights_a3=extrap_weights_a3,
            nonadd_tables=nonadd_tables,
            extrap_triple=extrap_triple,
            sealed=sealed,
            true_extrap_contexts=true_extrap_contexts,
        )

    @property
    def live(self):
        return [x for x in range(64) if x not in self.sealed]

    def factors(self, x, phase):
        a, b, c, d, _, _ = self.axes
        primary = self.alternate if phase == 1 else self.sources[0]
        return primary[2 * bit(x, a) + bit(x, b)], self.sources[1][2 * bit(x, c) + bit(x, d)]

    def phase0_target_prob(self, x, action):
        f0, g0 = self.factors(x, 0)
        sub = 0 if action == 2 else 1 + bit(x, self.axes[4])
        return 0.06 + 0.88 * self.target_maps[sub][2 * f0 + g0]

    def remapped_target_prob(self, x, action):
        f1, g1 = self.factors(x, 1)
        sub = 0 if action == 2 else 1 + bit(x, self.axes[4])
        return 0.06 + 0.88 * self.target_maps[sub][2 * f1 + g1]

    def additive_prob(self, x, weights):
        f1, g1 = self.factors(x, 1)
        b2 = bit(x, self.axes[4])
        z = weights[0] * (2 * f1 - 1) + weights[1] * (2 * g1 - 1) + weights[2] * (2 * b2 - 1)
        return sigmoid(z)

    def nonadd_prob(self, x, tbl):
        f1, g1 = self.factors(x, 1)
        b2 = bit(x, self.axes[4])
        return 0.06 + 0.88 * tbl[4 * f1 + 2 * g1 + b2]

    def probability(self, x, action, phase):
        # Source actions a=0, 1
        if action < 2:
            if self.family == "missing_source" and action == 1:
                return 0.5  # Unlearnable IID noise source in BOTH phase 0 and phase 1
            f, g = self.factors(x, phase)
            return 0.07 + 0.86 * (f, g)[action]

        # Phase 0 targets
        if phase == 0:
            if self.family == "missing_source":
                f0, _ = self.factors(x, 0)
                b_raw = bit(x, self.axes[2]) if action == 2 else bit(x, self.axes[4])
                return 0.06 + 0.88 * self.target_maps[0 if action == 2 else 1][2 * f0 + b_raw]
            return self.phase0_target_prob(x, action)

        # Phase 1 targets across all 8 distinct falsification families
        if self.family == "true_iid_null":
            return 0.5
        if self.family == "additive_comp":
            return self.additive_prob(x, self.extrap_weights if action == 2 else self.extrap_weights_a3)
        if self.family == "nonadditive_comp":
            return self.nonadd_prob(x, self.nonadd_tables[action - 2])
        if self.family == "mixed_comp":
            if action == 2:
                return self.additive_prob(x, self.extrap_weights)
            return self.nonadd_prob(x, self.nonadd_tables[1])
        if self.family == "partial_scope":
            exc = bit(x, self.axes[5])
            if action == 2:
                return self.phase0_target_prob(x, action) if exc == 0 else self.remapped_target_prob(x, action)
            return self.remapped_target_prob(x, action) if exc == 0 else self.phase0_target_prob(x, action)
        if self.family == "missing_source":
            f1, _ = self.factors(x, 1)
            b2 = bit(x, self.axes[2])
            b4 = bit(x, self.axes[4])
            if action == 2:
                z = self.extrap_weights[0] * (2 * f1 - 1) + self.extrap_weights[1] * (2 * b2 - 1)
                return sigmoid(z)
            return 0.06 + 0.88 * self.target_maps[1][2 * f1 + b4]
        if self.family == "source_shift":
            return self.remapped_target_prob(x, action) if action == 2 else self.phase0_target_prob(x, action)
        if self.family == "independent_raw":
            e, f_bit = self.axes[4], self.axes[5]
            return 0.06 + 0.88 * self.raw_indep_maps[action - 2][2 * bit(x, e) + bit(x, f_bit)]
        raise ValueError(f"unknown family: {self.family}")
