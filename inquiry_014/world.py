"""External world generator for H-B-INQUIRY-014. Never exposed to the staged learner."""
from dataclasses import dataclass
import math

from inquiry_010.world import bit, relation
from world_discovery_b.worlds import stream


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


@dataclass(frozen=True)
class World14:
    ident: str
    family: str
    axes: tuple
    sources: tuple
    alternate: tuple
    target_maps: tuple
    extrap_weights: tuple
    extrap_triple: tuple
    sealed: tuple
    extrap_contexts: tuple

    @classmethod
    def generate(cls, ident, family, nsealed=20):
        rng = stream(ident, "di14-physical")
        axes = list(range(6))
        rng.shuffle(axes)
        first, second = relation(rng), relation(rng)
        alternate = relation(rng)
        while alternate == first:
            alternate = relation(rng)
        targets = (relation(rng), relation(rng), relation(rng))
        while targets[1] == targets[2]:
            targets = (targets[0], targets[1], relation(rng))

        # Signed additive log-odds weights for compositional_extrapolation target a=2
        signs = tuple(1 if rng.randrange(2) else -1 for _ in range(3))
        extrap_weights = tuple(1.35 * s for s in signs)

        # Compute phase-1 factors on all 64 contexts to locate a clean unseen concept triple
        a, b, c, d, e, _ = axes
        triple_groups = {}
        for x in range(64):
            f1 = alternate[2 * bit(x, a) + bit(x, b)]
            g1 = second[2 * bit(x, c) + bit(x, d)]
            b2 = bit(x, e)
            triple_groups.setdefault((f1, g1, b2), []).append(x)

        # Pick an unseen concept triple with size in [4, 8] and strong non-zero additive signal
        def triple_score(item):
            (f1, g1, b2), xs = item
            logit = extrap_weights[0] * (2 * f1 - 1) + extrap_weights[1] * (2 * g1 - 1) + extrap_weights[2] * (2 * b2 - 1)
            in_range = 4 <= len(xs) <= 8
            return (1 if in_range else 0, abs(logit), len(xs), (f1, g1, b2))

        extrap_triple, extrap_xs = max(triple_groups.items(), key=triple_score)

        keys = list(range(64))
        stream(ident, "di14-split").shuffle(keys)
        if family == "compositional_extrapolation":
            held = list(extrap_xs)
            rem = [x for x in keys if x not in held]
            sealed = tuple(sorted(held + rem[: nsealed - len(held)]))
            extrap_contexts = tuple(sorted(held))
        else:
            sealed = tuple(sorted(keys[:nsealed]))
            extrap_contexts = ()

        return cls(
            ident=ident,
            family=family,
            axes=tuple(axes),
            sources=(first, second),
            alternate=alternate,
            target_maps=targets,
            extrap_weights=extrap_weights,
            extrap_triple=extrap_triple,
            sealed=sealed,
            extrap_contexts=extrap_contexts,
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

    def probability(self, x, action, phase):
        if action < 2:
            f, g = self.factors(x, phase)
            return 0.07 + 0.86 * (f, g)[action]
        if phase == 0:
            return self.phase0_target_prob(x, action)
        # Phase 1 target laws by scientific family
        if self.family == "true_iid_null":
            return 0.5
        if self.family == "shift_transfer":
            return self.remapped_target_prob(x, action) if action == 2 else self.phase0_target_prob(x, action)
        if self.family == "scope_exception":
            exc = bit(x, self.axes[5])
            if action == 2:
                return self.phase0_target_prob(x, action) if exc == 0 else self.remapped_target_prob(x, action)
            return self.remapped_target_prob(x, action) if exc == 0 else self.phase0_target_prob(x, action)
        if self.family == "compositional_extrapolation":
            if action == 2:
                f1, g1 = self.factors(x, 1)
                b2 = bit(x, self.axes[4])
                w0, w1, w2 = self.extrap_weights
                z = w0 * (2 * f1 - 1) + w1 * (2 * g1 - 1) + w2 * (2 * b2 - 1)
                return sigmoid(z)
            # Target a=3: non-additive compositional interaction table over phase-1 (f1, g1, b2)
            return self.remapped_target_prob(x, action)
        raise ValueError(f"unknown family: {self.family}")
