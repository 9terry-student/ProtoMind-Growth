"""External 6-family world generator for H-B-INQUIRY-016. Never exposed to the learner."""
from dataclasses import dataclass

from inquiry_010.world import bit, relation
from inquiry_015.world import nonadditive_3bit, sigmoid
from world_discovery_b.worlds import stream


@dataclass(frozen=True)
class World16:
    ident: str
    family: str
    axes: tuple
    sources: tuple
    alternate: tuple
    target_maps: tuple
    new_comp_maps: tuple
    nonadd_table: tuple
    extrap_weights: tuple
    extrap_triple: tuple
    conj_vals: tuple
    sub_flip: tuple
    sealed: tuple
    true_extrap_contexts: tuple

    @classmethod
    def generate(cls, ident, family, nsealed=20):
        rng = stream(ident, "di16-physical")
        axes = list(range(6))
        rng.shuffle(axes)
        first, second = relation(rng), relation(rng)
        alternate = relation(rng)
        while alternate == first:
            alternate = relation(rng)
        targets = (relation(rng), relation(rng), relation(rng))
        while targets[1] == targets[2]:
            targets = (targets[0], targets[1], relation(rng))
        new_c0 = relation(rng)
        while new_c0 == targets[0]:
            new_c0 = relation(rng)
        new_c1 = relation(rng)
        while new_c1 in (targets[1], targets[2]):
            new_c1 = relation(rng)
        nonadd = nonadditive_3bit(rng)

        signs = tuple(1 if rng.randrange(2) else -1 for _ in range(3))
        extrap_weights = tuple(1.4 * s for s in signs)
        conj_vals = (rng.randrange(2), rng.randrange(2))
        sub_flip = (rng.randrange(2), rng.randrange(2))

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
            return (1 if 4 <= len(xs) <= 8 else 0, abs(logit), len(xs), (f1, g1, b2))

        extrap_triple, extrap_xs = max(triple_groups.items(), key=triple_score)

        keys = list(range(64))
        stream(ident, "di16-split").shuffle(keys)
        if family == "clean_global_comp":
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
            new_comp_maps=(new_c0, new_c1),
            nonadd_table=nonadd,
            extrap_weights=extrap_weights,
            extrap_triple=extrap_triple,
            conj_vals=conj_vals,
            sub_flip=sub_flip,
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

    def probability(self, x, action, phase):
        if action < 2:
            f, g = self.factors(x, phase)
            return 0.07 + 0.86 * (f, g)[action]
        if phase == 0:
            return self.phase0_target_prob(x, action)

        f1, g1 = self.factors(x, 1)
        e, f_bit = self.axes[4], self.axes[5]

        if self.family == "true_iid_null":
            return 0.5

        if self.family == "clean_shift_transfer":
            return self.remapped_target_prob(x, action) if action == 2 else self.phase0_target_prob(x, action)

        if self.family == "clean_global_comp":
            b2 = bit(x, e)
            if action == 2:
                w0, w1, w2 = self.extrap_weights
                return sigmoid(w0 * (2 * f1 - 1) + w1 * (2 * g1 - 1) + w2 * (2 * b2 - 1))
            return 0.06 + 0.88 * self.nonadd_table[4 * f1 + 2 * g1 + b2]

        if self.family == "conjunctive_exception":
            # 75% obeys global REMAP (a=2) or ARCHIVE (a=3); 25% conjunctive quadrant flips to opposite/local rule
            in_exc = (bit(x, e) == self.conj_vals[0]) and (bit(x, f_bit) == self.conj_vals[1])
            base_p = self.remapped_target_prob(x, action) if action == 2 else self.phase0_target_prob(x, action)
            if not in_exc:
                return base_p
            # On the 25% exception quadrant, flips to a distinct subconcept law (1 - base or g1/f1 override)
            return 1.0 - base_p

        if self.family == "new_concept_exception":
            # Brand-new phase-1 concept composition on bit(axes[5])==0, distinct subconcept law on bit(axes[5])==1
            exc = bit(x, f_bit)
            tbl = self.new_comp_maps[action - 2]
            if exc == 0:
                return 0.06 + 0.88 * tbl[2 * f1 + g1]
            # Exception half obeys a distinct single-subconcept law (c0_v2 or c1 with flip)
            sub_val = (f1 ^ self.sub_flip[0]) if action == 2 else (g1 ^ self.sub_flip[1])
            return 0.06 + 0.88 * sub_val

        if self.family == "failed_subrelation_rescue":
            # ARCHIVE (a=2) or REMAP (a=3) holds on bit(axes[5])==0;
            # on bit(axes[5])==1, shifts to a fresh single-subconcept law (NOT REMAP, NOT ARCHIVE, NOT NULL!)
            exc = bit(x, f_bit)
            if exc == 0:
                return self.phase0_target_prob(x, action) if action == 2 else self.remapped_target_prob(x, action)
            sub_val = (g1 ^ self.sub_flip[0]) if action == 2 else (f1 ^ self.sub_flip[1])
            return 0.06 + 0.88 * sub_val

        raise ValueError(f"unknown family: {self.family}")
