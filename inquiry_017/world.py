"""External 8-family 4-phase continual world generator for H-B-INQUIRY-017. Never exposed to the learner."""
from dataclasses import dataclass

from inquiry_010.world import bit, relation
from inquiry_015.world import nonadditive_3bit, sigmoid
from world_discovery_b.worlds import stream


@dataclass(frozen=True)
class World17:
    ident: str
    family: str
    axes: tuple
    sources: tuple       # (f0, g0)
    alternate: tuple     # f1 (shifted source 0)
    target_maps: tuple   # (t0, t1, t2)
    extra_maps: tuple    # (e0, e1, e2, e3) for intermediate / raw independent phases
    nonadd_table: tuple
    extrap_weights_p2: tuple
    extrap_weights_p4: tuple
    extrap_triple_p2: tuple
    conj_vals: tuple
    sub_flip: tuple
    sealed: tuple
    true_extrap_p2: tuple

    @classmethod
    def generate(cls, ident, family, nsealed=20):
        rng = stream(ident, "di17-physical")
        axes = list(range(6))
        rng.shuffle(axes)
        first, second = relation(rng), relation(rng)
        alternate = relation(rng)
        while alternate == first:
            alternate = relation(rng)
        t0, t1, t2 = relation(rng), relation(rng), relation(rng)
        while t1 == t2:
            t2 = relation(rng)
        e0 = relation(rng)
        while e0 == t0:
            e0 = relation(rng)
        e1 = relation(rng)
        while e1 == t1:
            e1 = relation(rng)
        e2, e3 = relation(rng), relation(rng)
        while e2 == e3:
            e3 = relation(rng)
        nonadd = nonadditive_3bit(rng)

        w2 = tuple(1.4 * (1 if rng.randrange(2) else -1) for _ in range(3))
        w4 = tuple(1.4 * (1 if rng.randrange(2) else -1) for _ in range(3))
        conj_vals = (rng.randrange(2), rng.randrange(2))
        sub_flip = (rng.randrange(2), rng.randrange(2))

        # Locate an unseen (f0, g0, b4) triple for Phase-2 additive compositional extrapolation
        a, b, c, d, e, _ = axes
        triple_groups = {}
        for x in range(64):
            f0 = first[2 * bit(x, a) + bit(x, b)]
            g0 = second[2 * bit(x, c) + bit(x, d)]
            b4 = bit(x, e)
            triple_groups.setdefault((f0, g0, b4), []).append(x)

        def triple_score(item):
            (f0, g0, b4), xs = item
            logit = w2[0] * (2 * f0 - 1) + w2[1] * (2 * g0 - 1) + w2[2] * (2 * b4 - 1)
            return (1 if 4 <= len(xs) <= 8 else 0, abs(logit), len(xs), (f0, g0, b4))

        extrap_triple_p2, extrap_xs = max(triple_groups.items(), key=triple_score)

        keys = list(range(64))
        stream(ident, "di17-split").shuffle(keys)
        if family in ("persistent_shared", "compositional_expansion"):
            held = list(extrap_xs)
            rem = [x for x in keys if x not in held]
            sealed = tuple(sorted(held + rem[: nsealed - len(held)]))
            true_extrap_p2 = tuple(sorted(held))
        else:
            sealed = tuple(sorted(keys[:nsealed]))
            true_extrap_p2 = ()

        return cls(
            ident=ident,
            family=family,
            axes=tuple(axes),
            sources=(first, second),
            alternate=alternate,
            target_maps=(t0, t1, t2),
            extra_maps=(e0, e1, e2, e3),
            nonadd_table=nonadd,
            extrap_weights_p2=w2,
            extrap_weights_p4=w4,
            extrap_triple_p2=extrap_triple_p2,
            conj_vals=conj_vals,
            sub_flip=sub_flip,
            sealed=sealed,
            true_extrap_p2=true_extrap_p2,
        )

    @property
    def live(self):
        return [x for x in range(64) if x not in self.sealed]

    def base_factors(self, x):
        a, b, c, d, _, _ = self.axes
        f0 = self.sources[0][2 * bit(x, a) + bit(x, b)]
        g0 = self.sources[1][2 * bit(x, c) + bit(x, d)]
        f1 = self.alternate[2 * bit(x, a) + bit(x, b)]
        return f0, g0, f1

    def derived_d2_bit(self, x):
        """Boolean concept formed by Phase-2 additive composition T2(f0, g0, b4)."""
        f0, g0, _ = self.base_factors(x)
        b4 = bit(x, self.axes[4])
        z = self.extrap_weights_p2[0] * (2 * f0 - 1) + self.extrap_weights_p2[1] * (2 * g0 - 1) + self.extrap_weights_p2[2] * (2 * b4 - 1)
        return 1 if z >= 0 else 0

    def p1_target_prob(self, x, action):
        f0, g0, _ = self.base_factors(x)
        sub = 0 if action == 2 else 1 + bit(x, self.axes[4])
        return 0.06 + 0.88 * self.target_maps[sub][2 * f0 + g0]

    def probability(self, x, action, phase):
        """phase in {1, 2, 3, 4}; action in {0, 1} (sources) or {2, 3} (targets)."""
        f0, g0, f1 = self.base_factors(x)
        a, b, c, d, e, f_bit = self.axes
        b4, b5 = bit(x, e), bit(x, f_bit)

        # ---- Source actions (a=0, 1) ----
        if action < 2:
            if self.family == "sensor_remapped" and phase >= 2:
                # Without telling Core, source roles swap across actions (0 <-> 1)!
                val = g0 if action == 0 else f0
                return 0.07 + 0.86 * val
            if self.family == "partial_shared" and phase >= 3:
                val = f1 if action == 0 else g0
                return 0.07 + 0.86 * val
            if self.family == "shift_to_iid_null" and phase == 4:
                return 0.5
            val = f0 if action == 0 else g0
            return 0.07 + 0.86 * val

        # ---- Phase 1 targets (Cold-Start base acquisition across all families) ----
        if phase == 1:
            return self.p1_target_prob(x, action)

        # ---- Phase 2, 3, 4 targets by scientific family ----
        if self.family == "persistent_shared":
            if phase == 2:
                if action == 2:
                    z = self.extrap_weights_p2[0] * (2 * f0 - 1) + self.extrap_weights_p2[1] * (2 * g0 - 1) + self.extrap_weights_p2[2] * (2 * b4 - 1)
                    return sigmoid(z)
                return 0.06 + 0.88 * self.extra_maps[0][2 * f0 + g0]
            if phase == 3:
                if action == 2:
                    return 0.06 + 0.88 * self.nonadd_table[4 * f0 + 2 * g0 + b4]
                # Localized 1-bit exception on P1 target
                p1 = self.p1_target_prob(x, 2)
                return p1 if b5 == 0 else 1.0 - p1
            # Phase 4: Higher-order composition using derived concept d2 from Phase 2 + recurring P1
            if action == 2:
                d2 = self.derived_d2_bit(x)
                return 0.06 + 0.88 * (d2 ^ b5)
            return self.p1_target_prob(x, 3)

        if self.family == "partial_shared":
            if phase == 2:
                return 0.06 + 0.88 * self.extra_maps[0 if action == 2 else 1][2 * f0 + b4]
            if phase == 3:
                # a=2 follows shifted f1, a=3 retains archived f0
                ff = f1 if action == 2 else f0
                return 0.06 + 0.88 * self.target_maps[0 if action == 2 else 1][2 * ff + g0]
            # Phase 4: Only c0' (f1) + independent raw b5
            return 0.06 + 0.88 * self.extra_maps[2 if action == 2 else 3][2 * f1 + b5]

        if self.family == "sensor_remapped":
            if phase == 2:
                # Same structural law as P1 on swapped source sensors
                return 0.06 + 0.88 * self.extra_maps[0 if action == 2 else 1][2 * g0 + f0]
            if phase == 3:
                # Action 2 and Action 3 swap Phase-1 target laws (reusable across actions from KnowledgeStore!)
                return self.p1_target_prob(x, 3 if action == 2 else 2)
            # Phase 4: Composition of swapped concepts with b4
            return 0.06 + 0.88 * self.nonadd_table[4 * g0 + 2 * f0 + b4] if action == 2 else self.p1_target_prob(x, 2)

        if self.family == "compositional_expansion":
            d2 = self.derived_d2_bit(x)
            if phase == 2:
                if action == 2:
                    z = self.extrap_weights_p2[0] * (2 * f0 - 1) + self.extrap_weights_p2[1] * (2 * g0 - 1) + self.extrap_weights_p2[2] * (2 * b4 - 1)
                    return sigmoid(z)
                return 0.06 + 0.88 * self.nonadd_table[4 * f0 + 2 * g0 + b4]
            if phase == 3:
                # Hierarchical composition: a=2 uses P2 derived concept d2 XOR b5
                if action == 2:
                    return 0.06 + 0.88 * (d2 ^ b5)
                p1 = self.p1_target_prob(x, 2)
                return p1 if b5 == 0 else (0.06 + 0.88 * (g0 ^ self.sub_flip[0]))
            # Phase 4: Additive composition over derived d2 + f0 + b5 (a=2) and d2 & g0 (a=3)
            if action == 2:
                z = self.extrap_weights_p4[0] * (2 * d2 - 1) + self.extrap_weights_p4[1] * (2 * f0 - 1) + self.extrap_weights_p4[2] * (2 * b5 - 1)
                return sigmoid(z)
            return 0.06 + 0.88 * self.extra_maps[2][2 * d2 + g0]

        if self.family == "recurring_exceptions":
            in_exc = (b4 == self.conj_vals[0]) and (b5 == self.conj_vals[1])
            if phase == 2:
                base_p = self.p1_target_prob(x, action)
                return (1.0 - base_p) if in_exc else base_p
            if phase == 3:
                # Different base concept law on 75%, SAME 2-bit conjunctive exception boundary recurs!
                base_p = 0.06 + 0.88 * self.extra_maps[0 if action == 2 else 1][2 * f0 + g0]
                return (1.0 - base_p) if in_exc else base_p
            # Phase 4: P1 returns with SAME recurring exception boundary (a=2), global inversion of P1 (a=3)
            if action == 2:
                base_p = self.p1_target_prob(x, 2)
                return (1.0 - base_p) if in_exc else base_p
            return 1.0 - self.p1_target_prob(x, 3)

        if self.family == "disappear_reappear":
            if phase == 2:
                return 0.06 + 0.88 * self.extra_maps[0 if action == 2 else 1][2 * f0 + g0]
            if phase == 3:
                # Independent raw distraction phase (forgetting pressure!)
                return 0.06 + 0.88 * self.extra_maps[2 if action == 2 else 3][2 * b4 + b5]
            # Phase 4: Original Phase-1 laws REAPPEAR!
            return self.p1_target_prob(x, action)

        if self.family == "independent_no_common":
            if phase == 2:
                return 0.06 + 0.88 * self.extra_maps[0 if action == 2 else 1][2 * b4 + b5]
            if phase == 3:
                return 0.06 + 0.88 * self.extra_maps[2 if action == 2 else 3][2 * bit(x, a) + b5]
            return 0.06 + 0.88 * self.extra_maps[0 if action == 2 else 2][2 * bit(x, c) + b4]

        if self.family == "shift_to_iid_null":
            if phase == 2:
                if action == 2:
                    z = self.extrap_weights_p2[0] * (2 * f0 - 1) + self.extrap_weights_p2[1] * (2 * g0 - 1) + self.extrap_weights_p2[2] * (2 * b4 - 1)
                    return sigmoid(z)
                return 0.06 + 0.88 * self.extra_maps[0][2 * f0 + g0]
            return 0.5  # Phases 3 & 4: pure Bernoulli(0.5) IID Null

        raise ValueError(f"unknown family: {self.family}")
