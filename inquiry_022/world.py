"""Diverse non-XOR-biased static world families, 6 non-isomorphic sequential counterexample revision regimes (Exp C),
and separated 021 temporal regression family (for 023 latent-state prep) for H-B-INQUIRY-022.
"""
from dataclasses import dataclass

from inquiry_010.world import bit
from inquiry_021.world import StatefulDelayedTemporalChain21
from world_discovery_b.worlds import stream

P_HI = 0.94
P_LO = 0.06


def _xor(a, b):
    return a ^ b


def _or(a, b):
    return a | b


def _imp(a, b):
    return (1 - a) | b


def _andnot(a, b):
    return a & (1 - b)


def _mux(s, a, b):
    return a if s else b


def _maj3(a, b, c):
    return 1 if (a + b + c) >= 2 else 0


@dataclass(frozen=True)
class StaticWorld22:
    world_idx: int
    axes: tuple
    live: tuple
    sealed: tuple
    unseen_extrap_mask: tuple
    variant: int


class StaticChain22:
    """Static / sequential-batch multi-world chain covering 8 diverse families:
      Positive diverse (12 chains):
        1. non_xor_asymmetric_ops (di22-nx01..03): ZERO XOR! Asymmetric AND-NOT, MUX, IMP/OR
        2. shared_subexpr_multi_role (di22-mr01..03): Same substructure in distinct syntactic roles (cross-world AU target)
        3. deep_multilayer_calibrated (di22-dm01..03): Deep 4-5 input + unseen extrap (reproduces di21-h01 regime!)
        4. variable_arity_compositional (di22-va01..03): 2-ary -> 3-ary -> 4/5-ary (MAJ3, 3-OR, conditional)
      Adverse & Safety (9 chains):
        5. prior_harmful_transfer (di22-ph01..03): Misleading prior ops for W3 (tests adaptive compute allocation)
        6. budget_hard_independent (di22-bh01..03): Unrelated / high-arity structures across worlds
        7. iid_null (di22-nu01..03): Pure IID Bernoulli(0.5)
      Exp C Non-Isomorphic Counterexample Revision (6 chains):
        8. exp_c_noniso_revision (di22-c01..06):
           c01: ce_const_override      + W4 revised_valid
           c02: ce_distinct_subrel     + W4 revised_valid
           c03: ce_multi_exception     + W4 subop_only
           c04: ce_parent_op_mutated   + W4 old_valid
           c05: ce_relation_vanished   + W4 neither_valid
           c06: ce_spurious_noise      + W4 old_valid
    """

    EXP_C_REGIMES = {
        1: ("ce_const_override", "revised_valid"),
        2: ("ce_distinct_subrel", "revised_valid"),
        3: ("ce_multi_exception", "subop_only"),
        4: ("ce_parent_op_mutated", "old_valid"),
        5: ("ce_relation_vanished", "neither_valid"),
        6: ("ce_spurious_noise", "old_valid"),
    }

    def __init__(self, ident, family, worlds, idx_num):
        self.ident = ident
        self.family = family
        self.worlds = worlds
        self.idx_num = idx_num

    @property
    def exp_c_regime(self):
        if self.family != "exp_c_noniso_revision":
            return None, None
        return self.EXP_C_REGIMES[((self.idx_num - 1) % 6) + 1]

    @classmethod
    def generate(cls, ident, family, nsealed=20):
        rng = stream(ident, f"di22-static/{family}")
        idx_num = int(ident[-2:]) if ident[-2:].isdigit() else 1
        n_worlds = 4 if family == "exp_c_noniso_revision" else 3
        worlds = []
        for wi in range(1, n_worlds + 1):
            axes = list(range(6))
            rng.shuffle(axes)
            axes = tuple(axes)
            all_x = list(range(64))
            rng.shuffle(all_x)
            unseen_mask = [0] * 64

            if wi == 3 and family == "deep_multilayer_calibrated":
                extrap_xs, other_xs = [], []
                for x in all_x:
                    if bit(x, axes[0]) == 1 and bit(x, axes[1]) == 1 and bit(x, axes[2]) == 1 and bit(x, axes[3]) == 1:
                        extrap_xs.append(x)
                        unseen_mask[x] = 1
                    else:
                        other_xs.append(x)
                need = max(4, nsealed - len(extrap_xs))
                sealed = tuple(sorted(extrap_xs + other_xs[:need]))
                live = tuple(sorted(other_xs[need:]))
            else:
                sealed = tuple(sorted(all_x[:nsealed]))
                live = tuple(sorted(all_x[nsealed:]))

            worlds.append(StaticWorld22(
                world_idx=wi,
                axes=axes,
                live=live,
                sealed=sealed,
                unseen_extrap_mask=tuple(unseen_mask),
                variant=((idx_num - 1) % 3),
            ))
        return cls(ident, family, tuple(worlds), idx_num)

    def target_bit(self, wi, x, pre_ce_phase=False):
        w = self.worlds[wi - 1]
        b = [bit(x, w.axes[i]) for i in range(6)]
        v = w.variant

        if self.family == "non_xor_asymmetric_ops":
            # ZERO XOR! Asymmetric order-dependent operators
            if v == 0:
                # Asymmetric AND-NOT: a & ~b
                if wi == 1:
                    return _andnot(b[0], b[1])
                if wi == 2:
                    return _andnot(b[0], b[1]) | b[2]
                return _andnot(_andnot(b[0], b[1]), _andnot(b[2], b[3]))
            if v == 1:
                # 3-ary asymmetric MUX(s, a, b)
                if wi == 1:
                    return _mux(b[0], b[1], b[2])
                if wi == 2:
                    return _mux(b[0], b[1], b[2]) & b[3]
                return _mux(b[0], _mux(b[1], b[2], b[3]), b[4])
            # v == 2: OR & IMP (zero XOR!)
            if wi == 1:
                return _or(b[0], b[1])
            if wi == 2:
                return _imp(b[0], b[1])
            return _or(b[0], b[1]) & _imp(b[2], b[3])

        if self.family == "shared_subexpr_multi_role":
            # Same substructure playing DIFFERENT syntactic roles across W1, W2, W3 (AU target!)
            op = (_or if v == 0 else (_imp if v == 1 else _xor))
            if wi == 1:
                return op(b[0], b[1]) & b[2]
            if wi == 2:
                return _mux(b[2], b[3], op(b[0], b[1]))
            return _mux(op(b[0], b[1]), b[2], b[3]) if v != 2 else op(op(b[0], b[1]), b[2])

        if self.family == "deep_multilayer_calibrated":
            # Includes 021 deep parity + di21-h01 regime + 5-input non-XOR deep MUX
            if v == 0:
                if wi == 1:
                    return _xor(b[0], b[1])
                if wi == 2:
                    return _xor(_xor(b[0], b[1]), b[2])
                return _xor(_xor(b[0], b[1]), _xor(b[2], b[3]))
            if v == 1:
                # Directly reproduces di21-h01 hard regime!
                if wi == 1:
                    return _xor(b[0], b[1])
                if wi == 2:
                    return _or(b[0], b[1])
                return _xor(_or(b[0], b[1]), _xor(b[2], b[3]))
            # v == 2: 5-input non-XOR deep MUX-OR-AND
            if wi == 1:
                return _or(b[0], b[1])
            if wi == 2:
                return _mux(b[0], b[1], b[2])
            return _mux(b[0], _or(b[1], b[2]), (b[3] & b[4]))

        if self.family == "variable_arity_compositional":
            if v == 0:
                # 3-ary MAJ3 reused with composite 4th input
                if wi == 1:
                    return _maj3(b[0], b[1], b[2])
                if wi == 2:
                    return _maj3(b[0], b[1], b[2]) & b[3]
                return _maj3(b[0], b[1], (b[2] & b[3]))
            if v == 1:
                # 2-ary OR -> 3-way OR -> 5-input masked 3-way OR
                if wi == 1:
                    return _or(b[0], b[1])
                if wi == 2:
                    return _or(_or(b[0], b[1]), b[2])
                return _or(_or(b[0], b[1]), b[2]) & (1 - (b[3] & b[4]))
            # v == 2: 2-ary XOR -> 3-ary -> 5-input conditional
            if wi == 1:
                return _xor(b[0], b[1])
            if wi == 2:
                return _or(_xor(b[0], b[1]), b[2])
            return _mux(b[3], _xor(b[0], b[1]), (b[2] & b[4]))

        if self.family == "prior_harmful_transfer":
            # W1/W2 teach XOR; W3 requires completely different non-XOR structure (MAJ3 / asymmetric / threshold)
            if wi == 1:
                return _xor(b[0], b[1])
            if wi == 2:
                return _xor(_xor(b[0], b[1]), b[2])
            if v == 0:
                return _maj3(b[0], b[1], b[2])
            if v == 1:
                return b[0] & _or(b[1], 1 - b[2])
            return 1 if (b[0] + b[1] + b[2] + b[3]) >= 3 else 0

        if self.family == "budget_hard_independent":
            # Distinct unrelated / hard-for-budget structures across W1, W2, W3
            if wi == 1:
                return b[0] & b[1]
            if wi == 2:
                return _maj3(b[0], b[1], b[2])
            if v == 0:
                return (1 - b[0]) & _or(b[1], 1 - b[2])
            if v == 1:
                return 1 if (b[0] + b[1] + b[2] + b[3] + b[4]) >= 4 else 0
            return _mux(b[0], (b[1] & b[2]), (1 - b[3]) & b[4])

        if self.family == "iid_null":
            return 0

        if self.family == "exp_c_noniso_revision":
            regime, w4_kind = self.exp_c_regime
            # W1 & W2 establish reusable OP_1 = XOR(b0, b1) (or OR on c04 parent mutation!)
            base_op = _xor
            if wi == 1:
                return base_op(b[0], b[1])
            if wi == 2:
                return base_op(b[0], b[1]) & b[2]
            if wi == 3:
                # Batch 0 (pre_ce_phase=True) observes the baseline rule before counterexamples arrive!
                if pre_ce_phase:
                    return base_op(b[0], b[1])
                if regime == "ce_const_override":
                    # Non-XOR-isomorphic: forced to constant 0 whenever b2 == 1!
                    return 0 if b[2] == 1 else base_op(b[0], b[1])
                if regime == "ce_distinct_subrel":
                    # Non-XOR-isomorphic: distinct sub-relation (b0 & b1) when b2 == 1 (vs XOR(b0, b1) when b2 == 0)!
                    return (b[0] & b[1]) if b[2] == 1 else base_op(b[0], b[1])
                if regime == "ce_multi_exception":
                    # Combined multiple exception conditions!
                    if b[2] == 1 and b[3] == 1:
                        return 1
                    if b[2] == 0 and b[4] == 1:
                        return 0
                    return base_op(b[0], b[1])
                if regime == "ce_parent_op_mutated":
                    # Parent operator itself changes from XOR(b0, b1) -> OR(b0, b1)!
                    return _or(b[0], b[1])
                if regime == "ce_relation_vanished":
                    # Old relation completely vanishes -> MAJ3(b2, b3, b4) (full resynthesis should win!)
                    return _maj3(b[2], b[3], b[4])
                if regime == "ce_spurious_noise":
                    # True rule STILL base_op(b0, b1); noise handled in target_prob / spurious flips!
                    return base_op(b[0], b[1])
            if wi == 4:
                if w4_kind == "revised_valid":
                    if regime == "ce_const_override":
                        return 0 if b[2] == 1 else base_op(b[0], b[1])
                    return (b[0] & b[1]) if b[2] == 1 else base_op(b[0], b[1])
                if w4_kind == "old_valid":
                    return base_op(b[0], b[1])
                if w4_kind == "subop_only":
                    return base_op(b[0], b[1]) & (1 - b[2])
                if w4_kind == "neither_valid":
                    return _maj3(b[0], b[1], b[2])

        raise ValueError(f"unknown static family: {self.family}")

    def target_prob(self, wi, x, pre_ce_phase=False):
        if self.family == "iid_null":
            return 0.5
        regime, _ = self.exp_c_regime
        if self.family == "exp_c_noniso_revision" and wi == 3 and regime == "ce_spurious_noise" and not pre_ce_phase:
            # Elevated observation noise producing spurious counterexamples without changing true law!
            return 0.80 if self.target_bit(wi, x, pre_ce_phase=False) else 0.20
        return P_HI if self.target_bit(wi, x, pre_ce_phase=pre_ce_phase) else P_LO


class TemporalRegressionChain22(StatefulDelayedTemporalChain21):
    """Separated 021 temporal regression chain (NEVER mixed into 022 static averages; feeds 023 prep)."""
    pass
