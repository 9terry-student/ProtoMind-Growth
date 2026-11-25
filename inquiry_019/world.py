"""Eight falsification world families (3-ary and 4-ary) for H-B-INQUIRY-019.

Every world W1, W2, W3 has independently permuted 6-bit axes and independent Boolean source concepts.
Includes scarce/biased initial source regimes, wrong provisional concepts, wrong upper invariants,
4-ary non-additive extrapolation, partial/multi-exception scopes, surface traps, and pure IID Null.
"""
from dataclasses import dataclass

from inquiry_010.world import bit
from world_discovery_b.worlds import stream

P_HI = 0.93
P_LO = 0.07


def _eval_bool_source(a, b, mode):
    if mode == 0:
        return a ^ b
    if mode == 1:
        return a & b
    if mode == 2:
        return a | b
    return 1 - (a ^ b)


def _eval_kernel_3(u0, u1, u2, variant=0):
    if variant == 0:
        return (u0 & u1) ^ u2
    if variant == 1:
        return (u0 | u1) ^ u2
    if variant == 2:
        return 1 if (u0 + u1 + u2) >= 2 else 0
    return u0 ^ u1 ^ u2


def _eval_kernel_4(u0, u1, u2, u3, variant=0):
    if variant == 0:
        # 4-input non-additive bent-like function: (u0 & u1) ^ (u2 & u3)
        return (u0 & u1) ^ (u2 & u3)
    if variant == 1:
        return (u0 & (1 - u1)) ^ (u2 | u3)
    return u0 ^ u1 ^ u2 ^ u3


@dataclass(frozen=True)
class SingleWorld19:
    world_idx: int
    axes: tuple
    src0_mode: int
    src1_mode: int
    src1_is_null: bool
    arity: int
    kernel_variant: int
    in_flips: tuple
    out_flip: int
    perm: tuple
    live: tuple
    sealed: tuple
    unseen_extrap_mask: tuple  # binary tuple of length 64 marking held-out unseen combinations


class WorldChain19:
    """Three-world chain (W1, W2 -> W3) with configurable source scarcity and falsification traps."""

    def __init__(self, ident, family, worlds, scarce_w3_src1=False, adversarial_src1=False):
        self.ident = ident
        self.family = family
        self.worlds = worlds
        self.scarce_w3_src1 = scarce_w3_src1
        self.adversarial_src1 = adversarial_src1

    @classmethod
    def generate(cls, ident, family, nsealed=20):
        rng = stream(ident, f"di19-chain/{family}")
        is_4ary = (family == "scarce_4ary_extrap") or (family == "shared_complete" and ident.endswith("02"))
        arity = 4 if is_4ary else 3

        worlds = []
        for wi in (1, 2, 3):
            axes = list(range(6))
            rng.shuffle(axes)
            axes = tuple(axes)
            src0_mode = rng.randrange(4)
            src1_mode = rng.randrange(4)
            # In scarce/wrong-provisional families, make W3 src1 a clean 2-bit function (XOR/AND/OR)
            if wi == 3 and family in ("scarce_source_rescue", "scarce_4ary_extrap", "wrong_provisional_concept", "wrong_invariant_trap"):
                src1_mode = 0 if rng.random() < 0.5 else 1

            src1_is_null = (family == "iid_null" and wi == 3)

            # Independent per-world hidden symmetry transform (perm, in_flips, out_flip)
            perm = list(range(arity))
            rng.shuffle(perm)
            in_flips = tuple(rng.randrange(2) for _ in range(arity))
            out_flip = rng.randrange(2)

            # Determine kernel variant per world & family
            if family in ("shared_complete", "scarce_source_rescue", "scarce_4ary_extrap", "wrong_provisional_concept"):
                k_var = 0
            elif family == "wrong_invariant_trap":
                # W1, W2 share variant 0; W3 has genuinely DIFFERENT structure (variant 2: majority3)
                k_var = 0 if wi in (1, 2) else 2
            elif family == "partial_and_multi_exception":
                k_var = 0
            elif family == "surface_similarity_independent":
                # W1, W2 share variant 0; W3 is an independent raw-axis parity function
                k_var = 0 if wi in (1, 2) else 3
            elif family == "iid_null":
                k_var = -1
            else:
                raise ValueError(f"unknown family: {family}")

            # Split 64 contexts into live and sealed
            all_x = list(range(64))
            rng.shuffle(all_x)
            unseen_mask = [0] * 64

            if wi == 3 and (family == "scarce_4ary_extrap" or (family == "shared_complete" and ident.endswith("01"))):
                # Hold out one specific non-additive concept+raw combination from live W3 training!
                extrap_xs = []
                other_xs = []
                for x in all_x:
                    c0 = _eval_bool_source(bit(x, axes[0]), bit(x, axes[1]), src0_mode)
                    c1 = _eval_bool_source(bit(x, axes[2]), bit(x, axes[3]), src1_mode)
                    r4 = bit(x, axes[4])
                    r5 = bit(x, axes[5])
                    cond = (c0 == 1 and c1 == 1 and r4 == 1 and r5 == 1) if arity == 4 else (c0 == 1 and c1 == 1 and r4 == 1)
                    if cond:
                        extrap_xs.append(x)
                        unseen_mask[x] = 1
                    else:
                        other_xs.append(x)
                # Put ALL unseen combination contexts into sealed, plus fill to nsealed from other_xs
                need_other = max(4, nsealed - len(extrap_xs))
                sealed = tuple(sorted(extrap_xs + other_xs[:need_other]))
                live = tuple(sorted(other_xs[need_other:]))
            else:
                sealed = tuple(sorted(all_x[:nsealed]))
                live = tuple(sorted(all_x[nsealed:]))

            worlds.append(SingleWorld19(
                world_idx=wi,
                axes=axes,
                src0_mode=src0_mode,
                src1_mode=src1_mode,
                src1_is_null=src1_is_null,
                arity=arity,
                kernel_variant=k_var,
                in_flips=in_flips,
                out_flip=out_flip,
                perm=tuple(perm),
                live=live,
                sealed=sealed,
                unseen_extrap_mask=tuple(unseen_mask),
            ))

        scarce = family in (
            "scarce_source_rescue",
            "scarce_4ary_extrap",
            "wrong_provisional_concept",
            "wrong_invariant_trap",
            "iid_null",
        )
        adv = family == "wrong_provisional_concept"
        return cls(ident, family, tuple(worlds), scarce_w3_src1=scarce, adversarial_src1=adv)

    def source_bit(self, wi, x, src_a):
        w = self.worlds[wi - 1]
        if src_a == 0:
            return _eval_bool_source(bit(x, w.axes[0]), bit(x, w.axes[1]), w.src0_mode)
        if w.src1_is_null:
            return 0
        return _eval_bool_source(bit(x, w.axes[2]), bit(x, w.axes[3]), w.src1_mode)

    def source_prob(self, wi, x, src_a):
        w = self.worlds[wi - 1]
        if self.family == "iid_null" and (wi == 3 and src_a == 1):
            return 0.5
        if self.family == "iid_null":
            # In iid_null, W1/W2/W3 src0 can still be learnable or noisy, target is pure 0.5
            # Keep src0 learnable in W1/W2/W3 so Core has real concepts yet target is pure 0.5!
            return P_HI if self.source_bit(wi, x, src_a) else P_LO
        return P_HI if self.source_bit(wi, x, src_a) else P_LO

    def _base_invariant_bit(self, w, x):
        c0 = _eval_bool_source(bit(x, w.axes[0]), bit(x, w.axes[1]), w.src0_mode)
        c1 = _eval_bool_source(bit(x, w.axes[2]), bit(x, w.axes[3]), w.src1_mode)
        if w.arity == 3:
            raw_u = [c0, c1, bit(x, w.axes[4])]
            u = [raw_u[w.perm[j]] ^ w.in_flips[j] for j in range(3)]
            val = _eval_kernel_3(u[0], u[1], u[2], variant=w.kernel_variant) ^ w.out_flip
            return val
        raw_u = [c0, c1, bit(x, w.axes[4]), bit(x, w.axes[5])]
        u = [raw_u[w.perm[j]] ^ w.in_flips[j] for j in range(4)]
        val = _eval_kernel_4(u[0], u[1], u[2], u[3], variant=w.kernel_variant) ^ w.out_flip
        return val

    def target_prob(self, wi, x):
        w = self.worlds[wi - 1]
        if self.family == "iid_null":
            return 0.5
        if wi in (1, 2):
            return P_HI if self._base_invariant_bit(w, x) else P_LO

        # World 3 family-specific ground truth
        if self.family in ("shared_complete", "scarce_source_rescue", "scarce_4ary_extrap", "wrong_provisional_concept"):
            return P_HI if self._base_invariant_bit(w, x) else P_LO

        if self.family == "wrong_invariant_trap":
            # Distinct non-matching target structure (variant=2 majority3 on W3 concepts+axis4)
            return P_HI if self._base_invariant_bit(w, x) else P_LO

        if self.family == "partial_and_multi_exception":
            base_v = self._base_invariant_bit(w, x)
            b5 = bit(x, w.axes[5])
            if self.ident.endswith("01"):
                # Partial shared: base invariant holds on b5==0; flipped/independent on b5==1
                v = base_v if b5 == 0 else (bit(x, w.axes[0]) ^ bit(x, w.axes[4]))
            else:
                # Multi-exception: base invariant holds on 3/4 of space; flipped on (b5==1 & b0==1) AND on (b5==0 & b1==1 & b4==1)
                exc1 = (b5 == 1 and bit(x, w.axes[0]) == 1)
                exc2 = (b5 == 0 and bit(x, w.axes[1]) == 1 and bit(x, w.axes[4]) == 1)
                v = (1 - base_v) if (exc1 or exc2) else base_v
            return P_HI if v else P_LO

        if self.family == "surface_similarity_independent":
            # Independent raw-sensor relation sharing same ~50% marginal rate as K*
            v = bit(x, w.axes[0]) ^ bit(x, w.axes[3]) ^ bit(x, w.axes[5])
            return P_HI if v else P_LO

        raise ValueError(f"unhandled family: {self.family}")
