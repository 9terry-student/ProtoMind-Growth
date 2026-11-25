"""Eleven falsification world families (33 independent chains) with CRN tables for H-B-INQUIRY-020."""
from dataclasses import dataclass

from inquiry_010.world import bit
from world_discovery_b.worlds import stream

P_HI = 0.93
P_LO = 0.07
P_SOFT_HI = 0.75
P_SOFT_LO = 0.25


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
        return (u0 & u1) ^ (u2 & u3)
    if variant == 1:
        # 4-ary extension of 3-ary (u0 & u1) ^ u2 with weak/irrelevant or conditional u3
        return (u0 & u1) ^ u2
    return u0 ^ u1 ^ u2 ^ u3


@dataclass(frozen=True)
class SingleWorld20:
    world_idx: int
    axes: tuple
    src0_mode: int
    src1_mode: int
    src1_is_null: bool
    arity: int
    kernel_variant: int
    p_hi: float
    p_lo: float
    in_flips: tuple
    out_flip: int
    perm: tuple
    live: tuple
    sealed: tuple
    unseen_extrap_mask: tuple


class WorldChain20:
    """Three-world chain (W1, W2 -> W3) with CRN outcome tables for Exp A, Exp B, and Exp C."""

    def __init__(self, ident, family, worlds, scarce_w3_src1=False, adversarial_src1=False):
        self.ident = ident
        self.family = family
        self.worlds = worlds
        self.scarce_w3_src1 = scarce_w3_src1
        self.adversarial_src1 = adversarial_src1

    @classmethod
    def generate(cls, ident, family, nsealed=20):
        rng = stream(ident, f"di20-chain/{family}")
        idx_num = int(ident[-2:]) if ident[-2:].isdigit() else 1

        worlds = []
        for wi in (1, 2, 3):
            axes = list(range(6))
            rng.shuffle(axes)
            axes = tuple(axes)
            src0_mode = rng.randrange(4)
            src1_mode = rng.randrange(4)
            if wi == 3 and family in (
                "scarce_shared", "wrong_provisional_src", "wrong_upper_invariant", "mutually_reinforcing_trap",
            ):
                src1_mode = 0 if (idx_num % 2 == 1) else 1

            src1_is_null = (wi == 3 and family in ("no_lower_concept", "iid_null"))

            # Determine per-world arity
            if family in ("rich_shared", "scarce_shared") and idx_num == 3:
                arity = 4
            elif family == "cross_arity_shared":
                # Genuine cross-arity: W1 has k=3, W2 has k=4 (or W1 k=4, W2 k=3) sharing exact 3-ary core
                if idx_num % 2 == 1:
                    arity = 3 if wi in (1, 3) else 4
                else:
                    arity = 4 if wi == 1 else 3
            else:
                arity = 3

            perm = list(range(arity))
            rng.shuffle(perm)
            in_flips = tuple(rng.randrange(2) for _ in range(arity))
            out_flip = rng.randrange(2)

            p_hi, p_lo = P_HI, P_LO
            if family == "same_struct_diff_params" and wi == 3:
                p_hi, p_lo = P_SOFT_HI, P_SOFT_LO

            if family in (
                "rich_shared", "scarce_shared", "wrong_provisional_src",
                "same_struct_diff_params", "partial_multi_exception",
            ):
                k_var = 0
            elif family == "cross_arity_shared":
                # Variant 1 on arity=4 has core (u0 & u1) ^ u2 where u3 is a weak nuisance bit!
                k_var = 1 if arity == 4 else 0
                # Ensure u3 is the last slot before permutation so projection recovers exact (u0&u1)^u2
                if arity == 4:
                    perm = [0, 1, 2, 3]
                    rng.shuffle(perm)
            elif family == "no_lower_concept":
                k_var = 0 if wi in (1, 2) else 99  # W3 target uses only (c0, r4)
            elif family == "wrong_upper_invariant":
                k_var = 0 if wi in (1, 2) else 2  # W3 is majority3
            elif family == "mutually_reinforcing_trap":
                k_var = 0 if wi in (1, 2) else 98  # W3 agrees with K*(c0, fake_c1, r4) on b5==0, flips/changes on b5==1
            elif family == "independent_no_common":
                k_var = 0 if wi == 1 else (2 if wi == 2 else 3)
            elif family == "iid_null":
                k_var = -1
            else:
                raise ValueError(f"unknown family: {family}")

            all_x = list(range(64))
            rng.shuffle(all_x)
            unseen_mask = [0] * 64

            if wi == 3 and family in ("rich_shared", "scarce_shared"):
                extrap_xs, other_xs = [], []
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
                need_other = max(4, nsealed - len(extrap_xs))
                sealed = tuple(sorted(extrap_xs + other_xs[:need_other]))
                live = tuple(sorted(other_xs[need_other:]))
            else:
                sealed = tuple(sorted(all_x[:nsealed]))
                live = tuple(sorted(all_x[nsealed:]))

            worlds.append(SingleWorld20(
                world_idx=wi,
                axes=axes,
                src0_mode=src0_mode,
                src1_mode=src1_mode,
                src1_is_null=src1_is_null,
                arity=arity,
                kernel_variant=k_var,
                p_hi=p_hi,
                p_lo=p_lo,
                in_flips=in_flips,
                out_flip=out_flip,
                perm=tuple(perm),
                live=live,
                sealed=sealed,
                unseen_extrap_mask=tuple(unseen_mask),
            ))

        scarce = family in (
            "scarce_shared",
            "wrong_provisional_src",
            "no_lower_concept",
            "wrong_upper_invariant",
            "mutually_reinforcing_trap",
            "iid_null",
        )
        adv = family == "wrong_provisional_src"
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
        if src_a == 1 and w.src1_is_null:
            return 0.5
        return P_HI if self.source_bit(wi, x, src_a) else P_LO

    def _base_invariant_bit(self, w, x):
        c0 = _eval_bool_source(bit(x, w.axes[0]), bit(x, w.axes[1]), w.src0_mode)
        c1 = _eval_bool_source(bit(x, w.axes[2]), bit(x, w.axes[3]), w.src1_mode)
        if w.arity == 3:
            raw_u = [c0, c1, bit(x, w.axes[4])]
            u = [raw_u[w.perm[j]] ^ w.in_flips[j] for j in range(3)]
            return _eval_kernel_3(u[0], u[1], u[2], variant=w.kernel_variant) ^ w.out_flip
        raw_u = [c0, c1, bit(x, w.axes[4]), bit(x, w.axes[5])]
        u = [raw_u[w.perm[j]] ^ w.in_flips[j] for j in range(4)]
        return _eval_kernel_4(u[0], u[1], u[2], u[3], variant=w.kernel_variant) ^ w.out_flip

    def target_prob(self, wi, x):
        w = self.worlds[wi - 1]
        if self.family == "iid_null":
            return 0.5
        if wi in (1, 2):
            if self.family == "cross_arity_shared" and w.arity == 4:
                # 4-ary world whose 3-ary core (u0&u1)^u2 has a mild 4th-bit modulation (+/- 0.14)
                base_v = self._base_invariant_bit(w, x)
                raw_u = [
                    _eval_bool_source(bit(x, w.axes[0]), bit(x, w.axes[1]), w.src0_mode),
                    _eval_bool_source(bit(x, w.axes[2]), bit(x, w.axes[3]), w.src1_mode),
                    bit(x, w.axes[4]),
                    bit(x, w.axes[5]),
                ]
                u3 = raw_u[w.perm[3]] ^ w.in_flips[3]
                if base_v:
                    return 0.94 if u3 else 0.80
                return 0.06 if u3 else 0.20
            return w.p_hi if self._base_invariant_bit(w, x) else w.p_lo

        # World 3 family-specific ground truths
        if self.family in ("rich_shared", "scarce_shared", "wrong_provisional_src", "cross_arity_shared", "same_struct_diff_params"):
            return w.p_hi if self._base_invariant_bit(w, x) else w.p_lo

        if self.family == "no_lower_concept":
            c0 = _eval_bool_source(bit(x, w.axes[0]), bit(x, w.axes[1]), w.src0_mode)
            v = c0 ^ bit(x, w.axes[4])
            return w.p_hi if v else w.p_lo

        if self.family == "wrong_upper_invariant":
            return w.p_hi if self._base_invariant_bit(w, x) else w.p_lo

        if self.family == "mutually_reinforcing_trap":
            # On b5==0: agrees with K*(c0, c_fake, r4) where c_fake = bit(axes[2]) (missing axes[3]!)
            # On b5==1: true law is completely different raw parity (axes[0] ^ axes[3] ^ axes[5])
            c0 = _eval_bool_source(bit(x, w.axes[0]), bit(x, w.axes[1]), w.src0_mode)
            c_fake = bit(x, w.axes[2])
            b5 = bit(x, w.axes[5])
            if b5 == 0:
                v = ((c0 & c_fake) ^ bit(x, w.axes[4]))
            else:
                v = bit(x, w.axes[0]) ^ bit(x, w.axes[3]) ^ bit(x, w.axes[4])
            return w.p_hi if v else w.p_lo

        if self.family == "partial_multi_exception":
            base_v = self._base_invariant_bit(w, x)
            b5 = bit(x, w.axes[5])
            idx_num = int(self.ident[-2:]) if self.ident[-2:].isdigit() else 1
            if idx_num == 1:
                v = base_v if b5 == 0 else (bit(x, w.axes[0]) ^ bit(x, w.axes[4]))
            else:
                exc1 = (b5 == 1 and bit(x, w.axes[0]) == 1)
                exc2 = (b5 == 0 and bit(x, w.axes[1]) == 1 and bit(x, w.axes[4]) == 1)
                v = (1 - base_v) if (exc1 or exc2) else base_v
            return w.p_hi if v else w.p_lo

        if self.family == "independent_no_common":
            v = bit(x, w.axes[0]) ^ bit(x, w.axes[3]) ^ bit(x, w.axes[5])
            return w.p_hi if v else w.p_lo

        raise ValueError(f"unhandled family: {self.family}")

    def build_crn_tables(self, max_reps=40):
        """Common Random Numbers (CRN) outcome tables indexed by (x, rep) so policies see identical outcomes on identical probes."""
        src_crn = {}
        for src_a in (0, 1):
            tbl = []
            for x in range(64):
                rng = stream(self.ident, f"di20-crn/w3/src/{src_a}/x{x}")
                p = self.source_prob(3, x, src_a)
                tbl.append([int(rng.random() < p) for _ in range(max_reps)])
            src_crn[src_a] = tbl
        tgt_crn = []
        for x in range(64):
            rng = stream(self.ident, f"di20-crn/w3/tgt/x{x}")
            p = self.target_prob(3, x)
            tgt_crn.append([int(rng.random() < p) for _ in range(max_reps)])
        return src_crn, tgt_crn
