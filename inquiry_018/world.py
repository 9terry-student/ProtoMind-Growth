"""External 8-family independent 3-world chain generator (+ W4 autonomous recall) for H-B-INQUIRY-018."""
from dataclasses import dataclass

from inquiry_010.world import bit, relation
from world_discovery_b.worlds import stream


def nonadditive_kernel3(rng):
    """Non-degenerate, non-additive 3-input Boolean kernel (cannot be solved by additive logit)."""
    mode = rng.randrange(3)
    flip = rng.randrange(2)
    tbl = []
    for idx in range(8):
        u0, u1, u2 = (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
        if mode == 0:
            v = (u0 ^ u1 ^ u2) ^ flip
        elif mode == 1:
            v = ((u0 & u1) ^ u2) ^ flip
        else:
            v = ((u0 ^ u1) | (u1 & u2)) ^ flip
        tbl.append(v)
    return tuple(tbl)


def distinct_kernel3(rng, avoid):
    while True:
        k = nonadditive_kernel3(rng)
        if k != avoid and k != tuple(1 - b for b in avoid):
            return k


@dataclass(frozen=True)
class SingleWorld:
    world_idx: int
    axes: tuple       # independent sensor permutation (6 bits)
    sources: tuple    # (f_tbl, g_tbl) independent 2-bit Boolean source laws
    sealed: tuple
    extrap_contexts: tuple
    extrap_triple: tuple

    @property
    def live(self):
        return [x for x in range(64) if x not in self.sealed]

    def factors(self, x):
        a, b, c, d, _, _ = self.axes
        return self.sources[0][2 * bit(x, a) + bit(x, b)], self.sources[1][2 * bit(x, c) + bit(x, d)]


@dataclass(frozen=True)
class WorldChain18:
    ident: str
    family: str
    worlds: tuple         # (W1, W2, W3) each with completely independent sensors & source concepts!
    shared_k3: tuple      # hidden 3-input relational invariant
    alt_k3_w1: tuple      # distinct non-unifiable kernels
    alt_k3_w2: tuple
    alt_k3_w3: tuple
    alt_k2: tuple         # 2-input slice for partial_shared
    raw_trap_map: tuple   # raw 2-bit law for surface_similarity_trap
    conj_vals: tuple      # 2-bit exception quadrant for principle_revision
    w3_arg_perm: tuple    # hidden permutation + polarity in W3 (ZERO oracle alignment given to Core!)
    w3_in_flips: tuple
    w3_out_flip: int
    recall_mode: str      # "REAPPEAR_W1", "MODIFIED_W1", or "UNRELATED"

    @classmethod
    def generate(cls, ident, family, nsealed=20):
        rng = stream(ident, "di18-chain")
        shared_k3 = nonadditive_kernel3(rng)
        alt_w1 = distinct_kernel3(rng, shared_k3)
        alt_w2 = distinct_kernel3(rng, alt_w1)
        alt_w3 = distinct_kernel3(rng, alt_w2)
        alt_k2 = relation(rng)
        raw_trap = relation(rng)
        conj_vals = (rng.randrange(2), rng.randrange(2))
        w3_perm = [0, 1, 2]
        rng.shuffle(w3_perm)
        w3_in_flips = tuple(rng.randrange(2) for _ in range(3))
        w3_out_flip = rng.randrange(2)
        recall_modes = ("REAPPEAR_W1", "MODIFIED_W1", "UNRELATED")
        recall_mode = recall_modes[sum(ord(ch) for ch in ident) % 3]

        wlist = []
        for wi in (1, 2, 3):
            wrng = stream(ident, f"di18-world-{wi}")
            axes = list(range(6))
            wrng.shuffle(axes)
            f_tbl, g_tbl = relation(wrng), relation(wrng)
            keys = list(range(64))
            stream(ident, f"di18-split-{wi}").shuffle(keys)

            extrap_ctx = ()
            extrap_tr = ()
            if wi == 3 and family == "structural_extrapolation":
                # Seal ALL contexts matching one entire (f3, g3, b4) triple in W3 (0 live observations!)
                a, b, c, d, e, _ = axes
                groups = {}
                for x in range(64):
                    f3 = f_tbl[2 * bit(x, a) + bit(x, b)]
                    g3 = g_tbl[2 * bit(x, c) + bit(x, d)]
                    b4 = bit(x, e)
                    groups.setdefault((f3, g3, b4), []).append(x)
                tr, xs = max(groups.items(), key=lambda item: (1 if 4 <= len(item[1]) <= 8 else 0, len(item[1]), item[0]))
                held = list(xs)
                rem = [x for x in keys if x not in held]
                sealed = tuple(sorted(held + rem[: nsealed - len(held)]))
                extrap_ctx = tuple(sorted(held))
                extrap_tr = tr
            else:
                sealed = tuple(sorted(keys[:nsealed]))
            wlist.append(SingleWorld(wi, tuple(axes), (f_tbl, g_tbl), sealed, extrap_ctx, extrap_tr))

        return cls(
            ident=ident,
            family=family,
            worlds=tuple(wlist),
            shared_k3=shared_k3,
            alt_k3_w1=alt_w1,
            alt_k3_w2=alt_w2,
            alt_k3_w3=alt_w3,
            alt_k2=alt_k2,
            raw_trap_map=raw_trap,
            conj_vals=conj_vals,
            w3_arg_perm=tuple(w3_perm),
            w3_in_flips=w3_in_flips,
            w3_out_flip=w3_out_flip,
            recall_mode=recall_mode,
        )

    def eval_k3(self, kernel, u0, u1, u2, apply_w3_sym=False):
        if apply_w3_sym:
            raw = [u0, u1, u2]
            b = [raw[self.w3_arg_perm[i]] ^ self.w3_in_flips[i] for i in range(3)]
            val = kernel[4 * b[0] + 2 * b[1] + b[2]]
            return val ^ self.w3_out_flip
        return kernel[4 * u0 + 2 * u1 + u2]

    def source_prob(self, wi, x, action):
        w = self.worlds[wi - 1]
        f, g = w.factors(x)
        return 0.07 + 0.86 * (f if action == 0 else g)

    def target_prob(self, wi, x):
        w = self.worlds[wi - 1]
        f, g = w.factors(x)
        b4, b5 = bit(x, w.axes[4]), bit(x, w.axes[5])

        if wi in (1, 2):
            if self.family == "non_unifiable":
                k = self.alt_k3_w1 if wi == 1 else self.alt_k3_w2
                return 0.06 + 0.88 * self.eval_k3(k, f, g, b4)
            if self.family == "partial_shared":
                # Slice b4 == 0 shares shared_k3[0..3]; slice b4 == 1 differs between W1 and W2!
                if b4 == 0:
                    return 0.06 + 0.88 * self.shared_k3[2 * f + g]
                other = self.alt_k2[2 * f + g] if wi == 1 else (1 - self.alt_k2[2 * f + g])
                return 0.06 + 0.88 * other
            # All other families establish a clean shared invariant across W1 and W2 (with W2 polarity flip!)
            if wi == 1:
                return 0.06 + 0.88 * self.eval_k3(self.shared_k3, f, g, b4)
            # W2 has permuted argument order (g, f, 1-b4) so raw similarity is zero!
            return 0.06 + 0.88 * self.eval_k3(self.shared_k3, g, f, 1 - b4)

        # ---- World 3 (Independent Transfer / Falsification World) ----
        if self.family == "iid_null":
            return 0.5
        if self.family == "non_unifiable":
            return 0.06 + 0.88 * self.eval_k3(self.alt_k3_w3, f, g, b4)
        if self.family in ("shared_structure", "structural_extrapolation"):
            return 0.06 + 0.88 * self.eval_k3(self.shared_k3, f, g, b4, apply_w3_sym=True)
        if self.family == "partial_shared":
            # Shares the 2-input slice ONLY when b4 == 0; when b4 == 1 obeys a brand-new world-3 law!
            if b4 == 0:
                return 0.06 + 0.88 * self.shared_k3[2 * f + g]
            return 0.06 + 0.88 * self.raw_trap_map[2 * bit(x, w.axes[0]) + b5]
        if self.family == "surface_similarity_trap":
            # Raw 2-bit sensor law unrelated to shared invariant (agrees superficially ~50% of time)
            return 0.06 + 0.88 * self.raw_trap_map[2 * b4 + b5]
        if self.family == "spurious_unification_trap":
            # Agrees with shared invariant ONLY on b5 == 0; FLIPS on discriminating intervention b5 == 1!
            base = self.eval_k3(self.shared_k3, f, g, b4, apply_w3_sym=True)
            val = base if b5 == 0 else (1 - base)
            return 0.06 + 0.88 * val
        if self.family == "principle_revision":
            # Shared invariant holds on 75%, FLIPS on hidden 2-bit conjunctive exception quadrant (25%)!
            base = self.eval_k3(self.shared_k3, f, g, b4, apply_w3_sym=True)
            in_exc = (bit(x, w.axes[0]) == self.conj_vals[0]) and (b5 == self.conj_vals[1])
            val = (1 - base) if in_exc else base
            return 0.06 + 0.88 * val
        raise ValueError(f"unknown family: {self.family}")

    def recall_w4_prob(self, x):
        """Autonomous recall world (uses W1's sensor coordinates, NO world-ID hint given to Core!)."""
        w1 = self.worlds[0]
        p1 = self.target_prob(1, x)
        if self.recall_mode == "REAPPEAR_W1":
            return p1
        if self.recall_mode == "MODIFIED_W1":
            # Modified W1: holds on b5==0, flips on b5==1
            return p1 if bit(x, w1.axes[5]) == 0 else (1.0 - p1)
        # UNRELATED: fresh raw law on W1's (axes[4], axes[5])
        return 0.06 + 0.88 * self.raw_trap_map[2 * bit(x, w1.axes[4]) + bit(x, w1.axes[5])]
