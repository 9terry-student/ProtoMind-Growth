"""Eight world families (7 static structural + 1 brand-new stateful delayed-effect temporal family) for H-B-INQUIRY-021."""
from dataclasses import dataclass

from inquiry_010.world import bit
from world_discovery_b.worlds import stream

P_HI = 0.94
P_LO = 0.06


def _xor(a, b):
    return a ^ b


def _or(a, b):
    return a | b


def _mux(s, a, b):
    return a if s else b


def _maj3(a, b, c):
    return 1 if (a + b + c) >= 2 else 0


@dataclass(frozen=True)
class StaticWorld21:
    world_idx: int
    axes: tuple
    live: tuple
    sealed: tuple
    unseen_extrap_mask: tuple
    variant: int


class StaticChain21:
    """Static multi-world chain (W1, W2 -> W3, plus W4 on partial_and_revision) testing operator invention,
    multi-layer composition, counterexample local revision, and negative controls.
    """

    def __init__(self, ident, family, worlds):
        self.ident = ident
        self.family = family
        self.worlds = worlds  # tuple of StaticWorld21 for W1, W2, W3 (+ W4 if partial_and_revision)

    @classmethod
    def generate(cls, ident, family, nsealed=20):
        rng = stream(ident, f"di21-static/{family}")
        idx_num = int(ident[-2:]) if ident[-2:].isdigit() else 1
        n_worlds = 4 if family == "partial_and_revision" else 3
        worlds = []
        for wi in range(1, n_worlds + 1):
            axes = list(range(6))
            rng.shuffle(axes)
            axes = tuple(axes)
            all_x = list(range(64))
            rng.shuffle(all_x)
            unseen_mask = [0] * 64

            if wi == 3 and family in ("deep_multilayer_comp", "hard_beyond_shallow"):
                # Hold out one specific 4-bit input combination from live W3 training for structural extrapolation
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

            worlds.append(StaticWorld21(
                world_idx=wi,
                axes=axes,
                live=live,
                sealed=sealed,
                unseen_extrap_mask=tuple(unseen_mask),
                variant=(idx_num % 3),
            ))
        return cls(ident, family, tuple(worlds))

    def target_bit(self, wi, x):
        w = self.worlds[wi - 1]
        b = [bit(x, w.axes[i]) for i in range(6)]
        v = w.variant

        if self.family == "repeated_subexpr":
            # Core sub-operator is XOR (v=0,1) or OR (v=2), requiring 6-9 nodes in {not, and}
            if v in (0, 1):
                if wi == 1:
                    return _xor(b[0], b[1])
                if wi == 2:
                    return _xor(b[0], b[1]) & b[2]
                # W3 combines reusable XOR with new axes: XOR(b0, b1) ^ b2 or XOR(b0, b1) & (1 - b2)
                return _xor(_xor(b[0], b[1]), b[2]) if v == 0 else (_xor(b[0], b[1]) & (1 - b[2]))
            else:
                if wi == 1:
                    return _or(b[0], b[1])
                if wi == 2:
                    return _or(b[0], b[1]) & b[2]
                return _or(b[0], b[1]) & _or(b[2], b[3])

        if self.family == "deep_multilayer_comp":
            # True multi-layer hierarchy:
            # W1: Level-1 OP_1(a,b) = XOR(a,b) (9 nodes in {not, and})
            # W2: Level-2 OP_2(a,b,c) = XOR(XOR(a,b), c) (19 nodes in {not, and}, 5 nodes with OP_1!)
            # W3: 4-bit parity XOR(XOR(b0,b1), XOR(b2,b3)) (29 nodes in {not, and}, 7 nodes with OP_1 / 5 with OP_2!)
            if wi == 1:
                return _xor(b[0], b[1])
            if wi == 2:
                return _xor(_xor(b[0], b[1]), b[2])
            if v == 0:
                return _xor(_xor(b[0], b[1]), _xor(b[2], b[3]))
            if v == 1:
                return _xor(_xor(_xor(b[0], b[1]), b[2]), b[3])
            return _xor(_xor(b[0], b[1]), (b[2] & b[3]))

        if self.family == "surface_similar_diff_comp":
            # W1/W2 teach XOR; W3 has same 50% positive rate but requires MAJ3 (different structure!)
            if wi == 1:
                return _xor(b[0], b[1])
            if wi == 2:
                return _xor(b[0], b[1]) ^ b[2]
            return _maj3(b[0], b[1], b[2])

        if self.family == "hard_beyond_shallow":
            # Deep nested nonlinear combinations hard for shallow {not, and}
            if wi == 1:
                return _xor(b[0], b[1])
            if wi == 2:
                return _or(b[0], b[1])
            # W3: MUX-like or XOR-OR composition (15-21 nodes in {not, and}, 5 nodes with OP_1 + OP_2!)
            if v == 0:
                return _xor(_or(b[0], b[1]), _xor(b[2], b[3]))
            if v == 1:
                return _mux(b[0], _xor(b[1], b[2]), b[3])
            return _or(_xor(b[0], b[1]), _xor(b[2], b[3]))

        if self.family == "partial_and_revision":
            # Exp C: W1 teaches XOR(b0, b1); W2 teaches XOR(b0, b1) & b2;
            # W3 has counterexample exception: XOR(b0, b1) when b3==0, flipped/replaced when b3==1!
            # W4 reuses preserved valid W1 sub-operator XOR(b0, b1) in a clean new context XOR(b0, b1) ^ b2!
            if wi == 1:
                return _xor(b[0], b[1])
            if wi == 2:
                return _xor(b[0], b[1]) & b[2]
            if wi == 3:
                return _xor(b[0], b[1]) if b[3] == 0 else (1 - _xor(b[0], b[1]))
            return _xor(_xor(b[0], b[1]), b[2])

        if self.family == "no_common_structure":
            # Completely distinct structures across W1, W2, W3
            if wi == 1:
                return b[0] & b[1]
            if wi == 2:
                return _maj3(b[0], b[1], b[2])
            return (1 - b[0]) & (b[1] | (1 - b[2]))

        if self.family == "iid_null":
            return 0

        raise ValueError(f"unknown static family: {self.family}")

    def target_prob(self, wi, x):
        if self.family == "iid_null":
            return 0.5
        return P_HI if self.target_bit(wi, x) else P_LO


class StatefulDelayedTemporalChain21:
    """Brand-new sequential state-transition + 1-step delayed-effect world family (`stateful_delayed_temporal`).

    At each step t:
      - Exogenous sensor s_t in {0, 1}, action a_t in {0, 1}
      - Hidden latent binary state z_t in {0, 1} (NEVER exposed directly to Core!)
      - State transitions: z_{t+1} = z_t ^ a_t (toggled by action!)
      - Observation vector handed to Core is 6-bit temporal history:
          bit 0: s_t, bit 1: a_t, bit 2: s_{t-1}, bit 3: a_{t-1}, bit 4: y_{t-1}, bit 5: s_{t-2}
        (permuted independently per world T1, T2, T3!)
      - T1: y_t depends on delayed non-primitive composition XOR(s_t, s_{t-1})
      - T2: y_t depends on delayed action-sensor composition XOR(s_t, a_{t-1})
      - T3: y_t depends on stateful+delayed composition XOR(XOR(s_t, s_{t-1}), y_{t-1} ^ a_{t-1})
            where y_{t-1} ^ a_{t-1} tracks latent transition feedback!
    """

    def __init__(self, ident, perms, variant):
        self.ident = ident
        self.family = "stateful_delayed_temporal"
        self.perms = perms  # per-world channel permutation of the 6 history bits
        self.variant = variant

    @classmethod
    def generate(cls, ident):
        rng = stream(ident, "di21-temporal")
        idx_num = int(ident[-2:]) if ident[-2:].isdigit() else 1
        perms = []
        for _ in range(3):
            p = list(range(6))
            rng.shuffle(p)
            perms.append(tuple(p))
        return cls(ident, tuple(perms), idx_num % 3)

    def simulate_rollout(self, wi, n_steps, tag):
        """Simulate an executable sequential rollout returning list of (obs6_int, y_t, true_p_t)."""
        rng_in = stream(self.ident, f"di21-temp-in/{wi}/{tag}")
        rng_y = stream(self.ident, f"di21-temp-y/{wi}/{tag}")
        perm = self.perms[wi - 1]

        s_prev2, s_prev1, a_prev1, y_prev1 = 0, 0, 0, 0
        z = 0
        trace = []
        for _ in range(n_steps):
            s_t = rng_in.randrange(2)
            a_t = rng_in.randrange(2)
            raw_hist = [s_t, a_t, s_prev1, a_prev1, y_prev1, s_prev2]
            obs6 = 0
            for idx, ch in enumerate(perm):
                if raw_hist[ch]:
                    obs6 |= (1 << idx)

            if wi == 1:
                true_bit = _xor(s_t, s_prev1)
            elif wi == 2:
                true_bit = _xor(s_t, a_prev1)
            else:
                # T3 combines delayed sensor XOR with observable transition feedback (y_{t-1} ^ a_{t-1})
                if self.variant == 0:
                    true_bit = _xor(_xor(s_t, s_prev1), _xor(y_prev1, a_prev1))
                elif self.variant == 1:
                    true_bit = _xor(_xor(s_t, s_prev2), a_prev1)
                else:
                    # Genuine partial-observability stateful rule: z_t toggled by a_{t-1}, coupled with s_t ^ s_{t-1}
                    true_bit = _xor(_xor(s_t, s_prev1), z)
            p_t = P_HI if true_bit else P_LO
            y_t = int(rng_y.random() < p_t)
            trace.append((obs6, y_t, p_t))

            # Advance latent state and delayed buffers
            z = _xor(z, a_t)
            s_prev2 = s_prev1
            s_prev1 = s_t
            a_prev1 = a_t
            y_prev1 = y_t
        return trace
