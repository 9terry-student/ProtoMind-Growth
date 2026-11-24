"""Private simulator for H006 / WDG-01b. Never imported by Core or neural learners."""
from itertools import permutations, product

import numpy as np

SIGNED_PERMS = np.asarray(
    [np.eye(3)[:, order] * signs for order in permutations(range(3)) for signs in product((-1, 1), repeat=3)],
    dtype=float,
)


def signed_perm_map(rng):
    perm = rng.permutation(3)
    return np.eye(3)[:, perm] * rng.choice([-1.0, 1.0], 3)


def min_dist_to_signed_perms(mat):
    diffs = SIGNED_PERMS - np.asarray(mat)[None, :, :]
    return float(np.min(np.linalg.norm(diffs, axis=(1, 2))))


def haar_orthogonal(rng):
    z = rng.normal(0.0, 1.0, (3, 3))
    q, r = np.linalg.qr(z)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    q = q * d
    if rng.integers(2) == 1:
        q[:, 2] *= -1.0
    return q


def continuous_orthogonal_map(rng, reference_q=None, min_dist=0.65):
    for _ in range(512):
        q = haar_orthogonal(rng)
        rel = q if reference_q is None else (q.T @ reference_q)
        if min_dist_to_signed_perms(rel) >= min_dist:
            return q
    raise RuntimeError("failed to draw orthogonal matrix outside signed permutations")


def nonbijective_action_map(rng, ref_actions):
    """Map 3 local actions -> 2 physical actions (one aliased pair), strictly outside S_3."""
    pair = sorted(rng.choice(3, size=2, replace=False).tolist())
    other = [i for i in range(3) if i not in pair][0]
    phys = rng.choice(3, size=2, replace=False).tolist()
    arr = np.zeros(3, dtype=int)
    arr[pair[0]] = phys[0]
    arr[pair[1]] = phys[0]
    arr[other] = phys[1]
    return arr, {"aliased_local_pair": pair, "aliased_physical": int(phys[0]), "unique_local": int(other)}


class Mechanism:
    def __init__(self, seed, alt_family=False):
        r = np.random.default_rng(seed)
        self.alt_family = alt_family
        self.freq = r.uniform(1.6, 2.5, 2)
        self.phase = r.uniform(-0.4, 0.4, 2)
        self.gain = r.uniform(0.8, 1.2, 2)
        self.col = r.permutation(3)
        self.sign = r.choice([-1.0, 1.0], 2)
        self.matrix = np.array([[1.0, -0.63], [-0.82, -0.23], [0.38, 1.04]]) + r.normal(0.0, 0.08, (3, 2))
        if alt_family:
            # Smooth alternative nonlinear law family (same Lipschitz order, distinct structure)
            self.matrix = np.array([[-0.74, 0.92], [0.88, -0.45], [-0.42, -0.96]]) + r.normal(0.0, 0.08, (3, 2))

    def response(self, x):
        a, b, c = np.moveaxis(np.asarray(x)[..., self.col], -1, 0)
        if self.alt_family:
            f = 0.56 * np.cos(self.freq[0] * b + 0.8 * a * c + self.phase[0]) + 0.30 * np.tanh(2.1 * a)
            g = 0.55 * np.tanh(self.freq[1] * c - 0.85 * a * b + self.phase[1]) - 0.28 * np.sin(2.0 * b)
            tweaks = np.stack((0.18 * np.cos(2.7 * c), 0.18 * np.sin(2.5 * a)), axis=-1)
        else:
            f = 0.58 * np.tanh(self.freq[0] * a + 0.7 * b * c + self.phase[0]) + 0.27 * np.sin(2.3 * c)
            g = 0.57 * np.sin(self.freq[1] * b - 0.9 * a * c + self.phase[1]) + 0.24 * a
            tweaks = np.stack((0.17 * np.sin(3.0 * b), 0.17 * np.tanh(2.0 * c)), axis=-1)
        signal = np.stack((f, g), axis=-1) * self.gain * self.sign
        return signal[..., None, :] * self.matrix + tweaks[..., None, :] * np.array([[0.35], [-0.85], [1.1]])


class CoupledW4Mechanism:
    """Partially shared intermediate factor mechanism for auxiliary W4 selective revision."""
    def __init__(self, seed):
        r = np.random.default_rng(seed)
        self.base = Mechanism(seed + 17, alt_family=False)
        self.shared_freq = r.uniform(1.7, 2.4)
        self.shared_phase = r.uniform(-0.4, 0.4)
        self.shared_col = r.permutation(3)
        self.shared_act = np.array([0.85, -0.70, 0.55]) + r.normal(0.0, 0.06, 3)
        self.shared_weight = np.array([0.42, 0.38])  # ch0 and ch1 partially share h_shared

    def shared_factor(self, x):
        a, b, c = np.moveaxis(np.asarray(x)[..., self.shared_col], -1, 0)
        h = 0.65 * np.tanh(self.shared_freq * a - 0.8 * b * c + self.shared_phase) + 0.25 * np.cos(2.1 * b)
        return h[..., None] * self.shared_act  # (..., 3)

    def response(self, x, shifted=False, shift_mode="ch0_only"):
        y = self.base.response(x).copy()
        h = self.shared_factor(x)
        y[..., 0] += self.shared_weight[0] * h
        y[..., 1] += self.shared_weight[1] * h
        if shifted:
            if shift_mode == "ch0_only":
                # Only channel 0's private term reverses; shared factor & ch1 stay unchanged
                y[..., 0] = -0.82 * y[..., 0] + 0.24 * np.sin(2.4 * np.asarray(x)[..., 2, None])
            elif shift_mode == "shared_factor":
                # Intermediate shared factor reverses -> affects BOTH ch0 and ch1!
                y[..., 0] -= 2.0 * self.shared_weight[0] * h
                y[..., 1] -= 2.0 * self.shared_weight[1] * h
        return y


class World:
    def __init__(self, seed, family, stage, cfg, source_kind="related"):
        self.seed, self.family, self.stage, self.cfg = seed, family, stage, cfg
        self.source_kind = source_kind
        idx = "ABC".index(stage)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 916, idx]))

        # Compute A reference frame deterministically
        rng_a = np.random.default_rng(np.random.SeedSequence([seed, 916, 0]))
        a_q = signed_perm_map(rng_a)
        a_actions = rng_a.permutation(3)

        self.alias_meta = None
        self.cond_alias = None
        self.partial_mode = None
        self.rec_weights = None
        self.w2_affine = None
        self.w4_shift_step = None
        self.w4_shift_mode = None

        if stage == "A":
            self.q = a_q
            self.actions = a_actions
        elif stage == "B":
            self.q = signed_perm_map(rng)
            self.actions = rng.permutation(3)
            if np.array_equal(self.q, a_q):
                self.q[:, 0] *= -1.0
            if np.array_equal(self.actions, a_actions):
                self.actions = np.roll(self.actions, 1)
        else:
            # Stage C — family-specific transformations
            if family == "W1a":
                self.q = signed_perm_map(rng)
                self.actions = rng.permutation(3)
                if np.array_equal(self.q, a_q):
                    self.q[:, 0] *= -1.0
                if np.array_equal(self.actions, a_actions):
                    self.actions = np.roll(self.actions, 1)
            elif family == "W1b":
                # Continuous orthogonal rotation ONLY; actions unchanged vs A
                self.q = continuous_orthogonal_map(rng, reference_q=a_q, min_dist=0.65)
                self.actions = a_actions.copy()
            elif family == "W1c_rec":
                # Partial observation (sensor 2 masked to 0), linearly recoverable from (u0, u1)
                self.q = continuous_orthogonal_map(rng, reference_q=a_q, min_dist=0.65)
                self.actions = rng.permutation(3)
                if np.array_equal(self.actions, a_actions):
                    self.actions = np.roll(self.actions, 1)
                self.partial_mode = "recoverable_rank2"
                for _ in range(64):
                    w = rng.uniform(-0.65, 0.65, 2)
                    if np.linalg.norm(w) >= 0.45 and np.sum(np.abs(w)) <= 0.85:
                        self.rec_weights = w
                        break
            elif family == "W1c_unrec":
                # Principally unrecoverable partial observation: 2 of 3 latent axes masked to 0
                self.q = continuous_orthogonal_map(rng, reference_q=a_q, min_dist=0.65)
                self.actions = rng.permutation(3)
                self.partial_mode = "unrecoverable_rank1"
            elif family == "W1d_act":
                # Action semantic change + non-bijective aliasing ONLY; sensor fixed to A
                self.q = a_q.copy()
                self.actions, self.alias_meta = nonbijective_action_map(rng, a_actions)
            elif family == "W1d_cond":
                # State-conditional action aliasing ONLY; sensor fixed to A
                self.q = a_q.copy()
                base_act = rng.permutation(3)
                if np.array_equal(base_act, a_actions):
                    base_act = np.roll(base_act, 1)
                self.actions = base_act
                pair = rng.choice(3, size=2, replace=False).tolist()
                self.cond_alias = {
                    "aliased_local": int(pair[0]),
                    "partner_local": int(pair[1]),
                    "threshold_z0": 0.25,
                }
            elif family == "W1d_joint":
                # Continuous orthogonal sensor rotation + non-bijective action aliasing JOINTLY
                self.q = continuous_orthogonal_map(rng, reference_q=a_q, min_dist=0.65)
                self.actions, self.alias_meta = nonbijective_action_map(rng, a_actions)
            elif family == "W2":
                # Marginal-statistics & difficulty-matched non-shareable world with continuous rotation
                self.q = continuous_orthogonal_map(rng, reference_q=a_q, min_dist=0.65)
                self.actions = rng.permutation(3)
            elif family in ("W4_shift", "W4_no_shift"):
                self.q = signed_perm_map(rng)
                self.actions = rng.permutation(3)
                if np.array_equal(self.q, a_q):
                    self.q[:, 0] *= -1.0
                if np.array_equal(self.actions, a_actions):
                    self.actions = np.roll(self.actions, 1)
                if family == "W4_shift":
                    # Evaluator-private randomized shift step & mode
                    shift_rng = np.random.default_rng(np.random.SeedSequence([seed, 4444]))
                    self.w4_shift_step = int(shift_rng.choice([5, 7, 10, 13]))
                    # Alternate half ch0_only (selective) and half shared_factor (coupled)
                    self.w4_shift_mode = "ch0_only" if (seed % 2 == 1) else "shared_factor"
            else:
                raise ValueError(f"unknown family: {family}")

        # Underlying physics mechanism
        unusual = source_kind == "unrelated" and stage != "C"
        if family in ("W4_shift", "W4_no_shift"):
            self.mech = CoupledW4Mechanism(seed + (1903307 if unusual else 993))
        else:
            if stage == "C" and family == "W2":
                # Distinct smooth mechanism, affine-matched to A's channel marginals
                ref_mech = Mechanism(seed + 993, alt_family=False)
                self.mech = Mechanism(seed + 77113, alt_family=True)
                grid_rng = np.random.default_rng(seed + 5511)
                grid = grid_rng.uniform(-1.0, 1.0, (1024, 3))
                y_ref = ref_mech.response(grid)
                y_raw = self.mech.response(grid)
                mu_ref = y_ref.mean(axis=(0, 1))
                sd_ref = y_ref.std(axis=(0, 1))
                mu_raw = y_raw.mean(axis=(0, 1))
                sd_raw = np.maximum(y_raw.std(axis=(0, 1)), 1e-6)
                self.w2_affine = (mu_raw, sd_raw, mu_ref, sd_ref)
            else:
                self.mech = Mechanism(seed + (1903307 if unusual else 993), alt_family=unusual)

        # Sample latent states for menus, holdout, goals, passive
        self.menus = self._sample_latents(rng, (cfg[stage], cfg["menu"]))
        if stage == "B":
            self.menus = np.clip(0.88 * self.menus + 0.06, -1.0, 1.0)
        self.noise = rng.normal(0.0, 0.035, (cfg[stage], cfg["menu"], 3, 2))
        self.holdout = self._sample_latents(rng, (cfg["holdout"],))
        self.goals = self._sample_latents(rng, (cfg["goal_count"],), bound=0.80)
        self.goal_noise = rng.normal(0.0, 0.035, (cfg["goal_count"], cfg["goal_horizon"], 3, 2))
        self.passive = self._sample_latents(rng, (8,))
        self.passive_noise = rng.normal(0.0, 0.035, (8, 2))

    def _sample_latents(self, rng, shape, bound=1.0):
        if self.stage == "C" and self.partial_mode == "recoverable_rank2":
            # Latent state lives on a full-range 2D coupled linear manifold in C's rotated frame
            u = rng.uniform(-0.92 * bound, 0.92 * bound, shape + (2,))
            s2 = u[..., 0] * self.rec_weights[0] + u[..., 1] * self.rec_weights[1]
            s = np.concatenate((u, s2[..., None]), axis=-1)
            return s @ self.q.T
        if self.stage == "C" and self.partial_mode == "unrecoverable_rank1":
            # Full-range independent 3D latent state in C's rotated frame; sensors 1 & 2 masked
            s = rng.uniform(-0.95 * bound, 0.95 * bound, shape + (3,))
            return s @ self.q.T
        return rng.uniform(-bound, bound, shape + (3,))

    def encode(self, x):
        s = np.asarray(x, dtype=float) @ self.q
        if self.stage == "C" and self.partial_mode == "recoverable_rank2":
            out = s.copy()
            out[..., 2] = 0.0
            return out
        if self.stage == "C" and self.partial_mode == "unrecoverable_rank1":
            out = s.copy()
            out[..., 1:] = 0.0
            return out
        return s

    def _raw_response(self, x, n=0):
        x = np.asarray(x, dtype=float)
        if isinstance(self.mech, CoupledW4Mechanism):
            shifted = (self.stage == "C" and self.family == "W4_shift" and n >= self.w4_shift_step)
            return self.mech.response(x, shifted=shifted, shift_mode=self.w4_shift_mode)
        y = self.mech.response(x).copy()
        if self.w2_affine is not None:
            mu_raw, sd_raw, mu_ref, sd_ref = self.w2_affine
            y = (y - mu_raw) / sd_raw * sd_ref + mu_ref
        return y

    def mean(self, x, n=0):
        """Returns expected response indexed by LOCAL action (..., 3, 2)."""
        x = np.asarray(x, dtype=float)
        phys_y = self._raw_response(x, n=n)
        local_y = phys_y[..., self.actions, :].copy()
        if self.stage == "C" and self.cond_alias is not None:
            # When z0 <= threshold, aliased_local behaves identically to partner_local
            a_al = self.cond_alias["aliased_local"]
            a_pt = self.cond_alias["partner_local"]
            cond = (x[..., 0] <= self.cond_alias["threshold_z0"])[..., None]
            local_y[..., a_al, :] = np.where(cond, local_y[..., a_pt, :], local_y[..., a_al, :])
        return local_y

    def true_map_to(self, other):
        """Evaluator-only true linear map M* (x_C @ M* -> x_other) and action map alpha*."""
        if self.stage == "C" and self.partial_mode == "recoverable_rank2":
            rec = np.array([
                [1.0, 0.0, float(self.rec_weights[0])],
                [0.0, 1.0, float(self.rec_weights[1])],
                [0.0, 0.0, 0.0],
            ], dtype=float)
            sensor_mat = rec @ (self.q.T @ other.q)
        elif self.stage == "C" and self.partial_mode == "unrecoverable_rank1":
            proj = np.diag([1.0, 0.0, 0.0])
            sensor_mat = proj @ (self.q.T @ other.q)
        else:
            sensor_mat = self.q.T @ other.q
        inv_other = np.argsort(other.actions)
        action_map = inv_other[self.actions].tolist()
        info = {
            "sensor": sensor_mat.tolist(),
            "actions": action_map,
            "is_orthogonal": bool(np.allclose(sensor_mat.T @ sensor_mat, np.eye(3), atol=1e-6)),
            "min_dist_to_signed_perms": min_dist_to_signed_perms(sensor_mat),
            "is_bijective_action": len(set(action_map)) == 3,
            "partial_mode": self.partial_mode,
            "cond_alias": self.cond_alias,
            "alias_meta": self.alias_meta,
            "w4_shift_step": self.w4_shift_step,
            "w4_shift_mode": self.w4_shift_mode,
        }
        return info

    def potential_goal(self, goal, step, x, local_action):
        x = np.asarray(x, dtype=float)
        # Resolve physical action (accounting for conditional aliasing)
        if self.stage == "C" and self.cond_alias is not None and local_action == self.cond_alias["aliased_local"]:
            eff_local = self.cond_alias["partner_local"] if x[0] <= self.cond_alias["threshold_z0"] else local_action
        else:
            eff_local = local_action
        physical = int(self.actions[eff_local])
        y = self._raw_response(x, n=self.cfg["C"])[physical] + self.goal_noise[goal, step, physical]
        transition = np.array([[0.12, -0.38, 0.32], [-0.26, 0.27, 0.42], [0.37, 0.20, -0.32]])[physical]
        nx = np.clip(0.62 * x + transition + 0.11 * np.array([y[0], y[1], y[0] - y[1]]), -1.0, 1.0)
        if self.stage == "C" and self.partial_mode == "recoverable_rank2":
            # Keep goal dynamics on the same recoverable 2D coupled manifold
            s = nx @ self.q
            u = np.clip(s[:2], -0.92, 0.92)
            s2 = u[0] * self.rec_weights[0] + u[1] * self.rec_weights[1]
            nx = np.array([u[0], u[1], s2]) @ self.q.T
        return y, nx

    def goal_oracle(self, goal, channel):
        def best(x, step, total):
            if step == self.cfg["goal_horizon"] or total >= 0.82:
                return 0.0
            return max(
                float(y[channel]) + best(nx, step + 1, total + float(y[channel]))
                for y, nx in (self.potential_goal(goal, step, x, a) for a in range(3))
            )
        return best(self.goals[goal], 0, 0.0)
