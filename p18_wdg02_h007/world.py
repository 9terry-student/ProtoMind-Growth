"""Private simulator for H007 / WDG-02 (W5_A through W5_F). Never imported by Core or rivals."""
import numpy as np

from p18_wdg01_h006.world import continuous_orthogonal_map, signed_perm_map


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


class W5Physics:
    """Hidden physics generator for W5_A..W5_F with 3D state, 3 actions, 4 outputs."""
    def __init__(self, seed, family):
        self.seed = seed
        self.family = family
        r = np.random.default_rng(np.random.SeedSequence([seed, 7701]))

        # Base nonlinear parameters for 4 genuinely independent private output channels x 3 actions
        self.col = r.permutation(3)
        self.freq = r.uniform(1.3, 1.9, (4, 2))
        self.phase = r.uniform(-0.8, 0.8, (4, 2))
        # Distinct per-channel random directions so private outputs are genuinely uncorrelated!
        raw_u = np.array([
            [1.0, 0.2, -0.2],
            [-0.2, 1.0, 0.2],
            [0.2, -0.2, 1.0],
            [0.65, -0.65, 0.40],
        ], dtype=float)
        # Random orthogonal rotation of private basis per world root
        q_priv, _ = np.linalg.qr(r.normal(0.0, 1.0, (3, 3)))
        self.priv_u = raw_u @ q_priv
        self.priv_v = np.roll(raw_u, 1, axis=0) @ q_priv
        self.act_mat = r.normal(0.0, 0.45, (3, 4))
        # Ensure distinct action profiles
        self.act_mat += np.array([
            [0.85, -0.55, 0.40, -0.70],
            [-0.65, 0.80, -0.50, 0.55],
            [0.35, 0.45, -0.85, 0.65],
        ])

        # Family-specific hidden structure (NEVER exposed to Core!)
        self.cond_subtype = None
        self.gate_vec = None
        self.gate_thresh = 0.0
        self.gate_pair = (0, 1)
        self.regime1_act_mat = None

        self.shared_subset = []
        self.indep_output = 3
        self.shared_loadings = np.zeros(4)
        self.shared_freq = float(r.uniform(1.5, 2.3))
        self.shared_phase = float(r.uniform(-0.35, 0.35))
        self.shared_act = np.array([1.05, -0.90, 0.70]) + r.normal(0.0, 0.08, 3)

        self.shift_step = None
        self.shift_mode = None
        self.private_shift_out = None

        if family == "W5_A":
            # Diverse hidden condition structures across independent roots
            subtypes = ("oblique_hyperplane", "smooth_continuous_gate", "bilinear_interaction_gate")
            self.cond_subtype = subtypes[(seed - 1) % 3]
            v = r.normal(0.0, 1.0, 3)
            # Ensure genuinely oblique (not axis-aligned)
            v = v / (np.linalg.norm(v) + 1e-8)
            if np.max(np.abs(v)) > 0.85:
                v = np.array([0.62, -0.58, 0.53]) * r.choice([-1.0, 1.0], 3)
                v /= np.linalg.norm(v)
            self.gate_vec = v
            self.gate_thresh = float(r.uniform(-0.18, 0.18))
            self.gate_pair = tuple(sorted(r.choice(3, size=2, replace=False).tolist()))
            # Second regime reverses/remaps action semantics strongly
            self.regime1_act_mat = -0.95 * self.act_mat[[1, 2, 0], :]

        elif family in ("W5_B", "W5_E"):
            perm_out = r.permutation(4).tolist()
            self.shared_subset = sorted(perm_out[:3])
            self.indep_output = int(perm_out[3])
            for c in self.shared_subset:
                self.shared_loadings[c] = float(r.choice([-1.0, 1.0]) * r.uniform(0.75, 1.05))
            if family == "W5_E":
                sr = np.random.default_rng(np.random.SeedSequence([seed, 7799]))
                self.shift_step = int(sr.choice([14, 18, 22]))
                self.shift_mode = "shared_factor_shift" if (seed % 2 == 1) else "private_branch_shift"
                self.private_shift_out = int(self.shared_subset[0])

        elif family == "W5_C":
            # Outputs 0 & 1 share functional form on x0 vs x1 so they correlate strongly when x0 ~= x1,
            # but are completely independent when x0 != x1 under intervention!
            self.c_freq = float(r.uniform(1.6, 2.2))
            self.c_phase = float(r.uniform(-0.3, 0.3))
            self.c_act = np.array([0.95, -0.80, 0.60])

    def gate_value(self, x):
        x = np.asarray(x, dtype=float)
        if self.family != "W5_A":
            return np.zeros(x.shape[:-1], dtype=float)
        if self.cond_subtype == "oblique_hyperplane":
            return (x @ self.gate_vec > self.gate_thresh).astype(float)
        if self.cond_subtype == "smooth_continuous_gate":
            return _sigmoid(9.0 * (x @ self.gate_vec - self.gate_thresh))
        # bilinear_interaction_gate: x_i * x_j > thresh
        i, j = self.gate_pair
        return (x[..., i] * x[..., j] > self.gate_thresh).astype(float)

    def shared_factor(self, x):
        x = np.asarray(x, dtype=float)
        a, b, c = np.moveaxis(x[..., self.col], -1, 0)
        h = 0.78 * np.tanh(self.shared_freq * a + 0.55 * b * c + self.shared_phase) + 0.30 * np.sin(1.8 * b)
        return h[..., None] * self.shared_act  # (..., 3)

    def _base_private(self, x, scale=1.0):
        x = np.asarray(x, dtype=float)
        outs = []
        for ch in range(4):
            u = x @ self.priv_u[ch]
            v = x @ self.priv_v[ch]
            f = 0.58 * np.tanh(self.freq[ch, 0] * u + self.phase[ch, 0]) + \
                0.30 * np.sin(self.freq[ch, 1] * v + 0.35 * u * v + self.phase[ch, 1])
            outs.append(f)
        sig = np.stack(outs, axis=-1) * scale  # (..., 4)
        return sig[..., None, :] * self.act_mat  # (..., 3, 4)

    def response(self, x, step=0, stage="C"):
        x = np.asarray(x, dtype=float)
        if self.family == "W5_A":
            base = self._base_private(x, scale=0.85)
            # Strong distinct Regime 0 vs Regime 1 physical laws (cannot be flattened by smooth global RFF!)
            g = self.gate_value(x)[..., None, None]  # (..., 1, 1)
            reg0 = base + np.array([
                [0.55, -0.45, 0.40, -0.50],
                [-0.45, 0.55, -0.45, 0.40],
                [0.35, 0.40, -0.45, 0.45],
            ])
            alt_sig = np.stack([
                0.60 * np.cos(self.freq[ch, 0] * (x @ self.priv_v[ch]) + self.phase[ch, 1]) +
                0.38 * np.tanh(1.6 * (x @ self.priv_u[ch]))
                for ch in range(4)
            ], axis=-1)
            reg1 = alt_sig[..., None, :] * self.regime1_act_mat + np.array([
                [-0.65, 0.55, -0.50, 0.60],
                [0.65, -0.55, 0.55, -0.50],
                [-0.50, -0.45, 0.55, -0.55],
            ])
            # Explicit regime bonus on output 0 for non-greedy 3-step boundary crossing
            reg1[..., 0] += 0.55
            return (1.0 - g) * reg0 + g * reg1

        if self.family in ("W5_B", "W5_E"):
            # Small private residual for shared outputs, full private law for independent output
            priv = self._base_private(x, scale=0.22)
            full_ind = self._base_private(x, scale=0.95)[..., self.indep_output]
            priv[..., self.indep_output] = full_ind
            h = self.shared_factor(x)  # (..., 3)
            y = priv + h[..., None] * self.shared_loadings  # (..., 3, 4)
            if self.family == "W5_E" and stage == "C" and self.shift_step is not None and step >= self.shift_step:
                if self.shift_mode == "shared_factor_shift":
                    # Shared intermediate factor reverses -> impacts ALL outputs in shared_subset!
                    y = y - 2.0 * (h[..., None] * self.shared_loadings)
                else:
                    # Only one output's private branch shifts strongly -> shared factor & siblings intact!
                    c0 = self.private_shift_out
                    a, b, c = np.moveaxis(x[..., self.col], -1, 0)
                    y[..., c0] = y[..., c0] - 1.05 * np.tanh(1.9 * b[..., None] + 0.4) * self.act_mat[:, c0] - 0.65
            return y

        if self.family == "W5_C":
            # Outputs 0 and 1 depend on x0 and x1 respectively with identical form (spurious corr when x0 ~= x1)
            y = self._base_private(x, scale=0.80)
            f0 = 0.78 * np.tanh(self.c_freq * x[..., 0] + self.c_phase) + 0.25 * np.sin(1.9 * x[..., 0])
            f1 = 0.78 * np.tanh(self.c_freq * x[..., 1] + self.c_phase) + 0.25 * np.sin(1.9 * x[..., 1])
            y[..., 0] = f0[..., None] * self.c_act
            y[..., 1] = f1[..., None] * self.c_act
            return y

        if self.family == "W5_D":
            # Outputs 0,1 depend ONLY on observable (x0, x1) independently; outputs 2,3 depend strongly on HIDDEN x2!
            f0 = 0.72 * np.tanh(1.6 * x[..., 0] + 0.2 * x[..., 1]) + 0.20 * np.cos(1.5 * x[..., 0])
            f1 = 0.72 * np.sin(1.6 * x[..., 1] - 0.2 * x[..., 0]) + 0.20 * np.tanh(1.5 * x[..., 1])
            # Hidden x2 dominates outputs 2 and 3 (smooth in x2 so unmasked Stage A is easy, masked Stage C is unidentifiable!)
            f2 = 0.92 * np.tanh(1.7 * x[..., 2] + 0.15 * x[..., 0]) + 0.30 * np.sin(1.7 * x[..., 2])
            f3 = 0.90 * np.sin(1.6 * x[..., 2] - 0.15 * x[..., 1]) + 0.30 * np.cos(1.6 * x[..., 2])
            sig = np.stack((f0, f1, f2, f3), axis=-1)
            y = sig[..., None, :] * self.act_mat
            return y

        # W5_F: stationary single-regime smooth law (no split, no shift; transient outliers added in obs noise)
        return self._base_private(x, scale=0.85)


class World:
    def __init__(self, seed, family, stage, cfg):
        self.seed, self.family, self.stage, self.cfg = seed, family, stage, cfg
        idx = "ABC".index(stage)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 7741, idx]))
        rng_a = np.random.default_rng(np.random.SeedSequence([seed, 7741, 0]))
        a_q = signed_perm_map(rng_a)
        a_act = rng_a.permutation(3)

        self.phys = W5Physics(seed, family)
        if stage == "A":
            self.q = a_q
            self.actions = a_act
        elif stage == "B":
            self.q = signed_perm_map(rng)
            self.actions = rng.permutation(3)
            if np.array_equal(self.q, a_q):
                self.q[:, 0] *= -1.0
            if np.array_equal(self.actions, a_act):
                self.actions = np.roll(self.actions, 1)
        else:
            # Stage C: continuous orthogonal rotation for W5_A/W5_B (cross-world reuse!), signed perm for W5_C..F
            if family in ("W5_A", "W5_B"):
                self.q = continuous_orthogonal_map(rng, reference_q=a_q, min_dist=0.65)
            else:
                self.q = signed_perm_map(rng)
                if np.array_equal(self.q, a_q):
                    self.q[:, 0] *= -1.0
            self.actions = rng.permutation(3)
            if np.array_equal(self.actions, a_act):
                self.actions = np.roll(self.actions, 1)

        n_steps = cfg[f"source_{stage}"] if stage in ("A", "B") else cfg["target_C"]
        self.n_steps = n_steps

        # Sample menus
        if family == "W5_C":
            # Observational menus lie mostly near x0 ~= x1 (inducing strong spurious correlation r > 0.85!),
            # while 1 of the 6 menu items is off-manifold so active inquiry can break the correlation!
            base_m = rng.uniform(-1.0, 1.0, (n_steps, cfg["menu"], 3))
            base_m[:, :-1, 1] = np.clip(base_m[:, :-1, 0] + rng.normal(0.0, 0.08, (n_steps, cfg["menu"] - 1)), -1.0, 1.0)
            # Item -1 is genuinely off-manifold (x1 ~= -x0)
            base_m[:, -1, 1] = np.clip(-base_m[:, -1, 0] + rng.normal(0.0, 0.15, n_steps), -1.0, 1.0)
            self.menus = base_m
        else:
            self.menus = rng.uniform(-1.0, 1.0, (n_steps, cfg["menu"], 3))

        # Observation noise (+ transient outlier bursts in W5_F!)
        self.noise = rng.normal(0.0, 0.032, (n_steps, cfg["menu"], 3, 4))
        self.outlier_steps = []
        if family == "W5_F" and stage == "C":
            # 12% transient outlier steps with +/-0.85 spikes (NO law shift, NO split!)
            n_out = max(3, int(round(0.12 * n_steps)))
            self.outlier_steps = sorted(rng.choice(n_steps, size=n_out, replace=False).tolist())
            for st in self.outlier_steps:
                self.noise[st] += rng.choice([-0.85, 0.85], size=(cfg["menu"], 3, 4))

        # Interventional holdout (uniform full 3D space — breaks W5_C spurious x0~=x1 correlation!)
        self.holdout = rng.uniform(-1.0, 1.0, (cfg["holdout"], 3))
        if family == "W5_C":
            # Ensure holdout explicitly tests off-manifold interventional independence (x0 and x1 anti-correlated/independent)
            self.holdout[: cfg["holdout"] // 2, 1] = np.clip(-0.85 * self.holdout[: cfg["holdout"] // 2, 0] + rng.normal(0.0, 0.25, cfg["holdout"] // 2), -1.0, 1.0)

        # Probe starting states for 2-step composed action probes
        self.probe_starts = rng.uniform(-0.75, 0.75, (cfg["composed_probes"], 3))
        if family == "W5_C":
            self.probe_starts[:, 1] = np.clip(self.probe_starts[:, 0] + rng.normal(0.0, 0.06, cfg["composed_probes"]), -0.75, 0.75)
        self.probe_noise = rng.normal(0.0, 0.032, (cfg["composed_probes"], 2, 3, 4))

        # Non-greedy multi-step goals (Section 10)
        self.goals = self._sample_goals(rng, cfg["goal_count"])
        self.goal_noise = rng.normal(0.0, 0.025, (cfg["goal_count"], cfg["goal_horizon"], 3, 4))

        # Action transition vectors (distinct directions in latent space for multi-step navigation!)
        if family == "W5_A" and self.phys.gate_vec is not None:
            v = self.phys.gate_vec
            # Build orthonormal basis (v, u1, u2) so physical action 1 pushes across regime boundary +v,
            # while physical action 0 stays on -v side!
            tmp = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            u1 = np.cross(v, tmp); u1 /= np.linalg.norm(u1)
            u2 = np.cross(v, u1)
            self.trans_vecs = np.stack([
                -0.42 * v + 0.22 * u1,
                +0.68 * v + 0.15 * u2,
                -0.12 * v - 0.35 * u1,
            ], axis=0)
        else:
            self.trans_vecs = np.array([
                [0.45, -0.42, 0.25],
                [-0.38, 0.48, 0.30],
                [0.20, 0.25, -0.45],
            ], dtype=float)

    def _sample_goals(self, rng, count):
        if self.family == "W5_A" and self.phys.cond_subtype in ("oblique_hyperplane", "smooth_continuous_gate"):
            # Start mostly on the negative (Regime 0) side so 1-step greedy is tempted to stay while 3-step lookahead crosses into Regime 1!
            pts = []
            for _ in range(count * 20):
                z = rng.uniform(-0.8, 0.8, 3)
                if z @ self.phys.gate_vec < self.phys.gate_thresh - 0.08:
                    pts.append(z)
                if len(pts) == count:
                    break
            while len(pts) < count:
                pts.append(rng.uniform(-0.7, 0.7, 3))
            return np.asarray(pts, dtype=float)
        return rng.uniform(-0.75, 0.75, (count, 3))

    def encode(self, x):
        s = np.asarray(x, dtype=float) @ self.q
        if self.family == "W5_D" and self.stage == "C":
            # Mask sensor channel corresponding to hidden latent z2!
            # Specifically, encode z with z2 zeroed in latent space BEFORE Q, or mask column 2 of x_C:
            # Wait: in W5_D, outputs 0,1 depend on z0,z1 and outputs 2,3 depend on z2.
            # So observe x_vis = [z0, z1, 0] @ q_2d where z2 is literally absent from sensors!
            z_vis = np.asarray(x, dtype=float).copy()
            z_vis[..., 2] = 0.0
            return z_vis @ self.q
        return s

    def mean(self, x, step=0):
        """Expected response (..., 3_local_action, 4_outputs)."""
        phys_y = self.phys.response(x, step=step, stage=self.stage)
        return phys_y[..., self.actions, :]

    def step_dynamics(self, x, local_action, y):
        phys = int(self.actions[local_action])
        nx = np.clip(0.58 * np.asarray(x, dtype=float) + self.trans_vecs[phys] + 0.06 * np.array([y[0], y[1], y[2] - y[3]]), -1.0, 1.0)
        return nx

    def execute_2step_probe(self, probe_idx, a1, a2, step):
        x0 = self.probe_starts[probe_idx].copy()
        p1 = int(self.actions[a1])
        y1 = self.mean(x0, step=step)[a1] + self.probe_noise[probe_idx, 0, p1]
        x1 = self.step_dynamics(x0, a1, y1)
        p2 = int(self.actions[a2])
        y2 = self.mean(x1, step=step)[a2] + self.probe_noise[probe_idx, 1, p2]
        x2 = self.step_dynamics(x1, a2, y2)
        return {
            "x0": self.encode(x0).tolist(),
            "y1": y1.tolist(),
            "x1": self.encode(x1).tolist(),
            "y2": y2.tolist(),
            "x2": self.encode(x2).tolist(),
        }

    def goal_reward(self, y, goal_idx):
        # Multi-output composite goal for W5_B/W5_E; channel-targeted goal for W5_A/W5_C/W5_D/W5_F
        if self.family in ("W5_B", "W5_E"):
            # Composite reward combining two outputs (tests shared factor understanding)
            c0 = goal_idx % 4
            c1 = (goal_idx + 1) % 4
            return float(0.55 * y[c0] + 0.45 * y[c1])
        if self.family == "W5_D":
            # Half goals target identifiable channels (0,1), half target unidentifiable channels (2,3)
            c = goal_idx % 4
            return float(y[c])
        return float(y[goal_idx % 4])

    def potential_goal(self, goal_idx, t, x, local_action):
        phys = int(self.actions[local_action])
        y = self.mean(x, step=self.n_steps)[local_action] + self.goal_noise[goal_idx, t, phys]
        nx = self.step_dynamics(x, local_action, y)
        rew = self.goal_reward(y, goal_idx)
        return y, nx, rew

    def goal_oracle(self, goal_idx):
        target = 0.85
        def best(x, t, total):
            if t == self.cfg["goal_horizon"] or total >= target:
                return 0.0
            vals = []
            for a in range(3):
                _, nx, rew = self.potential_goal(goal_idx, t, x, a)
                vals.append(rew + best(nx, t + 1, total + rew))
            return max(vals)
        return best(self.goals[goal_idx], 0, 0.0)

    def goal_greedy_oracle(self, goal_idx):
        """1-step greedy return using true immediate reward (diagnoses non-greedy headroom!)."""
        target = 0.85
        x = self.goals[goal_idx].copy()
        total = 0.0
        for t in range(self.cfg["goal_horizon"]):
            best_a = max(range(3), key=lambda a: self.potential_goal(goal_idx, t, x, a)[2])
            _, nx, rew = self.potential_goal(goal_idx, t, x, best_a)
            total += rew
            if total >= target:
                break
            x = nx
        return total, bool(total >= target)

    def true_metadata_to(self, other):
        sensor_mat = self.q.T @ other.q
        inv_other = np.argsort(other.actions)
        action_map = inv_other[self.actions].tolist()
        return {
            "sensor": sensor_mat.tolist(),
            "actions": action_map,
            "family": self.family,
            "cond_subtype": self.phys.cond_subtype,
            "shared_subset": self.phys.shared_subset,
            "indep_output": self.phys.indep_output,
            "shift_step": self.phys.shift_step,
            "shift_mode": self.phys.shift_mode,
            "private_shift_out": self.phys.private_shift_out,
            "outlier_steps": self.outlier_steps,
        }
