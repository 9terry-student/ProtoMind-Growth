"""Private simulator for P18 H008 (Phases 1-4). Never imported by core, rivals, or study."""
import numpy as np

from p18_wdg01_h006.world import continuous_orthogonal_map, signed_perm_map


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


class H8Physics:
    """Hidden physics generator for H008 families (3D state, 3 actions, 4 outputs)."""
    def __init__(self, seed, family, d_regime=None):
        self.seed = int(seed)
        self.family = family
        self.d_regime = d_regime
        r = np.random.default_rng(np.random.SeedSequence([seed, 8801]))

        self.col = r.permutation(3)
        self.freq = r.uniform(1.3, 1.9, (4, 2))
        self.phase = r.uniform(-0.8, 0.8, (4, 2))
        raw_u = np.array([
            [1.0, 0.2, -0.2],
            [-0.2, 1.0, 0.2],
            [0.2, -0.2, 1.0],
            [0.65, -0.65, 0.40],
        ], dtype=float)
        q_priv, _ = np.linalg.qr(r.normal(0.0, 1.0, (3, 3)))
        self.priv_u = raw_u @ q_priv
        self.priv_v = np.roll(raw_u, 1, axis=0) @ q_priv
        self.act_mat = r.normal(0.0, 0.40, (3, 4)) + np.array([
            [0.85, -0.55, 0.40, -0.70],
            [-0.65, 0.80, -0.50, 0.55],
            [0.35, 0.45, -0.85, 0.65],
        ])

        # Hidden structures (EVALUATOR_ONLY)
        self.cond_subtype = None
        self.gate_vec = None
        self.gate_thresh = 0.0
        self.gate_pair = (0, 1)
        self.regime1_act_mat = None

        self.shared_subset = []
        self.shared_subset_2 = []
        self.indep_output = None
        self.shared_loadings = np.zeros(4)
        self.shared_loadings_2 = np.zeros(4)
        self.shared_freq = float(r.uniform(1.5, 2.1))
        self.shared_phase = float(r.uniform(-0.35, 0.35))
        self.shared_act = np.array([1.05, -0.90, 0.72]) + r.normal(0.0, 0.08, 3)
        self.shared_act_2 = np.array([-0.85, 0.95, 0.65]) + r.normal(0.0, 0.08, 3)

        self.shift_step = None
        self.shift_mode = None
        self.private_shift_out = None

        if family == "H8_A_STATIC_COND":
            subtypes = ("oblique_hyperplane", "smooth_continuous_gate", "bilinear_interaction_gate")
            self.cond_subtype = subtypes[(seed - 1) % 3]
            v = r.normal(0.0, 1.0, 3)
            v = v / (np.linalg.norm(v) + 1e-8)
            if np.max(np.abs(v)) > 0.85:
                v = np.array([0.62, -0.58, 0.53]) * r.choice([-1.0, 1.0], 3)
                v /= np.linalg.norm(v)
            self.gate_vec = v
            self.gate_thresh = float(r.uniform(-0.18, 0.18))
            self.gate_pair = tuple(sorted(r.choice(3, size=2, replace=False).tolist()))
            self.regime1_act_mat = -0.95 * self.act_mat[[1, 2, 0], :]

        elif family in ("H8_E_SHARED", "H8_E_PRIVATE", "H8_B_LATENT"):
            perm_out = r.permutation(4).tolist()
            self.shared_subset = sorted(perm_out[:3])
            self.indep_output = int(perm_out[3])
            for c in self.shared_subset:
                self.shared_loadings[c] = float(r.choice([-1.0, 1.0]) * r.uniform(0.80, 1.05))
            if family in ("H8_E_SHARED", "H8_E_PRIVATE"):
                sr = np.random.default_rng(np.random.SeedSequence([seed, 8899]))
                self.shift_step = int(sr.choice([14, 18, 22]))
                self.shift_mode = "shared_factor_shift" if family == "H8_E_SHARED" else "private_branch_shift"
                self.private_shift_out = int(self.shared_subset[0])
            elif family == "H8_B_LATENT":
                self.private_shift_out = int(self.shared_subset[0])

        elif family in ("H8_FM_TRAP", "H8_FM_REVALID"):
            self.c_freq = float(r.uniform(1.5, 2.1))
            self.c_phase = float(r.uniform(-0.3, 0.3))
            self.c_act = np.array([0.95, -0.82, 0.65])
            # For H8_FM_REVALID Stage D: genuine shared factor on [0, 1] becomes valid!
            self.shared_subset = [0, 1] if family == "H8_FM_REVALID" else []
            self.shared_loadings[0] = 0.95
            self.shared_loadings[1] = 0.92

        elif family == "H8_D_SCOPE":
            # Outputs 0,1 share an observable factor h_vis(x0, x1); outputs 2,3 share a hidden factor h_hid(x2)!
            self.shared_subset = [0, 1]
            self.shared_subset_2 = [2, 3]
            self.shared_loadings[0] = 0.92
            self.shared_loadings[1] = -0.88
            self.shared_loadings_2[2] = 0.96
            self.shared_loadings_2[3] = 0.90

        elif family == "H8_G_COMP":
            # Two disjoint 2-output shared factors S1 and S2; only S1 shifts in Stage C!
            perm_out = r.permutation(4).tolist()
            self.shared_subset = sorted(perm_out[:2])
            self.shared_subset_2 = sorted(perm_out[2:])
            for c in self.shared_subset:
                self.shared_loadings[c] = float(r.choice([-1.0, 1.0]) * r.uniform(0.85, 1.05))
            for c in self.shared_subset_2:
                self.shared_loadings_2[c] = float(r.choice([-1.0, 1.0]) * r.uniform(0.85, 1.05))
            sr = np.random.default_rng(np.random.SeedSequence([seed, 8877]))
            self.shift_step = int(sr.choice([14, 18]))
            self.shift_mode = "first_shared_factor_shift"

    def gate_value(self, x):
        x = np.asarray(x, dtype=float)
        if self.family != "H8_A_STATIC_COND":
            return np.zeros(x.shape[:-1], dtype=float)
        if self.cond_subtype == "oblique_hyperplane":
            return (x @ self.gate_vec > self.gate_thresh).astype(float)
        if self.cond_subtype == "smooth_continuous_gate":
            return _sigmoid(8.5 * (x @ self.gate_vec - self.gate_thresh))
        i, j = self.gate_pair
        return (x[..., i] * x[..., j] > self.gate_thresh).astype(float)

    def shared_factor(self, x):
        x = np.asarray(x, dtype=float)
        a, b, c = np.moveaxis(x[..., self.col], -1, 0)
        h = 0.78 * np.tanh(self.shared_freq * a + 0.55 * b * c + self.shared_phase) + 0.30 * np.sin(1.8 * b)
        return h[..., None] * self.shared_act  # (..., 3)

    def shared_factor_alt(self, x):
        """New shared factor law for D1_SHARED_SHIFT / H8_G_COMP second factor."""
        x = np.asarray(x, dtype=float)
        a, b, c = np.moveaxis(x[..., self.col], -1, 0)
        h2 = 0.80 * np.cos(1.7 * b - 0.50 * a * c + 0.25) + 0.35 * np.tanh(1.6 * c)
        return h2[..., None] * self.shared_act_2  # (..., 3)

    def _base_private(self, x, scale=1.0):
        x = np.asarray(x, dtype=float)
        outs = []
        for ch in range(4):
            u = x @ self.priv_u[ch]
            v = x @ self.priv_v[ch]
            f = 0.58 * np.tanh(self.freq[ch, 0] * u + self.phase[ch, 0]) + \
                0.30 * np.sin(self.freq[ch, 1] * v + 0.35 * u * v + self.phase[ch, 1])
            outs.append(f)
        sig = np.stack(outs, axis=-1) * scale
        return sig[..., None, :] * self.act_mat

    def response(self, x, step=0, stage="C"):
        x = np.asarray(x, dtype=float)
        if self.family == "H8_A_STATIC_COND":
            base = self._base_private(x, scale=0.85)
            g = self.gate_value(x)[..., None, None]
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
            reg1[..., 0] += 0.55
            return (1.0 - g) * reg0 + g * reg1

        if self.family in ("H8_E_SHARED", "H8_E_PRIVATE"):
            priv = self._base_private(x, scale=0.22)
            priv[..., self.indep_output] = self._base_private(x, scale=0.95)[..., self.indep_output]
            h = self.shared_factor(x)
            y = priv + h[..., None] * self.shared_loadings
            if stage == "C" and self.shift_step is not None and step >= self.shift_step:
                if self.shift_mode == "shared_factor_shift":
                    y = y - 2.0 * (h[..., None] * self.shared_loadings)
                else:
                    c0 = self.private_shift_out
                    a, b, c = np.moveaxis(x[..., self.col], -1, 0)
                    y[..., c0] = y[..., c0] - 1.05 * np.tanh(1.9 * b[..., None] + 0.4) * self.act_mat[:, c0] - 0.65
            return y

        if self.family == "H8_B_LATENT":
            priv = self._base_private(x, scale=0.22)
            priv[..., self.indep_output] = self._base_private(x, scale=0.95)[..., self.indep_output]
            h = self.shared_factor(x)
            if stage in ("A", "B", "C"):
                return priv + h[..., None] * self.shared_loadings
            # Stage D: 5 distinct future regimes testing latent concept value (Section 6)
            if self.d_regime == "D1_SHARED_SHIFT":
                # Shared factor changes cleanly to a new nonlinear factor h_alt (same loadings & indep output!)
                h_new = self.shared_factor_alt(x)
                return priv + h_new[..., None] * self.shared_loadings
            if self.d_regime == "D2_PRIVATE_SHIFT":
                y = priv + h[..., None] * self.shared_loadings
                c0 = self.private_shift_out
                a, b, c = np.moveaxis(x[..., self.col], -1, 0)
                y[..., c0] = y[..., c0] - 1.05 * np.tanh(1.9 * b[..., None] + 0.4) * self.act_mat[:, c0] - 0.65
                return y
            if self.d_regime == "D3_COMPOSED_NEW_LAW":
                # Existing shared factor composes with a NEW additive interaction term on the shared factor
                a, b, c = np.moveaxis(x[..., self.col], -1, 0)
                h_comp = h + 0.55 * np.sin(1.9 * c)[..., None] * self.shared_act
                return priv + h_comp[..., None] * self.shared_loadings
            if self.d_regime == "D4_SHARED_INVALIDATED":
                # Previous shared hypothesis is NO LONGER VALID -> fully decoupled independent laws!
                return self._base_private(x, scale=0.95)
            # D5_EASY_CONTROL: simple linear law easily learned from scratch without shared concept
            lin = np.stack([0.45 * x[..., 0], -0.40 * x[..., 1], 0.42 * x[..., 2], 0.35 * (x[..., 0] - x[..., 1])], axis=-1)
            return lin[..., None, :] * self.act_mat

        if self.family in ("H8_FM_TRAP", "H8_FM_REVALID"):
            if stage in ("A", "B"):
                # Clean independent smooth source worlds (no sharing)
                return self._base_private(x, scale=0.80)
            if stage == "C" or (stage == "D" and self.family == "H8_FM_TRAP"):
                # Spurious observational correlation on [0, 1] when x0 ~= x1; independent off-manifold!
                y = self._base_private(x, scale=0.75)
                f0 = 0.80 * np.tanh(self.c_freq * x[..., 0] + self.c_phase) + 0.25 * np.sin(1.9 * x[..., 0])
                f1 = 0.80 * np.tanh(self.c_freq * x[..., 1] + self.c_phase) + 0.25 * np.sin(1.9 * x[..., 1])
                y[..., 0] = f0[..., None] * self.c_act
                y[..., 1] = f1[..., None] * self.c_act
                return y
            # Stage D in H8_FM_REVALID: previously refuted [0, 1] shared factor genuinely becomes TRUE!
            priv = self._base_private(x, scale=0.18)
            priv[..., 2] = self._base_private(x, scale=0.90)[..., 2]
            priv[..., 3] = self._base_private(x, scale=0.90)[..., 3]
            h = self.shared_factor(x)
            return priv + h[..., None] * self.shared_loadings

        if self.family == "H8_D_SCOPE":
            # Outputs 0,1 share an observable factor h_vis(x0, x1); outputs 2,3 share a hidden factor h_hid(x2)!
            h_vis = (0.76 * np.tanh(1.6 * x[..., 0] + 0.55 * x[..., 1]) + 0.28 * np.sin(1.7 * x[..., 1]))[..., None] * self.shared_act
            h_hid = (0.92 * np.tanh(1.8 * x[..., 2]) + 0.34 * np.sin(1.8 * x[..., 2]))[..., None] * self.shared_act_2
            priv = np.zeros(x.shape[:-1] + (3, 4), dtype=float)
            # Tiny private residuals on 0,1 (observable only) and 2,3 (x2-dependent)
            priv[..., 0] = (0.14 * np.cos(1.5 * x[..., 0]))[..., None] * self.act_mat[:, 0]
            priv[..., 1] = (0.14 * np.tanh(1.4 * x[..., 1]))[..., None] * self.act_mat[:, 1]
            priv[..., 2] = (0.14 * np.cos(1.6 * x[..., 2]))[..., None] * self.act_mat[:, 2]
            priv[..., 3] = (0.14 * np.sin(1.5 * x[..., 2]))[..., None] * self.act_mat[:, 3]
            return priv + h_vis[..., None] * self.shared_loadings + h_hid[..., None] * self.shared_loadings_2

        if self.family == "H8_G_COMP":
            # Two simultaneous disjoint 2-output shared factors S1 (h1) and S2 (h2)
            priv = self._base_private(x, scale=0.18)
            h1 = self.shared_factor(x)
            h2 = self.shared_factor_alt(x)
            y = priv + h1[..., None] * self.shared_loadings + h2[..., None] * self.shared_loadings_2
            if stage == "C" and self.shift_step is not None and step >= self.shift_step:
                # Only first shared factor S1 shifts; second shared factor S2 stays invariant!
                y = y - 2.0 * (h1[..., None] * self.shared_loadings)
            return y

        # H8_F_OUTLIER: stationary single-regime smooth law (outliers in observation noise)
        return self._base_private(x, scale=0.85)


class World:
    def __init__(self, seed, family, stage, cfg, d_regime=None):
        self.seed = int(seed)
        self.family = family
        self.stage = stage
        self.cfg = cfg
        self.d_regime = d_regime

        idx = "ABCD".index(stage)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 8841, idx, 0 if d_regime is None else abs(hash(d_regime)) % 997]))
        rng_a = np.random.default_rng(np.random.SeedSequence([seed, 8841, 0, 0]))
        a_q = signed_perm_map(rng_a)
        a_act = rng_a.permutation(3)

        self.phys = H8Physics(seed, family, d_regime=d_regime)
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
        elif stage == "C":
            if family in ("H8_A_STATIC_COND", "H8_B_LATENT"):
                self.q = continuous_orthogonal_map(rng, reference_q=a_q, min_dist=0.65)
            else:
                self.q = signed_perm_map(rng)
                if np.array_equal(self.q, a_q):
                    self.q[:, 0] *= -1.0
            self.actions = rng.permutation(3)
            if np.array_equal(self.actions, a_act):
                self.actions = np.roll(self.actions, 1)
        else:  # Stage D
            self.q = signed_perm_map(rng)
            if np.array_equal(self.q, a_q):
                self.q[:, 1] *= -1.0
            self.actions = rng.permutation(3)

        if stage in ("A", "B"):
            n_steps = cfg[f"source_{stage}"]
        elif stage == "C":
            n_steps = cfg["target_C"]
        else:
            n_steps = cfg["target_D"]
        self.n_steps = int(n_steps)

        # Sample menus
        spurious_menu = (
            (family == "H8_FM_TRAP" and stage in ("C", "D"))
            or (family == "H8_FM_REVALID" and stage == "C")
        )
        if spurious_menu:
            base_m = rng.uniform(-1.0, 1.0, (n_steps, cfg["menu"], 3))
            base_m[:, :-1, 1] = np.clip(base_m[:, :-1, 0] + rng.normal(0.0, 0.07, (n_steps, cfg["menu"] - 1)), -1.0, 1.0)
            base_m[:, -1, 1] = np.clip(-base_m[:, -1, 0] + rng.normal(0.0, 0.14, n_steps), -1.0, 1.0)
            self.menus = base_m
        else:
            self.menus = rng.uniform(-1.0, 1.0, (n_steps, cfg["menu"], 3))

        self.noise = rng.normal(0.0, 0.032, (n_steps, cfg["menu"], 3, 4))
        self.outlier_steps = []
        if family == "H8_F_OUTLIER" and stage == "C":
            n_out = max(3, int(round(0.12 * n_steps)))
            self.outlier_steps = sorted(rng.choice(n_steps, size=n_out, replace=False).tolist())
            for st in self.outlier_steps:
                self.noise[st] += rng.choice([-0.85, 0.85], size=(cfg["menu"], 3, 4))

        self.holdout = rng.uniform(-1.0, 1.0, (cfg["holdout"], 3))
        if spurious_menu:
            self.holdout[: cfg["holdout"] // 2, 1] = np.clip(
                -0.85 * self.holdout[: cfg["holdout"] // 2, 0] + rng.normal(0.0, 0.22, cfg["holdout"] // 2), -1.0, 1.0
            )

        self.probe_starts = rng.uniform(-0.75, 0.75, (cfg["composed_probes"], 3))
        if spurious_menu:
            self.probe_starts[:, 1] = np.clip(self.probe_starts[:, 0] + rng.normal(0.0, 0.06, cfg["composed_probes"]), -0.75, 0.75)
        self.probe_noise = rng.normal(0.0, 0.032, (cfg["composed_probes"], 2, 3, 4))

        self.goals = self._sample_goals(rng, cfg["goal_count"])
        self.goal_noise = rng.normal(0.0, 0.025, (cfg["goal_count"], cfg["goal_horizon"], 3, 4))

        if family == "H8_A_STATIC_COND" and self.phys.gate_vec is not None:
            v = self.phys.gate_vec
            tmp = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            u1 = np.cross(v, tmp); u1 /= np.linalg.norm(u1)
            u2 = np.cross(v, u1)
            self.trans_vecs = np.stack([-0.42 * v + 0.22 * u1, +0.68 * v + 0.15 * u2, -0.12 * v - 0.35 * u1], axis=0)
        else:
            self.trans_vecs = np.array([
                [0.45, -0.42, 0.25],
                [-0.38, 0.48, 0.30],
                [0.20, 0.25, -0.45],
            ], dtype=float)

    def _sample_goals(self, rng, count):
        if self.family == "H8_A_STATIC_COND" and self.phys.cond_subtype in ("oblique_hyperplane", "smooth_continuous_gate"):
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
        if self.family == "H8_D_SCOPE" and self.stage == "C":
            z_vis = np.asarray(x, dtype=float).copy()
            z_vis[..., 2] = 0.0
            return z_vis @ self.q
        return s

    def mean(self, x, step=0):
        phys_y = self.phys.response(x, step=step, stage=self.stage)
        return phys_y[..., self.actions, :]

    def step_dynamics(self, x, local_action, y):
        phys = int(self.actions[local_action])
        return np.clip(0.58 * np.asarray(x, dtype=float) + self.trans_vecs[phys] + 0.06 * np.array([y[0], y[1], y[2] - y[3]]), -1.0, 1.0)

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

    def goal_reward_weights(self, goal_idx):
        """PUBLIC numeric reward weight vector [w0, w1, w2, w3] — replaces family-name leakage!"""
        w = np.zeros(4, dtype=float)
        if self.family in ("H8_E_SHARED", "H8_E_PRIVATE", "H8_B_LATENT", "H8_G_COMP"):
            w[goal_idx % 4] = 0.55
            w[(goal_idx + 1) % 4] = 0.45
        else:
            w[goal_idx % 4] = 1.0
        return w

    def goal_reward(self, y, goal_idx):
        return float(np.dot(y, self.goal_reward_weights(goal_idx)))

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
            "d_regime": self.d_regime,
            "cond_subtype": self.phys.cond_subtype,
            "shared_subset": self.phys.shared_subset,
            "shared_subset_2": self.phys.shared_subset_2,
            "indep_output": self.phys.indep_output,
            "shift_step": self.phys.shift_step,
            "shift_mode": self.phys.shift_mode,
            "private_shift_out": self.phys.private_shift_out,
            "outlier_steps": self.outlier_steps,
        }
