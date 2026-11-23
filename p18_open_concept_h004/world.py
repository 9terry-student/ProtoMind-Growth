"""Evaluator-only world laws. Learner inputs are generated through the pipe."""
import numpy as np


class World:
    def __init__(self, seed, family, variant, config):
        if family not in "ABCD" or variant not in ("native", "rotated_swapped"):
            raise ValueError("unknown world design")
        self.family = family
        self.config = config
        seeds = np.random.SeedSequence(seed).spawn(9)
        par, calibration, routing, menus, scoring, goals, noise, probe, transform = [
            np.random.default_rng(s) for s in seeds]
        self.k = par.uniform(1.45, 2.5)
        self.phase = par.uniform(-0.35, 0.35)
        self.gain = par.uniform(0.8, 1.15)
        self.sign = int(par.choice([-1, 1]))
        self.zone = -1 if variant == "rotated_swapped" else 1
        self.q = np.eye(3)
        self.actions = np.arange(2)
        if variant != "native":
            self.q, _ = np.linalg.qr(transform.normal(size=(3, 3)))
            self.actions = self.actions[::-1]
        self.calibration = calibration.uniform(-1, 1, (config["calibration_contexts"], 3))
        self.route = routing.uniform(-1, 1, (config["route_contexts"], 3))
        self.pools = menus.uniform(-1, 1, (config["menus"], config["candidates"], 3))
        self.holdout = scoring.uniform(-1, 1, (config["holdout"], 3))
        self.goals = goals.uniform(-1, 1, (config["goal_count"], 3, 3))
        self.initial_noise = noise.normal(size=(len(self.calibration), 2, config["repeats"]))
        self.route_noise = noise.normal(size=(len(self.route), 2))
        self.goal_noise = noise.normal(size=(len(self.goals), 3, 2))
        self.probe_noise = probe.normal(size=self.pools.shape[:2] + (2,))

    def sensors(self, raw):
        return np.asarray(raw) @ self.q

    def in_high(self, x):
        if self.family in ("B", "C"):
            return self.zone * x[..., 0] > 0.25
        return np.zeros(x.shape[:-1], dtype=bool)

    def surface(self, x):
        def base(v):
            a, b, c = np.moveaxis(v, -1, 0)
            return self.gain * (0.75 * np.sin(self.k * a + b * c + self.phase) + 0.16 * c)
        f = base(x)
        if self.family == "A":
            # Passive response gives weak evidence about the consequential actuator.
            return np.stack((0.20 * f, self.sign * f), axis=-1)
        if self.family == "D":
            # The two outputs have equal marginals under the input distribution.
            return np.stack((f, base(x[..., [2, 0, 1]])), axis=-1)
        if self.family == "B":
            f = np.where(self.in_high(x), 0.08, f)
            g = np.where(self.in_high(x), 0.08, -0.87 * f + 0.05)
        else:
            a, b, c = np.moveaxis(x, -1, 0)
            detail = (0.24 + 0.68 * np.abs(a)) * np.tanh(3.5 * (b - c))
            f = f + self.sign * detail
            g = -0.87 * f + 0.05
        return np.stack((f, g), axis=-1)

    def sigma(self, x):
        high_scale = 1.10 if self.family == "B" else 0.50
        return np.where(self.in_high(x), high_scale, 0.04)

    def mean_obs_order(self, x):
        return self.surface(x)[..., self.actions]

    def train_rows(self):
        y = self.mean_obs_order(self.calibration)
        n = self.initial_noise[..., self.actions, :]
        values = y[..., None] + self.sigma(self.calibration)[:, None, None] * n
        rows = []
        for i, x in enumerate(self.sensors(self.calibration).tolist()):
            for a in range(2):
                for val in values[i, a]:
                    rows.append([x, a, float(val)])
        return rows

    def route_y(self):
        return self.mean_obs_order(self.route) + self.sigma(self.route)[:, None] * self.route_noise[:, self.actions]

    def query(self, round_id, index, action):
        x = self.pools[round_id, index]
        native_action = self.actions[action]
        return float(self.surface(x)[native_action] + self.sigma(x) * self.probe_noise[round_id, index, native_action])

    def goal_observations(self):
        return self.sensors(self.goals[:, [0, *(1 + self.actions)]])

    def goal_outcomes(self, plan, threshold):
        """Apply the committed root action, move to its child, apply the second action."""
        first, second = np.asarray(plan, dtype=int).T
        if len(first) != len(self.goals) or np.any((np.asarray(plan) < 0) | (np.asarray(plan) > 1)):
            raise ValueError("invalid committed goal actions")
        row = np.arange(len(first))
        physical_first = self.actions[first]
        physical_second = self.actions[second]
        means = self.surface(self.goals)
        noisy = means + self.sigma(self.goals)[..., None] * self.goal_noise
        child = 1 + physical_first
        rewards = np.stack((noisy[row, 0, physical_first], noisy[row, child, physical_second]), axis=1)
        totals = rewards.sum(axis=1)
        expected = means[row, 0, physical_first] + means[row, child, physical_second]
        oracle = np.max(means[:, 0, :] + means[:, 1:, :].max(axis=2), axis=1)
        return {"outcomes": rewards.tolist(), "success": (totals >= threshold).tolist(),
                "reachable_by_mean": (oracle >= threshold).tolist(), "mean_regret": float((oracle - expected).mean())}

    def probe_tags(self, trajectory):
        trace = np.asarray(trajectory, dtype=int).reshape(-1, 3)
        step, index, action = trace.T
        xs = self.pools[step, index]
        high = self.in_high(xs)
        mean = self.surface(xs)
        diagnostic = (self.actions[action] == 1) & (np.abs(mean[:, 1] - mean[:, 0]) >= 0.45)
        return high.tolist(), diagnostic.tolist()

