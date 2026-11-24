"""Private simulator. None of its rules or mappings enter the Core module."""
import numpy as np


def sensor_map(rng):
    perm = rng.permutation(3)
    return np.eye(3)[:, perm] * rng.choice([-1, 1], 3)


class Mechanism:
    def __init__(self, seed):
        r = np.random.default_rng(seed)
        self.freq = r.uniform(1.6, 2.5, 2)
        self.phase = r.uniform(-0.4, 0.4, 2)
        self.gain = r.uniform(.8, 1.2, 2)
        self.col = r.permutation(3)
        self.sign = r.choice([-1, 1], 2)
        self.matrix = np.array([[1.0, -.63], [-.82, -.23], [.38, 1.04]]) + r.normal(0, .08, (3, 2))

    def response(self, x, different=False):
        a, b, c = np.moveaxis(np.asarray(x)[..., self.col], -1, 0)
        if different:
            f = .82 * np.sin(4.1 * a * b + self.phase[0]) + .17 * np.cos(4.7 * c)
            g = .70 * np.sin(3.8 * b * c + self.phase[1]) - .22 * np.cos(5.1 * a)
        else:
            f = .58 * np.tanh(self.freq[0] * a + .7 * b * c + self.phase[0]) + .27 * np.sin(2.3 * c)
            g = .57 * np.sin(self.freq[1] * b - .9 * a * c + self.phase[1]) + .24 * a
        signal = np.stack((f, g), axis=-1) * self.gain * self.sign
        tweaks = np.stack((.17 * np.sin(3 * b), .17 * np.tanh(2 * c)), axis=-1)
        return signal[..., None, :] * self.matrix + tweaks[..., None, :] * np.array([[.35], [-.85], [1.1]])


class World:
    def __init__(self, seed, family, stage, cfg, source_kind="related"):
        self.seed, self.family, self.stage, self.cfg = seed, family, stage, cfg
        idx = "ABC".index(stage)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 846, idx]))
        self.q = sensor_map(rng)
        self.actions = rng.permutation(3)
        if stage != "A":
            a = np.random.default_rng(np.random.SeedSequence([seed, 846, 0]))
            a_q, a_action = sensor_map(a), a.permutation(3)
            if np.array_equal(self.q, a_q):
                self.q[:, 0] *= -1
            if np.array_equal(self.actions, a_action):
                self.actions = np.roll(self.actions, 1)
        unusual = source_kind == "unrelated" and stage != "C"
        self.mech = Mechanism(seed + (1903307 if unusual else 993))
        self.different = unusual or (stage == "C" and family == "W2")
        self.alt = bool(np.random.default_rng(seed + 644).integers(2))
        self.menus = rng.uniform(-1, 1, (cfg[stage], cfg["menu"], 3))
        if stage == "B":
            self.menus = np.clip(.88 * self.menus + .06, -1, 1)
        self.noise = rng.normal(0, .035, (cfg[stage], cfg["menu"], 3, 2))
        self.holdout = rng.uniform(-1, 1, (cfg["holdout"], 3))
        self.goals = rng.uniform(-.85, .85, (cfg["goal_count"], 3))
        self.goal_noise = rng.normal(0, .035, (cfg["goal_count"], cfg["goal_horizon"], 3, 2))
        self.passive = rng.uniform(-1, 1, (8, 3))
        self.passive_noise = rng.normal(0, .035, (8, 2))

    def encode(self, x):
        return np.asarray(x) @ self.q

    def response(self, x, n=0, alternate=None):
        x = np.asarray(x)
        y = self.mech.response(x, self.different).copy()
        if self.stage == "C" and self.family == "W3" and (self.alt if alternate is None else alternate):
            y[..., 1, :] *= np.where(x[..., 2, None] > .1, -1.0, 1.0)
        if self.stage == "C" and self.family == "W4" and n >= 9:
            y[..., 0] = -.84 * y[..., 0] + .20 * np.sin(2.4 * x[..., 2, None])
        return y

    def mean(self, x, n=0):
        return self.response(x,n=n)[..., self.actions, :]

    def mapped_to(self, other):
        return {"sensor": (self.q.T @ other.q).tolist(),
                "actions": np.argsort(other.actions)[self.actions].tolist()}

    def potential_goal(self, goal, step, x, local_action):
        physical = self.actions[local_action]
        y = self.response(x, n=18)[physical] + self.goal_noise[goal, step, physical]
        transition = np.array([[.12,-.38,.32], [-.26,.27,.42], [.37,.20,-.32]])[physical]
        nx = np.clip(.62*x + transition + .11*np.array([y[0], y[1], y[0]-y[1]]), -1, 1)
        return y, nx

    def goal_oracle(self, goal, channel):
        def best(x, step, total):
            if step == self.cfg["goal_horizon"] or total >= .82:
                return 0.
            return max(float(y[channel]) + best(nx, step + 1, total + float(y[channel]))
                       for y,nx in (self.potential_goal(goal, step, x, a) for a in range(3)))
        return best(self.goals[goal], 0, 0.)
