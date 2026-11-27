"""A DEV-only world with interleaved transferable effects and a held-out combination."""
import copy

import numpy as np
import torch

from envs_v26_krc import KRCWorld, collect_batch_episodes

INTERLEAVED = "V27_interleaved_dev"
K1 = "K1_recursive_chain_matched"
K1_MATCHED = "K1_target_matched_C1234"
K1_UNSEEN = "K1_probe_unseen_C13_C24"


class InterleavedWorld(KRCWorld):
    def step(self, action):
        a = np.asarray(action, dtype=np.float64).clip(-1.5, 1.5)
        z = self.z
        phase = self.eval_context if self.eval_context is not None else (self.block_idx // 24) % 4
        primary = [
            np.tanh(2 * a[0]) * np.sin(self.m_w[0] * z[0] + a[0]),
            np.tanh(2 * a[1]) * np.cos(self.m_w[1] * z[1] - a[1]),
            np.tanh(2 * a[2]) * np.sin(self.m_w[2] * z[2] + a[2] + 0.8),
        ]
        x, y, w = np.asarray(primary) * self.m_g[:3]
        if phase == 2 and a[0] < -0.5:
            y = -y
        xy = x * y
        cross = (x * w - y * w) if phase == "unseen" else np.tanh(2 * xy) * w
        xy_weight = 0.0 if phase == 0 else 1.0
        cross_weight = 0.0 if phase in (0, 1) else 1.0
        delta = np.array([x + xy_weight * xy, y - 0.6 * xy_weight * xy, w + cross_weight * cross,
                          0.25 * (x + y + w) + 0.7 * cross_weight * cross, 0.35 * x, -0.35 * y])
        noise = self.ep_rng.normal(0, 0.04 + 0.16 * (abs(a[2]) > 1.1), size=6)
        self.z = (0.58 * z + delta + noise).clip(-4.5, 4.5)
        self.t += 1
        return self._observe(a), {}

    def sample_passive_action(self):
        action = self.ep_rng.uniform(-1.35, 1.35, size=3)
        if self.eval_context is None and self.block_idx < 24:
            action[self.t % 2] *= 0.10
        return action.astype(np.float32)


def collect(family, root, stream, block, *, n_episodes=4, steps=32, eval_context=None, mode="passive"):
    if family != INTERLEAVED:
        return collect_batch_episodes(family, root, stream, block, n_episodes=n_episodes, steps=steps,
                                      eval_context=eval_context, action_override_mode=mode)
    world = InterleavedWorld(family, root, stream_id=stream)
    all_obs, all_actions = [], []
    for episode in range(n_episodes):
        observations = [world.reset(block, episode, eval_context=eval_context)]
        actions = []
        for _ in range(steps):
            action = world.sample_passive_action()
            actions.append(action)
            observations.append(world.step(action)[0])
        all_obs.append(np.stack(observations))
        all_actions.append(np.stack(actions))
    return {"obs": torch.from_numpy(np.stack(all_obs)), "act": torch.from_numpy(np.stack(all_actions)),
            "decoy_rate": 0.0, "probe_rate": 0.0}


def intervention_batch(family, root, block):
    """At equal hidden state, compare two actions with common exogenous randomness."""
    observations, a0, a1, effects = [], [], [], []
    for episode in range(32):
        world = KRCWorld(family, root, stream_id=4998)
        observations.append(world.reset(block, episode))
        branch = copy.deepcopy(world)
        inc = np.array([1., -0.85, 0.05], dtype=np.float32)
        neutral = np.array([0., 0., 0.05], dtype=np.float32)
        result = world.step(inc)[0] - branch.step(neutral)[0]
        a0.append(neutral)
        a1.append(inc)
        effects.append(result)
    return tuple(torch.tensor(np.stack(rows)).unsqueeze(1) for rows in (observations, a0, a1, effects))
