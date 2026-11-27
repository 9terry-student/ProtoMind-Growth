"""CPU-only passive experience with separate physical, action and evaluation streams."""
import copy

import numpy as np
import torch

from core_v28 import CRG  # Initializes pinned imports.
from envs_v26_krc import KRCWorld, _seed_u32
from world_v27 import INTERLEAVED, K1, K1_MATCHED, K1_UNSEEN, InterleavedWorld

SWITCH = "V28_switchback_dev"


class SwitchbackWorld(KRCWorld):
    def step(self, action):
        a = np.asarray(action, dtype=np.float64).clip(-1.5, 1.5)
        z = self.z
        phase = (self.block_idx // 18) % 4
        if self.eval_context is not None:
            phase = int(self.eval_context)
        fade = (0.1, 0.7, -0.65, 1.0, -1.0)[phase]
        signal = np.tanh(1.6 * (self.dense_B @ a + 0.42 * z))
        cross = self.dense_W2 @ (signal * np.roll(signal, 1))
        gate = np.tanh(1.9 * (z[0] + 0.4 * a[1]))
        mean = 0.62 * z + 0.7 * signal + fade * gate * cross + 0.1 * (self.dense_A @ z)
        spread = 0.028 + 0.11 * (abs(a[2]) > 1.08)
        self.z = (mean + self.ep_rng.normal(0.0, spread, size=6)).clip(-4.5, 4.5)
        self.t += 1
        return self._observe(a), {}


def world_for(family, root, stream):
    cls = {SWITCH: SwitchbackWorld, INTERLEAVED: InterleavedWorld}.get(family, KRCWorld)
    return cls(family, root, stream_id=stream)


def experience(family, root, stream, block, *, episodes=4, steps=32, context=None, mode="passive"):
    world = world_for(family, root, stream)
    all_obs, all_act = [], []
    for ep in range(episodes):
        physical_initial = world.reset(block, ep, eval_context=context)
        actor = np.random.default_rng(_seed_u32("crg_action", family, root, stream, block, ep))
        obs, actions = [physical_initial], []
        for _ in range(steps):
            if mode == "uniform":
                action = actor.uniform(-1.35, 1.35, size=3).astype(np.float32)
            else:
                observer = world.ep_rng
                world.ep_rng = actor
                try:
                    action = world.sample_passive_action()
                finally:
                    world.ep_rng = observer
            actions.append(action)
            obs.append(world.step(action)[0])
        all_obs.append(np.stack(obs))
        all_act.append(np.stack(actions))
    return {"obs": torch.from_numpy(np.stack(all_obs)), "act": torch.from_numpy(np.stack(all_act))}


def action_pairs(family, root, stream, *, context=None):
    obs, low, high, effects = [], [], [], []
    world = world_for(family, root, stream)
    rng = np.random.default_rng(_seed_u32("crg_paired_action", family, root, stream, context))
    for ep in range(24):
        obs.append(world.reset(24, ep, eval_context=context))
        twin = copy.deepcopy(world)
        a = rng.uniform(-1, 1, size=3).astype(np.float32)
        b = a.copy()
        b[ep % 3] = -b[ep % 3]
        high.append(b)
        low.append(a)
        effects.append(twin.step(b)[0] - world.step(a)[0])
    return tuple(torch.from_numpy(np.stack(rows)).unsqueeze(1) for rows in (obs, low, high, effects))
