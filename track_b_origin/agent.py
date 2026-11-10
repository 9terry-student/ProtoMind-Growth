"""Online learning and acting. Inputs contain only numeric I/O and sample keys."""
import numpy as np

from .concepts import Registry
from .environment import ACTIONS
from .exploration import Policy
from .memory import Replay
from .world_model import WorldModel


class Agent:
    def __init__(self, device, policy, seed, learn=True):
        self.model = WorldModel(device, learn)
        self.bank = Registry()
        self.policy = Policy(policy, seed+1)
        self.replay_rng = np.random.default_rng(seed+2)
        self.replay = Replay()

    def options(self, history, intervention=None):
        inputs, actions = np.repeat(history[None, :], ACTIONS, axis=0), np.arange(ACTIONS)
        base, variance, latent = self.model.predict(inputs, actions)
        mean, selected, scores, cells = self.bank.route(inputs, actions, base, intervention=intervention)
        return mean, variance, latent[0], base, selected, scores, cells

    def learn(self, history, action, observed, predicted, experience_id):
        error = float(((predicted-observed)**2).mean())
        self.policy.observe(history, action, error)
        self.replay.add(history, action, observed, experience_id)
        n = len(self.replay)
        if n < 16 or n % 2:
            return None
        indices = self.replay_rng.integers(n, size=32)
        indices[0] = n-1
        return self.model.train_batch(*self.replay.batch(indices))

