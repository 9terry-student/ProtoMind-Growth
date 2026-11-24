"""Fixed history features and anonymous integer actions."""
import numpy as np
from .environment import ACTIONS, OBS

HISTORY = 3
WIDTH = HISTORY*OBS + (HISTORY-1)*ACTIONS
A_ONEHOT = np.eye(ACTIONS, dtype=np.float32)


def initial(observation):
    return np.concatenate((observation, np.zeros(WIDTH-OBS, dtype=np.float32)), axis=-1)


def advance(history, action, observation):
    history = np.asarray(history)
    return np.concatenate((observation, history[..., : (HISTORY-1)*OBS],
                           A_ONEHOT[action], history[..., HISTORY*OBS: -ACTIONS]), axis=-1)


def key(history):
    # Stable geometry across backbone updates. Current observation and recent change.
    return np.concatenate((history[..., :OBS], 0.4*(history[..., :OBS]-history[..., OBS:2*OBS])), axis=-1)

