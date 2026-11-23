"""H002 DEVELOPMENT ONLY: Core-side inquiry policy, without evaluator import.

Disagreement over learned prediction rivals is a human-programmed inductive bias.
The *individual* proposed sensor/action experiments are generated from learner state.
"""
import numpy as np
from core import predict

POLICIES = ('RIVAL_ACTIVE', 'ACTION_ONLY', 'RANDOM')


def choose_probe(pool, available, shared, independent, counts, policy, rng):
    if policy not in POLICIES:
        raise ValueError('unknown probe policy')
    available = np.asarray(available, dtype=int)
    if len(available) == 0:
        raise ValueError('empty candidate pool')
    if policy == 'RANDOM':
        idx = int(rng.choice(available))
        action = int(rng.integers(2))
        return dict(index=idx, action=action, origin='RANDOM_CONTROL',
                    score=None, competing_predictions=None)
    xs = np.asarray(pool)[available]
    lhs = predict(shared, xs)
    rhs = predict(independent, xs)
    rarity_bonus = 0.07 / np.sqrt(np.asarray(counts, dtype=float) + 1.0)
    diff = np.abs(lhs - rhs) + rarity_bonus[None, :]
    if policy == 'ACTION_ONLY':
        pos = int(rng.integers(len(available)))
        action = int(np.argmax(diff[pos]))
    else:
        pos, action = np.unravel_index(int(np.argmax(diff)), diff.shape)
        pos, action = int(pos), int(action)
    return dict(index=int(available[pos]), action=action,
                origin='PROTOMIND_CORE_GENERATED',
                score=float(diff[pos, action]),
                competing_predictions=[float(lhs[pos, action]), float(rhs[pos, action])])
