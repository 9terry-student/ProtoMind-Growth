"""EVALUATOR_ONLY P1ST-002 worlds plus four commuting controls."""

import numpy as np

from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes, step_canonical_state
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import (
    TRANSLATIONS, WORLD_KEYS as FROZEN_KEYS, WorldBundle, build_world_bundle as build_frozen, sample_with_state_step,
)

WORLD_KEYS = (*FROZEN_KEYS, "SOW7_abelian_s001", "SOW8_abelian_s001",
              "SOW6t_tanh_s001", "SOW6inc_s001", "SOW8i_s001", "SOW6_abelian_s008")
CONFIRMATION_WORLD = "SOW9_confirmation_s001"
ABELIAN = frozenset(WORLD_KEYS[7:]) - {"SOW8i_s001"}
IDENTIFIED_EVAL_WORLDS = frozenset((*WORLD_KEYS[:4], "SOW8i_s001"))
WORLD_TYPES = ("SOW-7", "SOW-8", "SOW-6t", "SOW-6inc", "SOW-8i", "SOW-6", "SOW-9")
SCALINGS = (1.0, 1.25, 0.8, 1.15, 1 / 1.15, 1.4)
FIXED_POINT = -1.0
INCOMMENSURATE = (0.0, 0.25, -0.25, 0.25*np.sqrt(2), -0.25*np.sqrt(2), 0.5)
SOW9_AMPLITUDE = 0.45


def step_sow9(spec, u, actions):
    out = step_canonical_state(spec, u, actions)
    mask = spec.action_perm[actions] == 5
    x = u[mask]
    out[mask] = 0.9*x+0.3+SOW9_AMPLITUDE*np.sin(1.5*x)
    return out


def build_world_bundle(root: int, world_key: str) -> WorldBundle:
    if world_key in FROZEN_KEYS:
        return build_frozen(root, world_key)
    world_idx = (*WORLD_KEYS, CONFIRMATION_WORLD).index(world_key)
    streams = ("spec", "train", "eval_id", "eval_ood", "c5_pos", "c5_neg", "transfer", "invariance", "laws", "planning")
    seeds = {name: int(np.random.SeedSequence([root, world_idx, i]).generate_state(1)[0])
             for i, name in enumerate(streams, 1)}
    sensor = {"SOW7_abelian_s001": "SOW-2", "SOW6t_tanh_s001": "SOW-3"}.get(world_key, "SOW-1")
    spec = create_world_spec(sensor, seeds["spec"], 0.08 if world_key == "SOW6_abelian_s008" else 0.01)
    if world_key != CONFIRMATION_WORLD:
        if world_key in ("SOW8_abelian_s001", "SOW8i_s001"):
            point = FIXED_POINT if world_key == "SOW8_abelian_s001" else 0.0
            generators = [(g, (1-g)*point) for g in SCALINGS]
        else:
            shifts = INCOMMENSURATE if world_key == "SOW6inc_s001" else TRANSLATIONS
            generators = [(1.0, d) for d in shifts]
        spec.generators = [generators[a] for a in spec.action_perm]

    def draw(stream, n, horizon, **kwargs):
        rng = np.random.default_rng(seeds[stream])
        if world_key == CONFIRMATION_WORLD:
            return sample_with_state_step(spec, n, horizon, rng, state_step=step_sow9, **kwargs)
        return sample_episodes(spec, n, horizon, rng, **kwargs)

    train = draw("train", 180, 5)
    eval_id = draw("eval_id", 160, 8)
    eval_ood = draw("eval_ood", 160, 5, ood_nuisance_shift=True)
    return WorldBundle(WORLD_TYPES[world_idx-len(FROZEN_KEYS)], spec, train, eval_id, eval_ood, None, seeds, None)
