"""Exercise the full action loop and finish every reserved matched block."""
from __future__ import annotations

import numpy as np

from .core import DEFAULT_OBSERVATION_SPACE, UnifiedCausalConceptCore
from .intervention import BLOCKS
from .world import ConceptActionWorld


def tick(core, world, obs, step, rng, goal=None):
    query = core.prepare(obs, step=step, goal=goal, observation_space=DEFAULT_OBSERVATION_SPACE)
    decision = core.act(draw=int(rng.integers(2**31)), effective_question=query["selected"])
    action = decision["action"]
    if action is None:
        return decision, None
    nxt = world.step(action)
    core.observe(nxt)
    return decision, nxt


def online_window(core, world, rng, size, step):
    """Budget actions, including both arms of every matched block."""
    raw = []
    end = step + size
    while step < end:
        if core.request_experiment(end - step):
            for _ in range(BLOCKS):
                case = world.case()
                paths = core.start_block(world.reset(case))
                for _ in range(paths):
                    obs = world.reset(case)
                    for _ in range(3):
                        decision, nxt = tick(core, world, obs, step, rng)
                        raw.append([step, obs, decision, nxt])
                        obs = nxt
                        step += 1
        else:
            obs = world.reset()
            decision, nxt = tick(core, world, obs, step, rng)
            raw.append([step, obs, decision, nxt])
            step += 1
    return step, raw


def insights(core, truth):
    source = core.records.get(truth["source"], {})
    upper = [core.records.get(key, {}) for key in truth["upper"]]
    return {"lower_found": source.get("status") == "LIVE",
            "reified": source.get("status") == "LIVE" and source.get("reified", False),
            "source_revision": source.get("revision_id", 0),
            "upper_found": sum(r.get("status") == "LIVE" for r in upper),
            "upper_reuse": sum(r.get("status") == "LIVE" and any(ref[0] == truth["source"]
                              for ref in r["depends_on"]) for r in upper),
            "upper_qualified": sum(r.get("epistemic_status") == "CAUSAL_VERIFIED" for r in upper),
            "source_qualified": source.get("epistemic_status") == "CAUSAL_VERIFIED",
            "independent_2d": core.records.get(truth["independent"], {}).get("revision_id", 0),
            "independent_1d": core.records.get(truth["unrelated_1d"], {}).get("revision_id", 0)}


def pilot(seed, regime):
    world = ConceptActionWorld(seed, regime)
    core = UnifiedCausalConceptCore(world.WIDTH, world.ACTIONS, seed=seed + 1)
    rng = np.random.default_rng(seed + 2)
    step = 0
    for phase in range(2):
        if phase:
            world.shift()
        for _ in range(3):
            step, _ = online_window(core, world, rng, 500, step)
            print(phase, step, insights(core, world.truth()), core.counts, flush=True)
    return core
