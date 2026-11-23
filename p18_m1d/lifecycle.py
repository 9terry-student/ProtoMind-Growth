"""Measure concept and qualification retention on one Core across a hidden shift."""
import numpy as np

from p18_m1b.core import DEFAULT_OBSERVATION_SPACE
from p18_m1b.depth_runs import ablations
from p18_m1b.pilot import insights, online_window
from p18_m1b.world import ConceptActionWorld
from p18_m1c.experiment import make_goals
from p18_m1c.planner import GroundedPlanner

from .atomic import AtomicProvider
from .certificates import EvidenceBank
from .experiment import execute


def run_lifecycle(seed, regime):
    world = ConceptActionWorld(seed, regime)
    core = GroundedPlanner(world.WIDTH, world.ACTIONS, seed=seed+16,
                           targeted=True, expansion=True, composition=True)
    rng = np.random.default_rng(seed+31)
    step = 0
    results = []
    bank = EvidenceBank()
    for phase, budget in enumerate((1850, 2250)):
        if phase:
            world.shift()
        step, raw = online_window(core, world, rng, budget, step)
        core.build_primitives()
        # A separate provider represents the new emulator session after training.
        # The same Core and bank are retained, so old proofs remain auditable.
        endpoint = AtomicProvider(world)
        stamp = endpoint.observe()
        tasks = make_goals(world, seed, regime, True, 12)
        goals = [execute(core, endpoint, bank, "M1D_FULL", g, s,
                         seed+1000+i, 8000+i*230, 192, stamp)
                 for i, (g, s) in enumerate(tasks)]
        core.open_goal(interface=DEFAULT_OBSERVATION_SPACE)
        results.append({"phase": phase, "discovery": insights(core, world.truth()),
                        "goals": goals, "inference_ablations": ablations(core, seed, regime, phase),
                        "experience": raw, "events": list(core.events),
                        "atomic": endpoint.events})
        step += len(goals)*230
    return {"seed": seed, "regime": regime, "truth": world.truth(), "phases": results,
            "records": core.records, "snapshots": core.snapshots, "local_evidence": core.local_records,
            "certificate_events": bank.events}
