"""Continue the same Core through a hidden concept change, then ablate at inference."""
import numpy as np

from p18_m1b.core import DEFAULT_OBSERVATION_SPACE
from p18_m1b.depth_runs import ablations
from p18_m1b.pilot import insights, online_window
from p18_m1b.world import ConceptActionWorld

from .experiment import make_goals, run_goal
from .planner import GroundedPlanner


def run(seed,regime):
    world=ConceptActionWorld(seed,regime)
    core=GroundedPlanner(world.WIDTH,world.ACTIONS,seed=seed+16,targeted=True,expansion=True,composition=True)
    rng=np.random.default_rng(seed+31)
    results=[]
    step=0
    for phase,budget in enumerate((1850,2250)):
        if phase:
            world.shift()
        step, raw=online_window(core,world,rng,budget,step)
        core.build_primitives()
        tasks=make_goals(world,seed,regime,True,12)
        goals=[run_goal(core,"M1C_FULL",world,g,s,seed+1000+i,8000+i*230,192) for i,(g,s) in enumerate(tasks)]
        core.open_goal(interface=DEFAULT_OBSERVATION_SPACE)
        diagnostic=ablations(core,seed,regime,phase)
        results.append({"phase":phase,"discovery":insights(core,world.truth()),"goals":goals,"inference_ablations":diagnostic,
                        "experience":raw,"events":list(core.events),"scopes":[r["evaluation"] for r in core.local_records]})
        step += len(goals)*230
    return {"seed":seed,"regime":regime,"truth":world.truth(),"phases":results,
            "retained_graph":core.records,"snapshots":core.snapshots,"local_evidence":core.local_records}
