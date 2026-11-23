"""Observability limits of the same guarded Core combined with M1c planning."""
import copy

import numpy as np

from p18_m1b.core import DEFAULT_OBSERVATION_SPACE
from p18_m1b.interface import AttestedConceptCore
from p18_m1b.interface_runs import permute_interface
from p18_m1b.pilot import online_window, tick
from p18_m1b.world import ConceptActionWorld

from .planner import GroundedPlanner


class AttestedGroundedPlanner(AttestedConceptCore, GroundedPlanner):
    def begin_reidentification(self, **kwargs):
        result = super().begin_reidentification(**kwargs)
        if result:
            self.local_records, self.rejections, self.primitives = [], [], {}
            self.witnessed_prefixes = set()
            self.open_goal(interface=None)
        return result


def run(seed):
    w = ConceptActionWorld(seed, "NO_SHIFT")
    rng = np.random.default_rng(seed+11)
    core = AttestedGroundedPlanner(w.WIDTH,w.ACTIONS,seed=seed+16,targeted=True,expansion=True,composition=True)
    step, experience = online_window(core, w, rng, 1850, 0)
    sealed = core.seal_interface(step=step)
    after = copy.deepcopy(w)
    remap = permute_interface(after, seed+123)
    observations = []
    for label in ("STABLE", "NO_SAFE_COPY", "CHANGE_BEFORE_CHALLENGE", "NO_STABILITY_CONTRACT", "CHANGE_AFTER_CHALLENGE"):
        active = after if label == "CHANGE_BEFORE_CHALLENGE" else w
        raw = []
        for case in range(6):
            experiment = AttestedGroundedPlanner.restore(core.checkpoint())
            sandbox = copy.deepcopy(active)
            actual = copy.deepcopy(active)
            actual.rng = np.random.default_rng(seed+100+case)
            sandbox.rng = np.random.default_rng(seed+200+case)
            obs = actual.reset()
            actual_setup = []
            for a in sorted(actual.steer)[:2]:
                nxt = actual.step(a)
                actual_setup.append([obs,a,nxt])
                obs = nxt
            target = [active.b,active.c][case % 2]
            goal = [target, 1 if case % 2 else -1, 0.30]
            available = label not in ("NO_SAFE_COPY", "NO_STABILITY_CONTRACT")
            experiment.open_goal(interface=DEFAULT_OBSERVATION_SPACE if available else None)
            experiment.goal_horizon_remaining=1
            challenged = available and experiment.start_challenge(space=DEFAULT_OBSERVATION_SPACE,block_id=case,
                                                                  goal=goal,goal_observation=obs,step=step)
            current_step = step
            while challenged and experiment.challenge:
                tick(experiment,sandbox,sandbox.reset(),current_step,rng)
                current_step += 1
            if label == "CHANGE_AFTER_CHALLENGE":
                # Deliberate breach of the sandbox-to-execution contract.
                actual = copy.deepcopy(after)
                actual.state = np.asarray(obs).copy()
                actual.u = np.sign(actual.state[[actual.x1,actual.x2]])
            q=experiment.prepare(obs,step=current_step,goal=goal,observation_space=DEFAULT_OBSERVATION_SPACE)
            decision=experiment.act(effective_question=q["selected"])
            execution=decision["action"]
            expected=None
            post=None
            if execution is not None:
                expected = float(goal[1]*actual.expected_delta(execution)[target])
                post=actual.step(execution)
                experiment.observe(post)
            raw.append({"goal":goal,"pre":obs,"post":post,"setup":actual_setup,"decision":decision,
                        "signed_effect_evaluator":expected,"wrong":expected is not None and expected < goal[2],
                        "attestation":experiment.interface_events})
        observations.append({"case":label,"rows":raw})
    return {"seed":seed,"trained_source_and_goals":experience,"sealed":sealed,"remap_evaluator_only":remap,
            "cases":observations}
