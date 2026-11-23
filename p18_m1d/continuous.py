"""Costed actual probes in a continuous simulator without state snapshots."""
import numpy as np

from .atomic import AtomicProvider, ContractError


class ContinuousDrift:
    ACTIONS=3

    def __init__(self, seed, coupled):
        self.rng=np.random.default_rng(seed)
        self.u=0.
        self.state=[0.,0.]
        self.coupled=coupled

    def step(self, action):
        x,_=self.state
        self.u=0.88*self.u+float(self.rng.normal(0,0.25))
        push=(-0.28,0.28,0.)[action]
        self.state=[0.70*x+push+0.15*self.u, (0.64*x if self.coupled else 0.7*self.u)]
        return self.state.copy()


def run(seed, coupled):
    p=AtomicProvider(ContinuousDrift(seed,coupled),cloneable=False)
    rng=np.random.default_rng(seed+1)
    trace=[]
    # Sequential random intervention on the current state. The recovery lane is costed.
    for i in range(24):
        before=p.observe()
        a=int(rng.integers(2))
        after=p.unsafe_step_diagnostic(a)
        trace.append({"step":i,"pre":before.values,"action":a,"post":after,"kind":"UNQUALIFIED_SEQUENTIAL_STEERING_PROBE"})
    recovery=[]
    for _ in range(8):
        recovery.append(p.unsafe_step_diagnostic(2))
    try:
        p.verification_surface()
        reason=None
    except ContractError as e:
        reason=str(e)
    effect=[r["post"][0]-0.70*r["pre"][0] for r in trace]
    contrast=np.mean([y for y,r in zip(effect,trace) if r["action"]==1])-np.mean(
        [y for y,r in zip(effect,trace) if r["action"]==0])
    return {"seed":seed,"coupled_evaluator_only":coupled,"raw":trace,
            "directional_first_stage":float(contrast),"recovery":recovery,
            "out_of_start_state_after_recovery":max(abs(v) for v in recovery[-1]),
            "total_actions":p.actions_sent,"qualified_goal_actions":0,"abstentions":1,"reason":reason,
            "scope":"SEQUENTIAL_ACTION_FIRST_STAGE_ONLY_HIDDEN_CONTEXT_UNMATCHED"}
