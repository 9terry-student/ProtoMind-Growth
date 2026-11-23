import json

import pytest

from p18_m1b.core import DEFAULT_OBSERVATION_SPACE

from p18_m1c.evidence import analyze_local
from p18_m1c.planner import GroundedPlanner


def fixture():
    core = GroundedPlanner(2, 4, episodic=True, targeted=True, expansion=True, composition=True)
    model = {"op":"THRESHOLD_1D", "s1":0, "cut1":0.0, "m0":-0.55, "m1":0.55}
    core._register("2:1", 2, 1, model, [], {"context":"MECHANISM_TEST"})
    plan = {"claim":"2:1", "revision":1, "dependencies":[], "goal":[1,1,0.30], "alpha":1.0,
            "start":[0.0,0.0], "routes":[[0],[1]], "action":2, "reference":3,
            "observed_scope_exists_at_projected_end":False}
    blocks=[]
    for _ in range(16):
        block={}
        for route in (0,1):
            region=0.8 if route==0 else -0.8
            for role in (0,1):
                before=[region,0.0]
                block[f"{route}:{role}"]=[{"action":route,"pre":[0.,0.],"post":before},
                    {"action":2 if role else 3,"pre":before,"post":[region,(0.55 if route==0 else -0.55)*role]}]
        blocks.append(block)
    return core, plan, blocks


def test_scope_does_not_accept_proxy_or_optional_stopping():
    core, plan, blocks=fixture()
    assert analyze_local(core,plan,blocks)["qualified"]
    assert not analyze_local(core,plan,blocks[:-1])["qualified"]
    for row in blocks:
        row["1:1"][-1]["post"][1]=0.55
    result=analyze_local(core,plan,blocks)
    assert result["checks"]["context_reliability"] and not result["checks"]["interaction"]
    assert not result["qualified"]


def test_live_projection_violation_and_checkpoint_retire_permission():
    core, plan, blocks=fixture()
    core.open_goal(interface=DEFAULT_OBSERVATION_SPACE)
    core.goal_horizon_remaining=2
    core.receive(plan,blocks)
    restored=GroundedPlanner.restore(json.loads(json.dumps(core.checkpoint())))
    assert restored.targeted and restored.expansion and restored.composition
    assert restored.active_local is None and restored.local_records
    blocked=restored.plan_goal([0.,0.],1,1,0.30,observation_space=DEFAULT_OBSERVATION_SPACE)
    assert blocked["reason"]=="INTERFACE_UNVERIFIED"
    problem=core.prepare([0.,0.],step=10,goal=plan["goal"],observation_space=DEFAULT_OBSERVATION_SPACE)
    decision=core.act(effective_question=problem["selected"])
    assert decision["action"]==0
    core.observe([0.8,0.60])
    diag=core.prepare([0.8,0.60],step=11,goal=plan["goal"],observation_space=DEFAULT_OBSERVATION_SPACE)
    assert core.act(effective_question=diag["selected"])["reason"]=="INTERMEDIATE_PREDICTION_VIOLATION"
    bad=json.loads(json.dumps(core.checkpoint()))
    bad["m1c_evidence"]["state"]["expansion"]=False
    with pytest.raises(ValueError,match="hash"):
        GroundedPlanner.restore(bad)
