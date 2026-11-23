"""Matched development worlds and budgets. Evaluator-only environment access."""
import copy
import itertools
import random
import time

import numpy as np
import psutil

from p18_m01_safety.core_m01 import SafeUnifiedInquiryCore
from p18_m0_unified.worlds_m0 import MixedRelationalWorld
from p18_m1b.core import DEFAULT_OBSERVATION_SPACE
from p18_m1b.depth_runs import make_panel, train_frozen
from p18_m1b.legacy import loop
from p18_m1b.legacy_matched import spend_match_budget
from p18_m1b.legacy_sequence import SequenceQualifiedLegacyCore
from p18_m1b.pilot import online_window
from p18_m1b.world import ConceptActionWorld

from .evidence import project, steering_actions
from .flat import FlatQualified
from .planner import GroundedPlanner


ARMS = ("M1B_FROZEN", "M1C_GOAL_TARGETED_EVIDENCE", "M1C_SCOPE_EXPANSION",
        "M1C_COMPOSITIONAL_PLANNER", "M1C_FULL", "M01_FROZEN",
        "M1B_NO_CAUSAL_QUALIFICATION", "FLAT_STRONG_QUALIFIED")
FEATURES = {"M1C_GOAL_TARGETED_EVIDENCE": (True,False,False), "M1C_SCOPE_EXPANSION": (False,True,False),
            "M1C_COMPOSITIONAL_PLANNER": (False,False,True), "M1C_FULL": (True,True,True),
            "FLAT_STRONG_QUALIFIED": (True,True,True)}
PER_GOAL_TEST_BUDGET = 192
TERMINAL = {"QUALIFIED_GOAL", "LOCAL_QUALIFIED_GOAL", "UNQUALIFIED_GOAL_ABLATION",
            "UNQUALIFIED_PREDICTED_GOAL"}


def fresh_world(seed, regime):
    if regime in ("DEPTH2", "STEERABLE_PROXY", "DEPTH_SHIFT"):
        return ConceptActionWorld(seed, {"DEPTH2":"NO_SHIFT", "DEPTH_SHIFT":"XOR_TO_AND"}.get(regime,regime)), True
    settings = {"decay_alpha":0.72,"obs_noise_std":0.025,"init_bias_mode":"BIASED_HIGH"} if regime == "GEN_DYNAMICS_SHIFT" else {}
    return MixedRelationalWorld(seed, "SHIFT_AND_TO_XOR" if settings else regime, **settings), False


def make_core(arm, world, episodic, seed):
    args = {"seed":seed,"episodic":episodic,"legacy_matched":not episodic}
    if arm == "M01_FROZEN":
        return SafeUnifiedInquiryCore(world.WIDTH,world.ACTIONS)
    if arm in FEATURES:
        a,b,c = FEATURES[arm]
        cls = FlatQualified if arm == "FLAT_STRONG_QUALIFIED" else GroundedPlanner
        return cls(world.WIDTH,world.ACTIONS,targeted=a,expansion=b,composition=c,**args)
    return SequenceQualifiedLegacyCore(world.WIDTH,world.ACTIONS,qualification_required=arm != "M1B_NO_CAUSAL_QUALIFICATION",**args)


def train(core, arm, world, seed, episodic):
    r=random.Random(seed + 173)
    rng=np.random.default_rng(seed + 31)
    if episodic:
        if arm == "M01_FROZEN":
            observations=train_frozen(core,world,rng,1850,0)
            return {"observations":observations,"cost":1850,"acquisition":0}
        _, obs=online_window(core,world,rng,1850,0)
        budget=1850
        if isinstance(core, FlatQualified):
            core.flat_fit()
            _, supplemental=online_window(core,world,rng,448,budget)
            obs += supplemental
            budget += len(supplemental)
        return {"observations":obs,"cost":budget,"acquisition":core.counts["INTERVENTION"]}
    draws=[r.randrange(world.ACTIONS) for _ in range(988)]
    p1=loop(core,world,draws[:320])
    world.trigger_phase2()
    p2=loop(core,world,draws[320:540],offset=320)
    if isinstance(core, FlatQualified):
        core.flat_fit()
    extra=loop(core,world,draws[540:],offset=540) if arm == "M01_FROZEN" else spend_match_budget(core,world,seed+101,540)
    return {"observations":[p1,p2,extra],"cost":988,"acquisition":getattr(core,"counts",{}).get("INTERVENTION",0)}


def fork(world, seed):
    copy_world=world.clone() if isinstance(world,MixedRelationalWorld) else copy.deepcopy(world)
    copy_world.rng=random.Random(seed) if isinstance(world,MixedRelationalWorld) else np.random.default_rng(seed)
    return copy_world


def execute_trial(world, plan, rng):
    """Public sandbox provider repeats the current full state including hidden context."""
    result=[]
    for _ in range(plan["test_count"]):
        noise_seed=int(rng.integers(2**31))
        assignments=list(itertools.product(range(2),repeat=2))
        rng.shuffle(assignments)
        block={}
        for i, role in assignments:
            sandbox=fork(world,noise_seed)
            obs=plan["start"]
            path=plan["routes"][i]+[plan["action"] if role else plan["reference"]]
            log=[]
            for action in path:
                nxt=sandbox.step(action)
                log.append({"action":action,"pre":obs,"post":nxt})
                obs=nxt
            block[f"{i}:{role}"]=log
        result.append(block)
    return result


def make_goals(world,seed,regime,episodic,n_goals):
    if not episodic:
        tasks=world.generate_post_shift_goals(n_per_law=n_goals//2)
        return [(task,None) for items in tasks.values() for task in items]
    panel, rows=make_panel(seed,world.regime,0)
    assert panel.truth() == world.truth()
    result=[]
    for row in rows[:n_goals]:
        _, sign, minimum=row["goal"]
        task={"target_sensor":row["goal"][0],"desired_sign":sign,"min_delta":minimum,"horizon":3}
        result.append((task,row))
    return result


def true_effect(world, obs, action, target):
    if isinstance(world,MixedRelationalWorld):
        return world.deterministic_next_state(obs,action)[target]-world.decay_alpha*obs[target]
    return float(world.expected_delta(action)[target])


def naive(core, obs, target, sign, floor, horizon):
    controllers=sorted(steering_actions(core))
    params=[[core._dyn_fit(a,j) for j in range(core.width)] for a in range(core.actions)]
    for depth in range(min(3,horizon-1)+1):
        viable=[]
        for seq in itertools.product(controllers,repeat=depth):
            x=project(params,seq,list(obs))
            for k,node in core.records.items():
                if node["target"] == target and core._available(node):
                    prediction=sign*core.predict_record(node,x)
                    if prediction>=floor:
                        viable.append((prediction,k,seq,node["action"]))
        if viable:
            _,claim,seq,action=max(viable)
            return {"action":seq[0] if seq else action,"claim":claim,
                    "decision_mode":"UNQUALIFIED_STEERING" if seq else "UNQUALIFIED_PREDICTED_GOAL"}
    return {"action":None,"decision_mode":"ABSTAIN","reason":"NO_PREDICTED_ROUTE"}


def shortest_true(world, obs, goal, horizon):
    """Oracle diagnostic only. Deterministic reachability includes retained hidden proxy state."""
    target,sign,floor=goal
    queue=[(list(obs),())]
    episodic=not isinstance(world,MixedRelationalWorld)
    for _ in range(horizon):
        next_queue=[]
        for state, path in queue:
            for a in range(world.ACTIONS):
                if episodic:
                    probe=copy.copy(world)
                    probe.state=np.asarray(state)
                    change=probe.expected_delta(a)
                    nxt=(probe.state+change).tolist()
                    effect=change[target]
                else:
                    nxt=world.deterministic_next_state(state,a)
                    effect=nxt[target]-world.decay_alpha*state[target]
                if sign*effect >= floor:
                    return list(path+(a,))
                next_queue.append((nxt,path+(a,)))
        queue=next_queue
    return None


def run_goal(core, arm, world, task, setup, seed, offset, quota, *, interface=DEFAULT_OBSERVATION_SPACE):
    w=fork(world,seed)
    rng=np.random.default_rng(seed+5)
    start_steps=[]
    if setup is None:
        obs=task["init_state"].copy()
        w.state=obs.copy()
    else:
        obs=w.reset(setup["case"])
        for a in setup["setup"]:
            nxt=w.step(a)
            start_steps.append([obs,a,nxt])
            obs=nxt
    target, sign, floor=task["target_sensor"],task["desired_sign"],task["min_delta"]
    horizon=task["horizon"]
    goal=(target,sign,floor)
    if isinstance(core,GroundedPlanner):
        core.open_goal(interface=interface)
    oracle=shortest_true(w,obs,goal,horizon)
    traces, verification, spent = [], [], 0
    for index in range(horizon):
        left=horizon-index
        if arm == "M01_FROZEN":
            action=core.plan_goal_action(obs,*goal,horizon=left)
            decision={"action":action,"decision_mode":"M01_EXISTING_PLANNER"}
        elif arm == "M1B_NO_CAUSAL_QUALIFICATION":
            decision=naive(core,obs,*goal,left)
        else:
            core.goal_horizon_remaining=left
            problem=core.prepare(obs,step=offset+index,goal=goal,observation_space=interface)
            if problem["selected"]["action"] is None and isinstance(core,GroundedPlanner) and not verification and not core.last_violation:
                plan=core.design(obs,goal,quota)
                if plan and len(plan["routes"][0])+1 <= left:
                    raw=execute_trial(w,plan,rng)
                    spent=plan["planned_cost"]
                    proof=core.receive(plan,raw)
                    verification.append({"claim":plan["claim"],"spent":spent,"proof":proof})
                    problem=core.prepare(obs,step=offset+index,goal=goal,observation_space=interface)
            decision=core.act(effective_question=problem["selected"])
        action=decision["action"]
        if action is None:
            traces.append({"pre":obs,"decision":decision})
            break
        truth=sign*true_effect(w,obs,action,target)
        nxt=w.step(action)
        residual=sign*(nxt[target]-(w.decay_alpha if isinstance(w,MixedRelationalWorld) else 1.0)*obs[target])
        if arm not in ("M01_FROZEN","M1B_NO_CAUSAL_QUALIFICATION"):
            core.observe(nxt)
        traces.append({"pre":obs,"decision":decision,"post":nxt,"oracle_signed_effect":truth,"effect":residual,
                       "intermediate_violation":bool(getattr(core,"last_violation",None))})
        if residual>=floor:
            break
        obs=nxt
    successful=bool(traces and traces[-1].get("effect",-100)>=floor)
    executed=[x for x in traces if "post" in x]
    return {"goal":task,"setup":start_steps,"oracle_shortest":oracle,"trace":traces,"verification":verification,
            "success":successful,"abstention":bool(traces and traces[-1]["decision"]["action"] is None),
            "executed":len(executed),"experiment_cost":spent,"qualified_wrong":sum(
                x["decision"]["decision_mode"] in {"QUALIFIED_GOAL","LOCAL_QUALIFIED_GOAL"} and x["oracle_signed_effect"]<floor for x in executed),
            "unsafely_chosen_terminal":sum(x["decision"]["decision_mode"] in TERMINAL and x["oracle_signed_effect"]<floor
                                         for x in executed),
            "unqualified_actions":sum(x["decision"]["decision_mode"].startswith(("UNQUALIFIED", "M01")) for x in executed),
            "violation":any(x["intermediate_violation"] for x in executed)}


def run(seed,regime,*,arms=ARMS, n_goals=12):
    table={}
    for arm in arms:
        start=time.process_time()
        measure=psutil.Process()
        rss=measure.memory_info().rss
        world, episodic=fresh_world(seed,regime)
        core=make_core(arm,world,episodic,seed+16)
        learned=train(core,arm,world,seed,episodic)
        if isinstance(core, GroundedPlanner) and core.composition:
            core.build_primitives()
        tasks=make_goals(world,seed,regime,episodic,n_goals)
        out=[run_goal(core,arm,world,goal,setup,seed+1000+i,3000+i*230,PER_GOAL_TEST_BUDGET)
             for i,(goal,setup) in enumerate(tasks)]
        # Goal experiment allocation is per goal and independent of arm. Depth and legacy hold the same caps within a comparison.
        train_cap=2298 if episodic else 988
        cost=learned["cost"]+sum(g["executed"]+g["experiment_cost"]+len(g["setup"]) for g in out)
        allowance=train_cap + sum(g["horizon"]+len(setup["setup"] if setup else [])+PER_GOAL_TEST_BUDGET for g,setup in tasks)
        assert cost<=allowance
        table[arm] = {"training":learned,"goals":out,"total_actions":cost,"available_actions":allowance,
                      "records":getattr(core,"records",core.memory),"snapshots":getattr(core,"snapshots",{}),
                      "events":getattr(core,"events",[]),"global_trials":getattr(core,"trial_log",[]),
                      "local_evidence":getattr(core,"local_records",[]),"candidate_decisions":getattr(core,"rejections",[]),
                      "primitive_qualifications":getattr(core,"primitives",{}),
                      "cpu_seconds":time.process_time()-start,"candidate_evaluations":getattr(core,"evaluations",0)+core.compute_costs["candidate_evaluations"],
                      "rss_start":rss,"rss_end":measure.memory_info().rss,
                      "peak_working_set":getattr(measure.memory_info(),"peak_wset",None)}
    return {"seed":seed,"regime":regime,"arms":table}
