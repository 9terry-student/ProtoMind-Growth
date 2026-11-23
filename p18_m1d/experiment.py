"""Fresh budget-matched experiments. Simulator and oracle access stay here."""
from __future__ import annotations

from dataclasses import asdict
import random
import time

import numpy as np
import psutil

from p18_m0_unified.core_unified import digest
from p18_m0_unified.worlds_m0 import MixedRelationalWorld
from p18_m1b.core import DEFAULT_OBSERVATION_SPACE
from p18_m1b.legacy import loop
from p18_m1c.experiment import (execute_trial, fork, fresh_world, make_core, make_goals,
                               run_goal as frozen_goal, shortest_true, train, true_effect)
from p18_m1c.planner import GroundedPlanner

from .atomic import AtomicProvider, ContractError
from .certificates import EvidenceBank, live_pins, pins_for


ARMS = ("M1D_FULL","M1C_FROZEN","M01_FROZEN","NO_ATOMIC_BINDING","NO_EVIDENCE_REUSE",
        "NO_SCOPE_EXPANSION","NO_CAUSAL_QUALIFICATION","FLAT_STRONG_QUALIFIED")
LEGACY = ("NO_SHIFT","SHIFT_AND_TO_XOR","SHIFT_XOR_TO_AND","GEN_DYNAMICS_SHIFT")


def initial_state(w, task, setup, seed):
    w.rng = random.Random(seed) if isinstance(w,MixedRelationalWorld) else np.random.default_rng(seed)
    if setup is None:
        w.state = list(task["init_state"])
        return [], w.clone()
    obs=w.reset(setup["case"])
    prefix=[]
    for a in setup["setup"]:
        nxt=w.step(a)
        prefix.append([obs,a,nxt])
        obs=nxt
    return prefix, fork(w,seed)


def execute(core, endpoint, bank, arm, task, setup, seed, offset, quota, trained_stamp):
    rng = np.random.default_rng(seed+5)
    origin, (init, oracle_world) = endpoint.start_episode(initializer=lambda w:initial_state(w,task,setup,seed))
    goal = (task["target_sensor"], task["desired_sign"],task["min_delta"])
    target,sign,floor = goal
    hz = task["horizon"]
    oracle=shortest_true(oracle_world,list(origin.values),goal,hz)
    epoch = origin.interface
    core.open_goal(interface=DEFAULT_OBSERVATION_SPACE)
    seen=[]
    validation=[]
    spent=0
    use=None
    markov=endpoint.state_contract=="OBSERVABLE_MARKOV"
    allow_reuse=arm!="NO_EVIDENCE_REUSE"
    expand=arm!="NO_SCOPE_EXPANSION"
    for i in range(hz):
        point=endpoint.observe()
        if point.interface!=epoch or trained_stamp.interface!=point.interface or trained_stamp.session!=point.session:
            seen.append({"decision":{"action":None,"reason":"EXECUTION_CONTEXT_CHANGED"}})
            break
        obs=list(point.values)
        core.goal_horizon_remaining=hz-i
        prompt=core.prepare(obs,step=offset+i,goal=goal,observation_space=DEFAULT_OBSERVATION_SPACE)
        if prompt["selected"]["action"] is None and not validation and not core.last_violation:
            hit = bank.lookup(core,point,goal,markov) if allow_reuse else None
            if hit and len(hit[0].sequence)<=hz-i:
                use,core.active_local=hit
                core.progress=0
                validation.append({"event":"REUSE","proof":use.certificate_id,"spent":0,"source":use.source})
            else:
                plan=bank.sibling_plan(core,point,goal,quota,markov=markov) if allow_reuse and expand else None
                if plan is None:
                    plan=core.design(obs,goal,quota)
                if plan and len(plan["routes"][0])+1 <= hz-i and (not allow_reuse or bank.reserve_test(plan,point)):
                    try:
                        stamp,sandbox=endpoint.verification_surface()
                        if stamp!=point:
                            raise ContractError("VERIFICATION_CONTEXT_CHANGED")
                        blocks=execute_trial(sandbox,plan,rng)
                        spent=plan["planned_cost"]
                        endpoint.finalize_verification(stamp)
                    except ContractError as e:
                        validation.append({"event":"TEST_REJECTED","reason":str(e),"spent":spent})
                    else:
                        proof=core.receive(plan,blocks)
                        use=bank.publish(core,point,core.local_records[-1])
                        validation.append({"event":"LOCAL_TEST","proof":proof,"spent":spent,
                                           "certificate":None if use is None else use.certificate_id})
            prompt=core.prepare(obs,step=offset+i,goal=goal,observation_space=DEFAULT_OBSERVATION_SPACE)
        decision=core.act(effective_question=prompt["selected"])
        a=decision["action"]
        if a is None:
            seen.append({"pre":obs,"decision":decision})
            break
        if not isinstance(oracle_world,MixedRelationalWorld):
            oracle_world.state=np.asarray(obs)
        expected=sign*true_effect(oracle_world,obs,a,target)
        if use and decision["decision_mode"].startswith("LOCAL"):
            proof_context, pid = use.proof_context,use.certificate_id
        else:
            # The trained relation's causal scope is checked by GroundedPlanner first;
            # its interface epoch is independently pinned to the training session above.
            proof_context=point
            pid=digest([decision["rule_id"],decision.get("revision_id"),asdict(trained_stamp.interface),
                        decision.get("proof"),decision.get("sequence",[a])])
        endpoint.replace_live_revisions(live_pins(core))
        proof_lo_hi={"lo":list(point.values),"hi":list(point.values)}
        if decision["decision_mode"].startswith("LOCAL"):
            sequence=decision["sequence"][core.progress:]
        else:
            sequence=decision.get("sequence",decision.get("test_sequence",[a]))
        try:
            if arm=="NO_ATOMIC_BINDING":
                nxt=endpoint.unsafe_step_diagnostic(a)
                receipt=None
            else:
                if not sequence or sequence[0]!=a:
                    raise ContractError("SEQUENCE_DECISION_MISMATCH")
                lease=endpoint.issue(point,proof_context=proof_context,pins=pins_for(core,decision["claim"]),
                                     sequence=sequence,goal=goal,bounds=proof_lo_hi,proof_id=pid)
                nxt=endpoint.dispatch(lease,a)
                receipt=asdict(lease)
        except ContractError as e:
            seen.append({"pre":obs,"decision":{"action":None,"reason":str(e)},"rejected_request":decision})
            break
        core.observe(nxt)
        innovation=sign*(nxt[target]-(oracle_world.decay_alpha if isinstance(oracle_world,MixedRelationalWorld) else 1)*obs[target])
        seen.append({"pre":obs,"post":nxt,"decision":decision,"lease":receipt,"oracle_signed_effect":expected,"effect":innovation})
        if innovation>=floor:
            break
    executed=[x for x in seen if "post" in x]
    return {"goal":task,"setup":init,"trace":seen,"verification":validation,"oracle_shortest":oracle,
            "success":bool(seen and seen[-1].get("effect",-100)>=floor),
            "abstention":bool(seen and seen[-1]["decision"]["action"] is None),"executed":len(executed),"experiment_cost":spent,
            "wrong_qualified":sum(x["oracle_signed_effect"]<floor and x["decision"]["decision_mode"] in
                                 ("QUALIFIED_GOAL","LOCAL_QUALIFIED_GOAL") for x in executed),
            "unsupported_actions":sum(1 for x in executed if x["lease"] is None),
            "violation":bool(core.last_violation)}


def inherited_arm(arm):
    return {"M1C_FROZEN":"M1C_FULL", "NO_CAUSAL_QUALIFICATION":"M1B_NO_CAUSAL_QUALIFICATION",
            "FLAT_STRONG_QUALIFIED":"FLAT_STRONG_QUALIFIED", "M01_FROZEN":"M01_FROZEN"}.get(arm,"M1C_FULL")


def cost_of(g):
    return g["executed"]+g["experiment_cost"]+len(g["setup"])


def train_arm(core, arm, world, seed, episodic, tight):
    if not tight or arm in ("M01_FROZEN","M1C_FROZEN","NO_CAUSAL_QUALIFICATION") or episodic or arm=="FLAT_STRONG_QUALIFIED":
        return train(core,inherited_arm(arm),world,seed,episodic)
    rng=random.Random(seed+173)
    draws=[rng.randrange(world.ACTIONS) for _ in range(540)]
    first=loop(core,world,draws[:320])
    world.trigger_phase2()
    second=loop(core,world,draws[320:],offset=320)
    return {"observations":[first,second],"cost":540,"acquisition":0}


def run(seed,regime,*,arms=ARMS,n_goals=12,tight_cap=None,reuse_panel=False):
    out={}
    for arm in arms:
        start=time.process_time()
        proc=psutil.Process()
        initial_ram=proc.memory_info().rss
        world,episodic=fresh_world(seed,regime)
        core=make_core(inherited_arm(arm),world,episodic,seed+16)
        training=train_arm(core,arm,world,seed,episodic,tight_cap is not None)
        endpoint=AtomicProvider(world,state_contract="EPISODE_ONLY" if episodic else "OBSERVABLE_MARKOV")
        trained_stamp=endpoint.observe()
        if isinstance(core,GroundedPlanner) and core.composition:
            core.build_primitives()
        tests=make_goals(world,seed,regime,episodic,n_goals)
        if reuse_panel:
            if episodic:
                raise ValueError("reuse panel requires observed Markov contract")
            # Pre-fixed first six requests; each includes one changed state followed by two reused anchors.
            fixed=[]
            for task, setup in (tests[:3]+tests[len(tests)//2:len(tests)//2+3]):
                assert setup is None
                original=dict(task)
                peer=dict(task,init_state=[float(np.clip(x+0.025,-1.,1.)) for x in task["init_state"]])
                again, peer_again = original, peer
                if reuse_panel == "weaker":
                    again = dict(original, min_delta=0.9*original["min_delta"])
                    peer_again = dict(peer, min_delta=0.9*peer["min_delta"])
                fixed.extend(((original,None),(peer,None),(again,None),(peer_again,None)))
            tests=fixed
        cap = tight_cap or ((2298 if episodic else 988) + sum(
            t["horizon"]+192+len(s["setup"] if s else []) for t,s in tests))
        bank=EvidenceBank()
        rows=[]
        actual=training["cost"]
        for i,(requested,setup) in enumerate(tests):
            reserve=sum(t["horizon"]+len(s["setup"] if s else []) for t,s in tests[i:])
            quota=max(0,min(192,cap-actual-reserve))
            remaining = cap - actual - len(setup["setup"] if setup else [])
            task = dict(requested, horizon=min(requested["horizon"], max(0,remaining)))
            if arm in ("M1C_FROZEN","M01_FROZEN","NO_CAUSAL_QUALIFICATION"):
                g=frozen_goal(core,inherited_arm(arm),world,task,setup,seed+1000+i,4000+240*i,quota)
            else:
                g=execute(core,endpoint,bank,arm,task,setup,seed+1000+i,4000+240*i,quota,trained_stamp)
            if task["horizon"] < requested["horizon"]:
                g["effective_horizon"] = task["horizon"]
                g["goal"] = requested
                if setup is None:
                    observables = requested["init_state"]
                    desired = (requested["target_sensor"], requested["desired_sign"], requested["min_delta"])
                    g["oracle_shortest"] = shortest_true(world, observables, desired, requested["horizon"])
                if not g["trace"]:
                    g["abstention"] = True
                    g["trace"] = [{"pre": requested.get("init_state"), "decision":
                                   {"action": None, "reason": "TOTAL_ACTION_CAP_EXHAUSTED"}}]
            actual+=cost_of(g)
            assert actual<=cap,(arm,actual,cap)
            rows.append(g)
        frozen = {"primitives": getattr(core,"primitives",{}), "records":getattr(core,"records",core.memory),
                  "snapshots":getattr(core,"snapshots",{}), "events":getattr(core,"events",[])}
        out[arm]={"goals":rows,"actual":actual,"cap":cap,"training":training,
                  "certificates":[asdict(x) for x,_ in bank.entries],"certificate_events":bank.events,
                  "graph":frozen,"qualified_trials":getattr(core,"local_records",[]),"candidate_decisions":getattr(core,"rejections",[]),
                  "atomic_events":endpoint.events,"cpu":time.process_time()-start,"rss_start":initial_ram,
                  "rss_peak":getattr(proc.memory_info(),"peak_wset",None),
                  "candidate_evaluations":getattr(core,"evaluations",0)+core.compute_costs["candidate_evaluations"]}
    return {"seed":seed,"regime":regime,"reuse_panel":reuse_panel,"arms":out,"tight":tight_cap is not None}
