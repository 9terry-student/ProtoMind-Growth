"""Blind planning with observation-only execution and gated cross-axis transport.

Uses the frozen P4 decision/feedback semantics and the structured learner's
gated Hinge rollout. A learned off-diagonal term transports relation-induced
state deltas in addition to the diagonal decay. No evaluator module is imported.
"""
from functools import lru_cache
from itertools import product

import numpy as np
import torch

from track_b_origin.representation import advance
from track_b_v05.core import features


@lru_cache(maxsize=6)
def sequences(horizon):
    result = np.asarray(list(product(range(5), repeat=horizon)),dtype=np.int64)
    result.setflags(write=False)
    return result


def _gate_vector(values, excluded):
    gates = np.ones(30,dtype=np.float32)
    gates[:5] = 0
    for k,v in values.items():
        gates[int(k)] = float(v)
    if excluded:
        gates[sorted(excluded)] = 0
    return gates


def _advance_prediction(model, histories, actions, sources, delta, gates, cross):
    base, next_sources, route = model.prepare(histories,actions,sources)
    base = base+model.node_correction(histories[:,:6],actions,base_pred=base,planning=True)
    augmented = histories.copy()
    augmented[:,:6] += delta
    routed = route*gates
    with torch.no_grad():
        relation = (model.net(torch.as_tensor(features(augmented),dtype=torch.float32),
                              torch.as_tensor(routed))-model.net.bias).numpy()
    updated = delta*model.gamma[None,:]+relation
    if cross is not None:
        updated += delta @ cross.T
    return base,next_sources,updated,relation,routed


def _best(model,history,horizon,source,delta,gates,cross,axis,goal):
    seq = sequences(horizon)
    h = np.repeat(history[None,:],len(seq),axis=0)
    d = np.repeat(delta[None,:],len(seq),axis=0)
    if np.linalg.norm(delta)>0:
        h[:,:6] -= d
    sources = np.full(len(seq),source)
    for a in seq.T:
        base,sources,d,_,_ = _advance_prediction(model,h,a,sources,d,gates,cross)
        h = advance(h,a,base)
    errors = np.abs((base+d)[:,axis]-goal)
    chosen = int(errors.argmin())
    return seq[chosen],float(errors[chosen])


def _initial_gates(model, tracker, history, horizon, axis, goal, policy, excluded, cross):
    zero = np.zeros(6,dtype=np.float32)
    conf,nonc,full = tracker.gate_maps(model)
    if policy=="P0":
        gates = _gate_vector(full,excluded)
        plan,err = _best(model,history,horizon,-1,zero,gates,cross,axis,goal)
        return "always_on",gates,plan,err
    if policy!="P4":
        raise ValueError(f"Unknown policy {policy}")
    cf,nc = _gate_vector(conf,excluded),_gate_vector(nonc,excluded)
    cp,ce = _best(model,history,horizon,-1,zero,cf,cross,axis,goal)
    if ce<=.13:
        return "confirmed_safe",cf,cp,ce
    np_,ne = _best(model,history,horizon,-1,zero,nc,cross,axis,goal)
    if ne<=.13:
        return "non_contradicted",nc,np_,ne
    if ne>.20:
        gates = _gate_vector(full,excluded)
        pp,pe = _best(model,history,horizon,-1,zero,gates,cross,axis,goal)
        if pe<=.13 and pe+.04<ne:
            return "epistemic_fallback",gates,pp,pe
    if ne<=ce:
        return "non_contradicted_best",nc,np_,ne
    return "confirmed_best",cf,cp,ce


def plan_execute(model, tracker, observed_step, start, horizon, axis, goal, tolerance,
                 policy="P4", excluded=(), fresh_context=False):
    """Give planning only anonymized observations and a callable action endpoint."""
    excluded = set(excluded)
    cross = getattr(model,"cross_matrix",None)
    if cross is not None and not np.any(cross):
        cross = None
    ep_tracker = tracker.clone_for_episode(model,fresh_context=fresh_context)
    history = np.asarray(start,dtype=np.float32).copy()
    branch,gates,first,init_error = _initial_gates(
        model,ep_tracker,history,horizon,axis,goal,policy,excluded,cross)
    source,previous = -1,-1
    delta = np.zeros(6,dtype=np.float32)
    steps = []
    for i in range(horizon):
        seq = first if i==0 else _best(model,history,horizon-i,source,delta,gates,cross,axis,goal)[0]
        action = int(seq[0])
        h = history[None,:].copy()
        if np.linalg.norm(delta)>0:
            h[:,:6] -= delta
        base,next_sources,updated,rel,routed = _advance_prediction(
            model,h,np.asarray([action]),np.asarray([source]),delta[None,:],gates,cross)
        actual = observed_step(action)
        prediction = base[0]+updated[0]
        use = [int(s) for s in np.flatnonzero(routed[0]) if int(s) in model.discovered]
        applied = use if np.max(np.abs(rel[0]))>1e-7 else []
        event = None
        if policy=="P4":
            event = ep_tracker.update_from_transition(model,history,previous,action,actual)
            if event:
                slot = int(event["slot"])
                if event["event_kind"]=="refuted" and gates[slot]>=.5:
                    gates[slot] = 0.0
                    updated.fill(0.0)
                if event["event_kind"]=="confirmed" and gates[slot]<.5 and slot not in excluded:
                    gates[slot] = 1.0
                    updated.fill(0.0)
        steps.append(dict(action=action,observed_before=history[:6].copy(),observed_after=actual,
                          predicted_after=prediction,base_prediction=base[0],
                          relation_delta=rel[0],applied_slots=applied,
                          significant_slots=applied if np.max(np.abs(rel[0]))>.06 else [],
                          validity_feedback=event))
        delta = updated[0]
        history = advance(history,action,actual)
        source,previous = int(next_sources[0]),action
    err = float(abs(float(history[axis])-goal))
    return dict(initial_plan=first.tolist(),decision_branch=branch,initial_predicted_error=init_error,
                actions=[s["action"] for s in steps],error=err,success=bool(err<=tolerance),
                steps=steps,validity_final=ep_tracker.summary(model))
