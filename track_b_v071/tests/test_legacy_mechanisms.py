"""Passing reproductions of the five legacy issues, written before correction."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from track_b_v06.experiment import load_v05_frozen_checkpoint
from track_b_v07.controller import ActiveRelationProbe
from track_b_v07.loop import ContinuousPlanningLoop

ROOT = Path(__file__).resolve().parents[2]


def stable_controller():
    coefficients = np.zeros((19, 6)); coefficients[0] = 2.
    edge = SimpleNamespace(coefficients=coefficients, lower=(-10.,)*6, upper=(10.,)*6)
    rec = SimpleNamespace(original_edge=edge, active_edge=edge, candidate_edge=None,
                          source_cell=(7, 1), target_cell=(9, 1), pair=(7,9),
                          confirmation_stats={"episodes": 1000}, predictive_gain=1.,
                          uncertainty=1e-8, status="ACTIVE")
    class NumericRollout:
        def rollout(self, history, sequences):
            n=len(sequences)
            return np.zeros((n,2,6)), np.tile([7,9],(n,1)), np.zeros((n,2))
    return SimpleNamespace(monitor=SimpleNamespace(records={1:rec}),node_predictor=NumericRollout())


def test_identical_hypotheses_still_receive_positive_legacy_score():
    ctl=stable_controller(); policy=ActiveRelationProbe(1)
    policy.begin_episode(0,ctl.monitor)
    _,event=policy.select(np.zeros(28),2,10,4,ctl)
    assert np.array_equal(ctl.monitor.records[1].original_edge.coefficients,
                          ctl.monitor.records[1].active_edge.coefficients)
    assert event["predicted_utility"] > 0  # effect energy, not hypothesis separation


def test_legacy_marks_observed_without_any_environment_outcome():
    ctl=stable_controller(); policy=ActiveRelationProbe(1)
    event={"relation":1}
    policy.observe(event,7,9,ctl.monitor)
    assert event["target_transition_observed"] is True
    source=(ROOT/'track_b_v07/loop.py').read_text(encoding='utf-8')
    tree=ast.parse(source)
    observe=[n.lineno for n in ast.walk(tree) if isinstance(n,ast.Call)
             and isinstance(n.func,ast.Attribute) and n.func.attr=='observe'
             and isinstance(n.func.value,ast.Attribute) and n.func.value.attr=='prober']
    actual=[n.lineno for n in ast.walk(tree) if isinstance(n,ast.Assign)
            and any(isinstance(x,ast.Name) and x.id=='actual_obs' for x in n.targets)]
    assert observe[0] < actual[0]


def test_stable_active_relation_consumes_full_budget_repeatedly():
    ctl=stable_controller(); policy=ActiveRelationProbe(2)
    for ep in range(3):
        policy.begin_episode(ep,ctl.monitor)
        for step in range(2,6):
            policy.select(np.zeros(28),step,12-step,4,ctl)
        assert policy.spent==4
    assert len(policy.logs)==12


def make_old(condition):
    torch.set_num_threads(1)
    model,cells,edges,path,sha=load_v05_frozen_checkpoint(0,ROOT/'evidence/formal')
    # This old confirmation seed is used ONLY for mechanism/error reproduction.
    return ContinuousPlanningLoop(condition,model,cells,edges,path,sha,753101,
                                  static_warmup_episodes=16,validate_every_episodes=4)


def test_fixed_validation_cannot_react_during_first_three_episodes():
    loop=make_old('E')
    result=loop.run_schedule([('E5',3)])
    assert result['metrics']['probe_actions'] > 0
    assert not any(log['revalidated'] for log in result['episode_logs'])
    assert loop.monitor.validation_cycles==1  # warmup only


def test_continuation_cannot_affect_same_episode_goal_horizon():
    d,e=make_old('D'),make_old('E')
    rd,re=d.run_schedule([('E5',1)]),e.run_schedule([('E5',1)])
    h=rd['episode_logs'][0]['horizon']
    assert np.array_equal(d.episodes[0].actions[:h],e.episodes[0].actions[:h])
    assert np.array_equal(d.episodes[0].outcomes[:h],e.episodes[0].outcomes[:h])
    assert rd['metrics']['goal_success_rate']==re['metrics']['goal_success_rate']
    assert all(p['step']>=h for p in e.prober.logs)
    assert not np.array_equal(d.episodes[0].actions[h:],e.episodes[0].actions[h:])
