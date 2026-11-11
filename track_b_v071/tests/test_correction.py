import ast
from pathlib import Path
import numpy as np
import pytest
import torch

from track_b_v06.experiment import load_v05_frozen_checkpoint
from track_b_v07.loop import ContinuousPlanningLoop as LegacyLoop
from track_b_v07.experiment import trajectory_digest
from track_b_v071.information import expected_information_gain,HypothesisEvidence
from track_b_v071.controller import InformationProbe
from track_b_v071.loop import MechanismLoop,EvidenceFilter
from track_b_v071.evaluation import correct_decision,evaluate
from test_legacy_mechanisms import stable_controller

ROOT=Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def make(condition,cls=MechanismLoop):
    model,cells,edges,path,sha=load_v05_frozen_checkpoint(0,ROOT/'evidence/formal')
    return cls(condition,model,cells,edges,path,sha,9258101,
               static_warmup_episodes=16,validate_every_episodes=4)


def test_information_is_zero_for_identical_hypotheses_and_translation_invariant():
    identical=np.full((3,2,6),10.)
    assert np.allclose(expected_information_gain(identical,[.5,.5],.01),0.,atol=1e-12)
    means=np.stack([np.zeros((3,6)),np.ones((3,6))],axis=1)
    info=expected_information_gain(means,[.5,.5],.01)
    assert np.all(info>0.6)
    assert np.allclose(info,expected_information_gain(means+100.,[.5,.5],.01))
    assert np.all(expected_information_gain(means,[.5,.5],10.)<info)


def test_stable_active_relations_have_zero_adaptive_budget():
    ctl=stable_controller()
    ctl.monitor.records[1].original_edge.token=(1,1)
    bank=HypothesisEvidence(ctl.monitor)
    bank.states[1].update(p=[.001,.999],episodes=[str(i) for i in range(8)])
    policy=InformationProbe(bank,1)
    policy.begin_episode(0,ctl.monitor)
    assert policy.episode_budget==0
    action,event=policy.select(np.zeros(28),2,10,4,ctl)
    assert action==4 and event is None and not policy.logs


def test_adaptive_budget_is_separate_from_information_score():
    ctl=stable_controller();ctl.monitor.records[1].original_edge.token=(1,1)
    bank=HypothesisEvidence(ctl.monitor)
    adaptive=InformationProbe(bank,1,adaptive_budget=True)
    fixed=InformationProbe(bank,1,adaptive_budget=False)
    adaptive.begin_episode(0,ctl.monitor);fixed.begin_episode(0,ctl.monitor)
    assert adaptive.episode_budget==2 and fixed.episode_budget==4
    _,event=adaptive.select(np.zeros(28),2,10,4,ctl)
    assert event is not None and not event['outcome_received']
    with pytest.raises(ValueError,match='actual outcome'):
        adaptive.observe(event,7,9,ctl.monitor)
    adaptive.observe(event,7,9,ctl.monitor,actual_outcome=np.zeros(6),experience_id='ep/0')
    assert event['outcome_received'] and 'target_transition_observed' not in event


@pytest.mark.parametrize('condition,legacy',[('D','D'),('E','E'),('R','E_random')])
def test_legacy_controls_preserve_numeric_trajectories(condition,legacy):
    old=make(legacy,LegacyLoop);new=make(condition)
    schedule=[('E5',4),('E5-Changed',4)]
    old.run_schedule(schedule);new.run_schedule(schedule)
    assert trajectory_digest(old)==trajectory_digest(new)
    assert [x['planned_actions'] for x in old.episode_logs]==[x['planned_actions'] for x in new.episode_logs]


def test_early_validation_requires_two_new_episodes_and_is_separately_removable():
    early,late=make('I'),make('I_no_early')
    for loop in (early,late):loop.bank.alert_episodes={1:{0,1}}
    assert early._validation_due(0)[0] is False
    assert early._validation_due(1)[0] is True
    assert late._validation_due(1)[0] is False
    assert late._validation_due(3)[0] is True
    early.last_validation_episode=1
    assert early._validation_due(2)[0] is False


def test_no_feedback_filter_keeps_original_routing_and_excludes_probe_rows():
    loop=make('I_no_feedback')
    loop.run_schedule([('E5',2)])
    all_samples=loop.base_predictor.samples(loop.episodes)
    filtered=EvidenceFilter(loop.base_predictor);filtered.excluded_ids=loop.probe_ids
    samples=filtered.samples(loop.episodes)
    keep=np.array([str(i) not in loop.probe_ids for i in all_samples.ids])
    assert np.array_equal(samples.source,all_samples.source[keep])
    assert not set(samples.ids)&loop.probe_ids


@pytest.mark.parametrize('condition',['I','I_no_info','I_no_early','I_fixed_budget','I_no_feedback'])
def test_checkpoint_restores_hypotheses_scheduler_and_feedback_exactly(condition,tmp_path):
    schedule=[('E5',2),('E5-Changed',4),('E5',2)]
    full=make(condition);reference=full.run_schedule(schedule)
    part=make(condition);checkpoint=tmp_path/'part.pt'
    part.run_schedule(schedule,checkpoint_path=checkpoint,stop_after_episodes=3)
    restored=make(condition);actual=restored.run_schedule(schedule,checkpoint_path=checkpoint,resume=True)
    assert trajectory_digest(full)==trajectory_digest(restored)
    assert reference['episode_logs']==actual['episode_logs']
    assert reference['mechanism']==actual['mechanism']
    assert reference['probe']==actual['probe']
    assert actual['integrity']['original_edge_weights_intact']


def test_corrected_agent_has_no_evaluator_or_regime_inputs():
    for name in ('information.py','controller.py'):
        text=(ROOT/'track_b_v071'/name).read_text(encoding='utf-8')
        for node in ast.walk(ast.parse(text)):
            if isinstance(node,ast.ImportFrom):
                assert all(a.name not in {'simulator','collect','execute','RelationWorld'} for a in node.names)
            if isinstance(node,ast.Constant) and isinstance(node.value,str):
                assert node.value not in {'E5','E5-Null','E5-Changed','E5-Shift'}


def test_decision_metric_does_not_reward_masking_a_useful_relation():
    useful=dict(rows=20,episodes=8,gain=.02,uncertainty=.001)
    harmful=dict(rows=20,episodes=8,gain=-.02,uncertainty=.001)
    masked=dict(status='SUSPENDED',active_token=[1,1])
    active=dict(status='ACTIVE',active_token=[1,1])
    assert not correct_decision('beneficial',masked,(1,1),useful)
    assert correct_decision('harmful',masked,(1,1),harmful)
    assert not correct_decision('harmful',active,(1,1),harmful)
    assert correct_decision('beneficial',active,(1,1),useful)


def test_initial_decision_metric_includes_real_warmup_experience():
    loop=make('I');schedule=[('E5',4)]
    result=evaluate(loop,loop.run_schedule(schedule),schedule,0)
    assert result['metrics']['relation_decision_steps']>=192
