import ast
from copy import deepcopy
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from track_b_v06.experiment import load_v05_frozen_checkpoint
from track_b_v06.loop import load_v06_checkpoint
from track_b_origin.representation import initial
from track_b_v08.loop import AdaptiveLoop
from track_b_v08.planner import GoalPlanner,rollout
from track_b_v08.experiment import trajectory_digest,evaluation_seed
from track_b_v08.evaluation import evaluate

ROOT=Path(__file__).resolve().parents[2]

@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)

def make(condition):
    model,cells,edges,path,sha=load_v05_frozen_checkpoint(0,ROOT/'evidence/formal')
    return AdaptiveLoop(condition,model,cells,edges,path,sha,10258101,
        static_warmup_episodes=16,validate_every_episodes=4)

def test_replanning_rollout_preserves_actual_source_cell():
    class Toy:
        def predict(self,x,a,s):
            y=np.zeros((len(a),6));y[:,2]=s+a
            return y,np.full(len(a),9),np.full(len(a),-1)
    values,nodes,_=rollout(Toy(),np.zeros(28),[(0,1)],source=7)
    assert values[0,0,2]==7 and values[0,1,2]==10
    assert nodes.tolist()==[[9,9]]

def test_expected_loss_is_not_loss_of_expected_prediction(monkeypatch):
    loop=make('U_CL');p=loop.planner
    samples=np.zeros((2,2,1,6));samples[:,0,0,2]=[-1,1];samples[:,1,0,2]=[.3,.3]
    monkeypatch.setattr(p,'uncertain_rollout',lambda *args:(samples,np.zeros((2,2,1),dtype=int)))
    p.begin_episode();out=p.plan(np.zeros(28),[(0,),(1,)],2,0.)
    assert out['actions']==(1,) # E|Y|=.3 versus 1, whereas |EY| prefers first.
    assert p.logs[0]['score']==pytest.approx(.3)

def test_degenerate_posterior_matches_mean_and_keeps_hypothesis_fixed():
    loop=make('U_CL');seq=np.asarray(list(product(range(5),repeat=3)))
    for state in loop.bank.states.values():state['p']=[0.,1.]
    start=initial(np.linspace(-.3,.6,6).astype(np.float32))
    samples,_=loop.planner.uncertain_rollout(start,seq,-1)
    other=GoalPlanner(loop.controller,loop.bank,'mean',12)
    mean,_=other.uncertain_rollout(start,seq,-1)
    assert np.allclose(samples,mean,atol=2e-6)
    for _,_,p,indices in loop.planner.hypotheses():assert np.all(indices==1)

@pytest.mark.parametrize('condition',['N_OL','N_CL','G_CL','A_CL','I_CL','U_CL','U_mean','U_no_probe','U_no_validation'])
def test_checkpoint_resume_exact_for_every_new_policy(condition,tmp_path):
    schedule=[('E5',3),('E5-Changed',3)]
    full=make(condition);full.run_schedule(schedule)
    stopped=make(condition);path=tmp_path/'resume.pt'
    stopped.run_schedule(schedule,path,stop_after_episodes=3)
    restored=make(condition);restored.run_schedule(schedule,path,resume=True)
    assert trajectory_digest(full)==trajectory_digest(restored)
    assert full.episode_logs==restored.episode_logs
    assert full.bank.state_dict()['states']==restored.bank.state_dict()['states']
    assert full.controller.state_dict()==restored.controller.state_dict()
    assert full.planner.state_dict()==restored.planner.state_dict()
    assert len(restored.episodes)*12+192==264
    assert load_v06_checkpoint(path)['completed_episodes']==6

def test_oracle_is_posthoc_and_prefix_regrets_telescope(monkeypatch):
    loop=make('U_CL')
    monkeypatch.setattr('track_b_v08.loop.execute',lambda *a:pytest.fail('Policy requested oracle'))
    result=loop.run_schedule([('E5',3)])
    before=trajectory_digest(loop);bank=deepcopy(loop.bank.state_dict()['states'])
    result=evaluate(loop,result)
    assert trajectory_digest(loop)==before and loop.bank.state_dict()['states']==bank
    assert result['metrics']['max_oracle_decomposition_error']<1e-6
    assert result['metrics']['goal_plan_calls']==9
    for log in result['episode_logs']:
        assert [x['remaining'] for x in log['planning_v08']]==list(range(log['horizon'],0,-1))
        assert all(x['solver_gap']==0 for x in log['planning_v08'])

def test_seed_partitions_are_disjoint():
    stages=[{evaluation_seed(stage,s,i) for s in range(6) for i in range(3)}
            for stage in ('development','confirmation','test')]
    assert all(len(s)==18 for s in stages)
    assert all(not stages[a]&stages[b] for a,b in ((0,1),(0,2),(1,2)))

def test_planner_has_no_evaluator_or_simulator_dependency():
    tree=ast.parse((ROOT/'track_b_v08/planner.py').read_text())
    imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    assert not any(x and any(w in x for w in ('evaluation','environment','experiment','loop')) for x in imports)

def test_restore_rejects_changed_schedule_and_corrupt_checkpoint(tmp_path):
    loop=make('U_CL');p=tmp_path/'resume.pt';loop.run_schedule([('E5',2)],p,stop_after_episodes=1)
    with pytest.raises(ValueError,match='configuration'):make('U_CL').run_schedule([('E5',3)],p,resume=True)
    with p.open('ab') as f:f.write(b'corrupt')
    with pytest.raises(RuntimeError,match='SHA-256'):load_v06_checkpoint(p)
