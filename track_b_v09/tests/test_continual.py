import ast
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
import torch
from track_b_origin.representation import initial
from track_b_v05.environment import RelationWorld
from track_b_v09.experiment import make,save,restore,body_hash
from track_b_v09.learner import CONDITIONS,Dense,Sparse
from track_b_v09.worlds import World,collect,sequences,oracle
from track_b_v09.planner import choose

@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)

@pytest.mark.parametrize('condition',CONDITIONS)
def test_observation_updates_and_preserves_inherited_weights(condition):
    learner=make(condition,0,123);before=body_hash(learner.base.model)
    for i in range(5):learner.observe(collect('AB',700+i,i))
    assert body_hash(learner.base.model)==before
    assert learner.train_rows==(0 if condition=='fixed' else 5*8*32)
    assert {r[4] for r in learner.fit}.isdisjoint(r[4] for r in learner.hold)
    assert learner.curves[0]['mse']>0
    if condition!='fixed':assert any(torch.any(p!=0) for p in learner.net.parameters())

def test_capacity_matches_and_static_has_no_growth():
    for i in range(5):
        neural=make('neural',i,123);all_pairs=make('all_pairs',i,123)
        small=make('neural_small',i,123);static=make('static',i,123)
        assert neural.budget()['parameters']==all_pairs.budget()['parameters']==3426
        assert small.budget()['parameters']==static.budget()['parameters']

def test_vectorized_oracle_matches_scalar_branches():
    env=World('AB',42);start=initial(env.reset());seq=sequences(3)
    obs=np.repeat(start[None,:6],len(seq),axis=0);prev=np.full(len(seq),-1)
    for a in seq.T:obs=env.transition(obs,a,prev);prev=a
    actual=[]
    for actions in seq:
        branch=deepcopy(env)
        for a in actions:result=branch.step(a)
        actual.append(result)
    np.testing.assert_array_equal(obs,np.stack(actual))
    stats=oracle(env,start,3,2,.7)
    assert stats['best']==pytest.approx(float(np.abs(np.stack(actual)[:,2]-.7).min()))

def test_preserved_environment_regression_equivalence():
    for mode,kind in ((1.,'old'),(.55,'shift')):
        old=RelationWorld(53,mode);new=World(kind,53)
        np.testing.assert_array_equal(old.reset(),new.reset())
        for a in [0,2,1,3,4]*5:np.testing.assert_allclose(old.step(a),new.step(a),atol=2e-7,rtol=2e-7)

def test_growth_requires_independent_observed_gain_and_allocates_real_parameters():
    learner=make('growth',0,9);s=next(s for s in range(5,30) if str(s) not in learner.net.blocks)
    rng=np.random.default_rng(4)
    def row(n,ident):
        x=rng.uniform(-.5,.5,(n,28)).astype(np.float32);r=np.zeros((n,30),np.float32);r[:,s]=1
        y=np.zeros((n,6),np.float32);y[:,2]=2+x[:,0]
        return x,np.zeros(n,dtype=int),y,r,ident
    learner.fit=[row(12,f'fit/{j}') for j in range(3)];learner.hold=[row(6,f'hold/{j}') for j in range(3)]
    before=learner.budget()['parameters'];learner.grow()
    assert learner.budget()['parameters']==before+114
    assert torch.count_nonzero(learner.net.blocks[str(s)])==0
    event=next(e for e in learner.events if e['slot']==s)
    assert event['approved'] and set(event['fit_ids']).isdisjoint(event['hold_ids'])
    control=make('growth',0,9);control.fit=[row(12,f'fit/{j}') for j in range(3)];control.hold=[row(6,f'hold/{j}') for j in range(3)]
    for e in control.hold:e[2][:]=0
    control.grow()
    assert str(s) not in control.net.blocks

@pytest.mark.parametrize('condition',['neural','growth','no_replay'])
def test_checkpoint_continuation_is_exact(condition,tmp_path):
    full=make(condition,0,432);part=make(condition,0,432)
    eps=[collect('AB',800+i,i) for i in range(16)]
    for e in eps:full.observe(e)
    for e in eps[:7]:part.observe(e)
    path=tmp_path/'checkpoint.pt';save(path,{'learner':part});resumed=restore(path)['learner']
    for e in eps[7:]:resumed.observe(e)
    assert full.events==resumed.events and full.curves==resumed.curves
    assert full.rng.bit_generator.state==resumed.rng.bit_generator.state
    for k,v in full.net.state_dict().items():torch.testing.assert_close(v,resumed.net.state_dict()[k],rtol=0,atol=0)
    data=bytearray(path.read_bytes());data[-8]^=1;path.write_bytes(data)
    with pytest.raises(AssertionError,match='digest'):restore(path)

def test_planner_retains_observed_predecessor_and_numeric_interface():
    class Toy:
        def predict(self,x,a,source,planning=False):
            pred=np.zeros((len(a),6),np.float32);pred[:,2]=a+source
            return pred,np.full(len(a),3)
    assert choose(Toy(),np.zeros(28,np.float32),1,2,8.,source=7)==1

def test_resume_after_real_dynamic_optimizer_group_allocation(tmp_path):
    learner=make('growth',0,19);slot=next(s for s in range(5,30) if str(s) not in learner.net.blocks)
    rng=np.random.default_rng(5)
    def row(n,ident):
        x=rng.uniform(-.5,.5,(n,28)).astype(np.float32);route=np.zeros((n,30),np.float32);route[:,slot]=1
        residual=np.zeros((n,6),np.float32);residual[:,2]=2+x[:,0]
        return x,np.zeros(n,dtype=int),residual,route,ident
    learner.fit=[row(12,f'synthetic-fit/{j}') for j in range(3)]
    learner.hold=[row(6,f'synthetic-hold/{j}') for j in range(3)];learner.grow()
    assert str(slot) in learner.net.blocks and len(learner.optimizer.param_groups)==2
    full=deepcopy(learner);path=tmp_path/'grown.pt';save(path,{'learner':learner});resumed=restore(path)['learner']
    for i in range(4):
        ep=collect('AB',600+i,i);full.observe(ep);resumed.observe(ep)
    assert len(resumed.optimizer.param_groups)==2
    for k,v in full.net.state_dict().items():torch.testing.assert_close(v,resumed.net.state_dict()[k],rtol=0,atol=0)
    assert torch.count_nonzero(resumed.net.blocks[str(slot)])>0

def test_no_plan_use_really_removes_learned_knowledge_only_from_planning():
    learner=make('no_plan_use',0,12)
    with torch.no_grad():learner.net.bias[2]=.7
    ep=collect('AB',12,0);x=ep.histories();a=ep.actions;s=np.full(len(a),-1)
    pred,_=learner.predict(x,a,s);masked,_=learner.predict(x,a,s,planning=True)
    base=learner.base.predict(x,a,s)[0]
    np.testing.assert_array_equal(masked,base);np.testing.assert_allclose(pred[:,2]-base[:,2],.7,atol=1e-7)

def test_learner_and_planner_do_not_import_evaluator_or_simulator():
    root=Path(__file__).resolve().parents[1]
    for name in ('learner.py','planner.py'):
        tree=ast.parse((root/name).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):assert not any(s in (node.module or '') for s in ('worlds','experiment','evaluation','environment'))
        functions=[n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
        for fn in functions:
            assert not {'kind','oracle','regime','reachable'} & {a.arg for a in fn.args.args}
