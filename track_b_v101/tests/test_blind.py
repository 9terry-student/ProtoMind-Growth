import ast
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
import torch
from track_b_origin.representation import initial
from track_b_v101.experiment import make, save, restore, body_hash, suite, terminal, is_match
from track_b_v101.fitting import fit_hinge, fit_relation
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind, sequences


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


@pytest.mark.parametrize('seed',[191000000,191000013,191000031])
def test_world_vectorization_and_counterfactual_physics(seed):
    sp=BlindWorldSpec(seed)
    env=BlindWorld('ABC',seed,sp)
    start=initial(env.reset())
    seq=sequences(3)
    batch=terminal(env,start,seq)
    scalar=[]
    for actions in seq:
        branch=deepcopy(env)
        for a in actions:
            y=branch.step(a)
        scalar.append(y)
    np.testing.assert_allclose(batch,scalar,atol=1e-6)
    rng=np.random.default_rng(seed)
    x=rng.uniform(-1,1,(200,6)).astype(np.float32)
    for name,r in sp.relations.items():
        prev=np.full(len(x),(r['slot']-5)//5)
        a=np.full(len(x),(r['slot']-5)%5)
        delta=env.transition(x,a,prev)-BlindWorld('ABC',seed,sp,disable=(name,)).transition(x,a,prev)
        expected=np.zeros_like(x)
        expected[:,r['d']]=r['c']*np.maximum(r['s_dir']*x[:,r['k']]-r['th'],0)
        np.testing.assert_allclose(delta,expected,atol=8e-7)


def test_generator_varies_physics_beyond_action_permutations():
    specs=[BlindWorldSpec(191000000+i) for i in range(40)]
    assert set(sp.axes[0] for sp in specs)==set(range(6))
    assert np.ptp([sp.gamma[sp.axes[3]] for sp in specs])>.5
    for label in specs[0].relations:
        assert {np.sign(sp.relations[label]['c']) for sp in specs}=={-1,1}
        assert {sp.relations[label]['s_dir'] for sp in specs}=={-1,1}
        assert np.ptp([sp.relations[label]['th'] for sp in specs])>.5


@pytest.mark.parametrize('sign',[-1.,1.])
@pytest.mark.parametrize('direction',[-1.,1.])
def test_identifiable_signed_hinge(sign,direction):
    rng=np.random.default_rng(43)
    x=rng.uniform(-1,1,(200,6))
    y=np.zeros((200,6))
    y[:,4]=sign*1.17*np.maximum(direction*x[:,2]-.17,0)
    spec=fit_relation(x,y,np.full(6,.02))
    assert is_match(spec,dict(k=2,d=4,s_dir=direction,th=.17,c=sign*1.17))
    assert spec['free_parameters']==2


def test_degrees_of_freedom_and_inactive_evidence_required():
    assert fit_hinge(np.array([.1,.6]),np.array([.2,.8]),.01) is None
    u=np.linspace(.2,.9,30)
    assert fit_hinge(u,1.3*(u+.3),.01) is None
    rng=np.random.default_rng(44)
    assert fit_relation(rng.normal(size=(100,6)),rng.normal(size=(100,6))*.03,np.full(6,.04)) is None


def synthetic(condition,zero_hold=False):
    g=make(condition,0,123)
    rng=np.random.default_rng(9)
    slot=18
    def row(i,hold):
        x=rng.uniform(-1,1,(20,28)).astype(np.float32)
        a=np.full(20,3)
        y=np.zeros((20,6),np.float32)
        y[:,4]=0 if hold and zero_hold else -1.4*np.maximum(x[:,2]-.1,0)
        route=np.zeros((20,30),np.float32)
        route[:,slot]=1
        route[:,3]=1
        return x,a,y,route,f'{"h" if hold else "f"}/{i}'
    g.fit=[row(i,False) for i in range(6)]
    g.hold=[row(i,True) for i in range(4)]
    g.curves=[{}]*24
    def nodes(rows,excluded):
        assert all(e[4].startswith('f/') for e in rows)
        g.use_outcome_node=True
        return {},{}
    g._build_node_bank=nodes
    g._clean_ep_residual=lambda e,bx,br:e[2]
    g._compile_node_lut=lambda bx,br:np.zeros((5,4097,6),np.float32)
    return g,slot


def test_hold_disagreement_rejects_false_approval():
    g,slot=synthetic('growth',True)
    g.grow()
    assert slot not in g.discovered
    assert all(not e['approved'] for e in g.events)


def test_all_pairs_growth_identical_estimator_and_gate():
    g,slot=synthetic('growth')
    a,_=synthetic('all_pairs')
    assert g.budget()['parameters']<a.budget()['parameters']
    g.grow()
    a.grow()
    assert slot in g.discovered and g.events==a.events
    assert g.discovered_specs==a.discovered_specs
    torch.testing.assert_close(g.net.blocks[str(slot)],a.net.blocks[str(slot)],rtol=0,atol=0)
    event=g.events[0]
    assert set(event['fit_ids']).isdisjoint(event['hold_ids'])


@pytest.mark.parametrize('condition',['growth','all_pairs','no_preserve','no_cond_fit','no_chain_rollout','no_plan_use','no_relations','neural','v10_growth'])
def test_numeric_experience_preserves_backbone(condition):
    g=make(condition,0,98)
    before=body_hash(g.base.model)
    if condition!='v10_growth':
        np.testing.assert_array_equal(g.gamma,np.zeros(6))
    sp=BlindWorldSpec(191000000)
    for i in range(16):
        g.observe(collect_blind('A',191001000+i,i,sp,length=16))
    assert before==body_hash(g.base.model)
    assert g.train_rows==16*8*32


def test_exact_resume_with_rng_and_corruption_detection(tmp_path):
    sp=BlindWorldSpec(191000013)
    episodes=[collect_blind('A',191002000+i,i,sp,16) for i in range(28)]
    full=make('growth',0,123)
    part=make('growth',0,123)
    for ep in episodes:
        full.observe(ep)
    for ep in episodes[:15]:
        part.observe(ep)
    path=tmp_path/'state.pt'
    save(path,dict(learner=part))
    resumed=restore(path)['learner']
    for ep in episodes[15:]:
        resumed.observe(ep)
    assert full.events==resumed.events and full.curves==resumed.curves
    assert full.rng.bit_generator.state==resumed.rng.bit_generator.state
    np.testing.assert_array_equal(full.gamma,resumed.gamma)
    np.testing.assert_array_equal(full.node_lut,resumed.node_lut)
    for key,value in full.net.state_dict().items():
        torch.testing.assert_close(value,resumed.net.state_dict()[key],rtol=0,atol=0)
    data=bytearray(path.read_bytes())
    data[-8]^=1
    path.write_bytes(data)
    with pytest.raises(AssertionError,match='digest'):
        restore(path)


def test_planning_ablations_have_identical_learned_weights():
    learners=[make(c,0,123) for c in ('growth','no_chain_rollout','no_plan_use')]
    sp=BlindWorldSpec(191000031)
    for i in range(28):
        ep=collect_blind('A',191003000+i,i,sp,16)
        for g in learners:
            g.observe(ep)
    for g in learners[1:]:
        for key,value in learners[0].net.state_dict().items():
            torch.testing.assert_close(value,g.net.state_dict()[key],rtol=0,atol=0)
        np.testing.assert_array_equal(g.node_lut,learners[0].node_lut)


def test_preallocation_does_not_leak_auxiliary_bias_into_predictions():
    g=make('growth',0,123)
    a=make('all_pairs',0,123)
    sp=BlindWorldSpec(191000013)
    for i in range(32):
        ep=collect_blind('A',191004000+i,i,sp,16)
        g.observe(ep)
        a.observe(ep)
    test=collect_blind('ABC',191009000,'probe',sp,16)
    x=test.histories()
    gp,_=g.predict(x,test.actions,np.full(16,-1))
    ap,_=a.predict(x,test.actions,np.full(16,-1))
    np.testing.assert_array_equal(gp,ap)


def test_oracle_eligibility_is_auditable_and_no_worlds_replaced():
    rows=suite(191000000)
    assert len(rows)==9
    for r in rows:
        if r['eligible']:
            assert r['oracle_best']<=.12 and all(v>.16 for v in r['cf_best'].values())
        if r['tag']=='unreachable':
            assert r['oracle_best']>.12


def test_no_simulator_or_truth_import_or_argument_in_learner_planner():
    for name in ('learner.py','planner.py','fitting.py'):
        path=Path(__file__).resolve().parents[1]/name
        tree=ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):
                assert not any(s in (node.module or '') for s in ('worlds','experiment','evaluation','environment'))
            if isinstance(node,ast.FunctionDef):
                assert not {'kind','oracle','regime','spec','truth','world'} & {a.arg for a in node.args.args}


def test_analytical_intercept_recovers_extreme_thresholds():
    from track_b_v101.fitting import fit_relation_v101
    rng=np.random.default_rng(2026)
    # Case 1: Low threshold th=-0.44 with only 2 inactive points out of 15
    x_low=rng.uniform(-.35,.75,(15,6))
    x_low[0,3]=-.62
    x_low[1,3]=-.51
    y_low=np.zeros((15,6))
    y_low[:,1]=-1.45*np.maximum(x_low[:,3]+.44,0.)
    assert fit_relation_v101(x_low,y_low,np.full(6,.03)) is None
    spec_low=fit_relation(x_low,y_low,np.full(6,.03))
    assert is_match(spec_low,dict(k=3,d=1,s_dir=1.,th=-.44,c=-1.45))
    # Case 2: High threshold th=+0.22 with only 3 active points out of 14
    x_high=rng.uniform(-.6,.18,(14,6))
    x_high[-3:,4]=np.array([.27,.30,.33])
    y_high=np.zeros((14,6))
    y_high[:,2]=1.60*np.maximum(x_high[:,4]-.22,0.)
    assert not is_match(fit_relation_v101(x_high,y_high,np.full(6,.03)),dict(k=4,d=2,s_dir=1.,th=.22,c=1.60))
    spec_high=fit_relation(x_high,y_high,np.full(6,.03))
    assert is_match(spec_high,dict(k=4,d=2,s_dir=1.,th=.22,c=1.60))


def test_pure_window_quality_prevents_straddling_regime_corruption():
    seed=2026112100000203
    sp=BlindWorldSpec(seed)
    g=make('growth',1,seed+7)
    v101=make('v101_growth',1,seed+7)
    nop=make('no_preserve',1,seed+7)
    schedule=[('old',16),('A',32),('B',16)]
    flat=[k for k,n in schedule for _ in range(n)]
    for n,kind in enumerate(flat):
        ep=collect_blind(kind,seed+1000+n*53,n,sp,length=16)
        g.observe(ep)
        v101.observe(ep)
        nop.observe(ep)
    slot_a=sp.relations['A']['slot']
    assert slot_a in g.discovered and is_match(g.discovered_specs.get(slot_a),sp.relations['A'])
    assert slot_a not in v101.discovered
    assert float(nop.net.blocks[str(slot_a)].detach().norm())==0.0 if str(slot_a) in nop.net.blocks else True

