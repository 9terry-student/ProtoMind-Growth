"""Auditable physical and fit-boundary regression tests for E-A2."""
import numpy as np

from tools.v1010_common import shared_stream, stream_record, restore_stream
from tools.v1010_models import estimate_coupling
from tools.v1010_world import CrossAxisDynamicsWorld, CrossAxisDynamicsSpec, STRENGTHS, abc_tasks
from track_b_v101.generalized_driver_world import (
    GeneralizedDriverSpec, GeneralizedDriverWorld, build_generalized_abc_suite,
)

SEED = 2026112310100099


def test_diagonal_is_bit_exact_and_preserves_targets():
    frozen_spec = GeneralizedDriverSpec(SEED,"E0")
    diagonal = CrossAxisDynamicsSpec(SEED,"E0")
    rng = np.random.default_rng(SEED)
    for kind in ("old","A","B","C","ABC","AB","BC","AC","reverse"):
        for null in (False,True):
            before = GeneralizedDriverWorld(kind,SEED,frozen_spec,null_world=null)
            after = CrossAxisDynamicsWorld(kind,SEED,diagonal,null_world=null)
            np.testing.assert_array_equal(before.reset(),after.reset(),strict=True)
            for action in rng.integers(5,size=25):
                np.testing.assert_array_equal(before.step(action),after.step(action),strict=True)
            x = rng.uniform(-2,2,(40,6)).astype(np.float32)
            a,p = rng.integers(5,size=(2,40))
            np.testing.assert_array_equal(before.transition(x,a,p),after.transition(x,a,p),strict=True)
            np.testing.assert_array_equal(before.base_transition_only(x,a),after.base_transition_only(x,a),strict=True)
    old,new = (build_generalized_abc_suite(SEED,frozen_spec),abc_tasks(SEED,diagonal))
    for a,b in zip(old,new):
        np.testing.assert_array_equal(a["start"],b["start"],strict=True)
        assert {k:v for k,v in a.items() if k!="start"}=={k:v for k,v in b.items() if k!="start"}


def test_only_non_driver_cross_axis_term_changes():
    ref = CrossAxisDynamicsSpec(SEED,"E0")
    rng = np.random.default_rng(SEED)
    x = rng.uniform(-.8,.8,(75,6)).astype(np.float32)
    a,p = rng.integers(5,size=(2,75))
    original = CrossAxisDynamicsWorld("ABC",SEED,ref)
    for regime,strength in STRENGTHS.items():
        spec = CrossAxisDynamicsSpec(SEED,regime)
        assert spec.topology==ref.topology
        for key in set(vars(ref))-{"base_spec","regime","strength","offdiag"}:
            np.testing.assert_equal(getattr(ref,key),getattr(spec,key))
        assert np.count_nonzero(spec.offdiag)==(3 if strength else 0)
        assert not np.any(spec.offdiag[:,spec.axes[0]]) and not np.any(spec.offdiag[spec.axes[0]])
        assert not np.any(np.diag(spec.offdiag))
        st=spec.stability()
        assert st["driver_gain"]==st["full_radius"]==1.0 and st["non_driver_radius"]<.75
        world=CrossAxisDynamicsWorld("ABC",SEED,spec)
        induced=x @ spec.offdiag.T
        np.testing.assert_allclose(world.transition(x,a,p)-original.transition(x,a,p),induced,atol=4e-7)
        null=CrossAxisDynamicsWorld("ABC",SEED,spec,null_world=True)
        np.testing.assert_array_equal(null.transition(x,a,p),null.base_transition_only(x,a))


def test_paired_actions_and_reset_seed_and_roundtrip():
    s0=shared_stream(SEED,CrossAxisDynamicsSpec(SEED,"E0"),(("A",4),),"mechanism")
    s3=shared_stream(SEED,CrossAxisDynamicsSpec(SEED,"E3"),(("A",4),),"mechanism")
    restored=restore_stream(stream_record(s3))
    for a,b,c in zip(s0,s3,restored):
        assert a[:2]==b[:2]==c[:2]
        np.testing.assert_array_equal(a[2].actions,b[2].actions)
        np.testing.assert_array_equal(b[2].histories(),c[2].histories())
        np.testing.assert_array_equal(b[2].outcomes,c[2].outcomes)
        assert not np.any(a[2].actions[:-1]==a[2].actions[1:])


def test_fit_can_identify_hidden_sparse_edges():
    rng=np.random.default_rng(SEED)
    x=rng.uniform(-.8,.8,(640,6)).astype(np.float32)
    a=rng.integers(5,size=len(x))
    ep=np.repeat(np.arange(40),16)
    truth=np.zeros((6,6))
    truth[1,3]=.26
    truth[2,4]=-.21
    y=x*.45+x @ truth.T+.03*a[:,None]
    y[:,0]+=.2*np.sin(x[:,5]*6+a)
    matrix,chosen,_=estimate_coupling(x,a,y,ep,sparse=True)
    assert chosen[0]==5
    assert abs(matrix[1,3]-.26)<.02 and abs(matrix[2,4]+.21)<.02
    np.testing.assert_array_equal(np.diag(matrix),np.zeros(6))


def test_blind_instrumented_p4_preserves_diagonal_action_path():
    import torch
    from tools.v1010_common import fit_state,make_model,observe
    from tools.v1010_planning import plan_execute
    from track_b_v101.pre_action_planner import execute_policy_v108
    torch.set_num_threads(1)
    seed=2026112310100217
    spec=CrossAxisDynamicsSpec(seed,"E0")
    learner=make_model("B0",seed,0,spec)
    tracker,gate=fit_state(seed,learner)
    obs=shared_stream(seed,spec,(("old",12),("A",12),("B",12)),"planner-fixture")
    observe(learner,tracker,gate,obs,spec)
    task=next(t for t in abc_tasks(seed,spec) if t["eligible"])
    kwargs={k:task[k] for k in ("horizon","axis","goal","tolerance")}
    old=CrossAxisDynamicsWorld("ABC",task["reset_seed"],spec)
    new=CrossAxisDynamicsWorld("ABC",task["reset_seed"],spec)
    np.testing.assert_array_equal(old.reset(),new.reset())
    f=execute_policy_v108(learner,old,task["start"],tracker=tracker,**kwargs)
    r=plan_execute(learner,tracker,new.step,task["start"],**kwargs)
    assert f["actions"]==r["actions"]
    assert f["success"]==r["success"]
    assert abs(f["error"]-r["error"])<1e-6
    for a,b in zip(f["outcomes"],r["steps"],strict=True):
        np.testing.assert_array_equal(a,b["observed_after"])


def test_resumption_cache_checks_the_lock(tmp_path):
    import pytest
    from tools.v1010_experiment import get_cached
    path=tmp_path/"stage.json"
    calls=[]
    def first():
        calls.append(1)
        return {"answer":7}
    lock={"seed":5,"version":"test"}
    assert get_cached(path,lock,first)=={"answer":7}
    assert get_cached(path,lock,first)=={"answer":7}
    assert len(calls)==1
    with pytest.raises(ValueError,match="Stale cached"):
        get_cached(path,{"seed":6},first)
    assert len(calls)==1


def test_v2_bounds_union_and_preserves_diagonal():
    from tools.v1010_stable_world import StableCrossAxisSpec
    rng=np.random.default_rng(SEED)
    for seed in range(SEED,SEED+16):
        old=CrossAxisDynamicsSpec(seed,"E0")
        new=StableCrossAxisSpec(seed,"E0")
        assert new.directed_union_is_acyclic()
        np.testing.assert_array_equal(old.gamma,new.gamma,strict=True)
        assert old.relations==new.relations
        x=rng.uniform(-.8,.8,(24,6)).astype(np.float32)
        a,p=rng.integers(5,size=(2,24))
        np.testing.assert_array_equal(CrossAxisDynamicsWorld("ABC",seed,old).transition(x,a,p),
                                      CrossAxisDynamicsWorld("ABC",seed,new).transition(x,a,p))
        for code in STRENGTHS:
            spec=StableCrossAxisSpec(seed,code)
            assert spec.directed_union_is_acyclic() and new.topology==spec.topology
