import inspect
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import core
import question_policy
from core import begin
from evaluator import PrivateWorld
from question_policy import choose_probe
from study_h002 import episode, POLICIES, REGIMES


def _models():
    torch.manual_seed(0)
    xs=np.zeros(48).reshape(16,3)
    rows=[{'x':x.tolist(),'action':i%2,'y':float(i%2)} for i,x in enumerate(xs)]
    return begin(0,rows,steps=5)


def test_question_policy_has_no_evaluator_secret_access():
    assert 'from evaluator' not in inspect.getsource(core)
    assert 'from evaluator' not in inspect.getsource(question_policy)
    assert 'PrivateWorld' not in inspect.getsource(question_policy)


def test_pool_selection_and_random_control():
    torch.set_num_threads(1)
    lhs,rhs=_models()
    pool=np.random.default_rng(5).normal(size=(10,3))
    for policy in POLICIES:
        q=choose_probe(pool,[2,5,9],lhs,rhs,[3,4],policy,np.random.default_rng(9))
        assert q['index'] in [2,5,9]
        assert q['action'] in [0,1]
        assert q['origin']==('RANDOM_CONTROL' if policy=='RANDOM' else 'PROTOMIND_CORE_GENERATED')


def test_unknown_policy_rejected():
    lhs,rhs=_models()
    with pytest.raises(ValueError):
        choose_probe(np.zeros((2,3)),[0],lhs,rhs,[2,2],'ORACLE',np.random.default_rng(5))


def test_candidate_pool_order_is_deterministic():
    w1=PrivateWorld(11,'ROTATED_SHARED')
    w2=PrivateWorld(11,'ROTATED_SHARED')
    for _ in range(3):
        assert np.array_equal(w1.observation(30),w2.observation(30))


def test_scientific_state_and_locked_predictions(tmp_path):
    torch.set_num_threads(1)
    r=episode(17,'UNRELATED_NEGATIVE','RIVAL_ACTIVE',tmp_path,steps=6,rounds=2,probes_per_round=2,pool_size=5)
    assert r['training_actions']==52
    assert r['validation_actions']==48
    assert r['prospective_test_pairs']==256
    assert r['gradient_steps']==6*2*3
    locks=list(tmp_path.glob('*.prediction_lock.json'))
    assert len(locks)==1
    locked=json.loads(locks[0].read_text())
    assert 'unseen_evaluator_truth' not in locked
    assert len(locked['test_observations'])==128
    assert len(locked['predicted_shared'])==128


def test_all_three_regimes_available():
    assert REGIMES==('SHARED','ROTATED_SHARED','UNRELATED_NEGATIVE')


def test_prediction_lock_is_written_before_evaluator_sees_test_truth(tmp_path, monkeypatch):
    import study_h002
    original=study_h002.evaluate_predictions
    calls=[]
    def guarded(world, test_x, predictions):
        matches=list(tmp_path.glob('*.prediction_lock.json'))
        assert len(matches)==1
        lock=json.loads(matches[0].read_text())
        assert len(lock['test_observations'])==128
        calls.append(True)
        return original(world,test_x,predictions)
    monkeypatch.setattr(study_h002,'evaluate_predictions',guarded)
    torch.set_num_threads(1)
    episode(13,'SHARED','ACTION_ONLY',tmp_path,steps=5,rounds=1,probes_per_round=2,pool_size=5)
    assert len(calls)==2


def test_same_seed_same_prediction_commitment(tmp_path):
    torch.set_num_threads(1)
    x=episode(12,'SHARED','RIVAL_ACTIVE',tmp_path/'run1',steps=5,rounds=1,probes_per_round=2,pool_size=5)
    y=episode(12,'SHARED','RIVAL_ACTIVE',tmp_path/'run2',steps=5,rounds=1,probes_per_round=2,pool_size=5)
    assert x['prediction_lock_sha256']==y['prediction_lock_sha256']
    assert x['heldout_mse']==y['heldout_mse']
