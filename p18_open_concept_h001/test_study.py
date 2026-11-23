import inspect
import numpy as np
import torch
import pytest
import core
from evaluator import PrivateWorld
from core import ConceptLedger,SharedRepresentation,IndependentPredictor,parameters,propose_question


def test_prior_not_disguised():
    assert 'from evaluator' not in inspect.getsource(core)
    assert parameters(SharedRepresentation())==125
    assert parameters(IndependentPredictor())==122


def test_questions_reproducible_and_hidden_outcome_not_used():
    torch.manual_seed(0)
    s=SharedRepresentation(); i=IndependentPredictor()
    q=propose_question(np.array([0.1,0.2,0.3]),s,i,[10,10])
    assert q['trigger']=='RIVAL_PREDICTION_DISAGREEMENT'
    assert q['action'] in (0,1)
    assert q['provenance']=='PROTOMIND_CORE_GENERATED'
    assert 'y' not in q and 'truth' not in q


def test_ledger_holds_only_affected_dependents():
    g=ConceptLedger.empty()
    g.publish('z')
    g.publish('upper',depends_on=['z'])
    g.publish('unrelated')
    g.publish('z',evidence={'counterexample':True})
    assert g.records['upper']['status']=='HOLD'
    assert g.usable('unrelated')
    assert g.records['z']['revision']==2
    assert len(g.snapshots)==1
    assert not g.usable('upper')


def test_evaluator_rotated_observations_and_heldout_are_finite():
    w=PrivateWorld(2,'ROTATED_SHARED')
    x=w.observation(5)
    assert x.shape==(5,3)
    assert np.isfinite(w.expected(x,1)).all()


def test_no_external_execution_authority():
    assert not hasattr(core,'AtomicProvider')
