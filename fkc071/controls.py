"""Detached controls for independently transporting a known old distinction."""
import json
from fkc053.verify import equation
from fkc064.controls import block,k
from .assay import assess,verify_priors
from .bank import build

LAW=k('((0,v0),0)==(2,v0)'); ID=k('((2,v0),0)==(v0,0)')
R=[[3,3,3],[3,1,1]]; E=[[0,3,4],[0,1,5]]


def state(rows,size=4,key=LAW):
    d=[[0,0],[1,1],[1,0],[2,0],[0,3],[0,1]][:size]; l,r=equation(key)
    return {'id_key':[['fixture',i] for i in range(size)],'id_pair':d,'actions':[0,1,3],
            'app_cache':rows,'online_theory':{'teids':[0,1,3],'active_red':[{'lhs':l,'rhs':r}],
            'active_bal':[],'dormant_red':[],'dormant_bal':[]}}


def fixture(rows=None,new=None,proof=True,key=LAW):
    p={'boundary':4,'periods':12,'blocks':[8,12],'argument_cap':384,'decomposition_cap':32,'pairs_per_decomposition':4}
    initial=R if rows is None else rows;future=E if new is None else new
    o=state(initial,key=key); past=[block(4,extracted=(key,) if proof else (),active=(key,))]; after=[block(t,active=(key,)) for t in p['blocks']]
    snaps={4:o,8:state(initial+future[:1],5 if future else 4,key=key),12:state(initial+future,6 if len(future)>1 else 5 if future else 4,key=key)}
    bank=build(o,past,p);return bank,assess(p,past,after,snaps,bank)


def run():
    b,z=fixture();assert b['scope']['certified_pre_future_transports']==1 and z['scope']['verified_both_new_natural_E_roots']==1
    q,=z['natural_reveals'];assert q['reveal_review']==12 and q['certificate']['earlier_distinct_R_result_eids']==[1,3]
    assert fixture(new=[])[1]['scope']['independently_certified_pre_future_transports']==1
    assert fixture(new=[])[1]['scope']['no_future_missing_roots_seen']==1
    assert fixture(new=E[:1])[1]['scope']['only_one_future_missing_root_seen']==1
    assert fixture(rows=R[:1],new=[])[0]['scope']['certified_pre_future_transports']==0
    assert fixture(rows=[*R,[0,1,None]],new=[])[0]['scope']['certified_pre_future_transports']==0
    assert fixture(proof=False)[0]['scope']['certified_pre_future_transports']==0
    assert fixture(key=ID)[0]['scope']['identity_or_unchanged_context_exclusions']>=1
    try:fixture(new=[E[0],[0,1,4]])
    except ValueError as e:assert 'recorded closed application' in str(e)
    else:raise AssertionError('mismatching genuine row accepted')
    return {'pre_future_inequality_proof_and_later_two_natural_rows':'PASSED','proof_without_future_observation_kept_separate':'PASSED',
            'one_future_root_insufficient_for_observed_confirmation':'PASSED','both_older_R_receipts_required':'PASSED',
            'earlier_failed_E_root_excludes_novelty':'PASSED','old_native_proof_required':'PASSED','identity_transport_rejected':'PASSED',
            'wrong_independent_closed_outcome_rejected':'PASSED','synthetic_never_native_input':True}

if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
