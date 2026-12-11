"""Detached prospective positive/negative fixtures; no synthetic inputs to the learner."""
import json
from fkc053.verify import equation
from fkc064.controls import block,k
from .assay import assess
from .bank import from_boundary

G=k('(5,v0)==(v0,0)')
H=k('(6,v0)==(v0,1)')
A=[[7,4,0],[8,4,0],[7,5,1],[8,5,1],[3,0,0],[3,1,1],[3,3,3]]
F=[7,3,0]; T=[8,3,1]


def state(rows):
    # I, K K, K S, S I, S I (K K), S I (K S)
    d=[[0,0],[1,1],[1,0],[2,0],[0,0],[0,1],[1,3],[6,4],[6,5]]
    return {'id_key':[['tool',i] for i in range(len(d))],'id_pair':d,'actions':[0,1,3,4,5,7,8],
            'app_cache':rows,'online_theory':{'teids':[0,1,3,4,5,7,8],
            'active_red':[{'lhs':equation(x)[0],'rhs':equation(x)[1]} for x in (G,H)],
            'active_bal':[],'dormant_red':[],'dormant_bal':[]}}


def fixture(old=None,new=None,known=(G,H)):
    p={'boundary':4,'periods':16,'blocks':[8,12,16],'old_same_min':2,'forecast_cap_per_pair':12}
    o=state(A if old is None else old)
    prior=[block(4,extracted=known,active=(G,H))]
    later=[block(t,active=(G,H)) for t in p['blocks']]
    late=list(o['app_cache'])
    additions=[q for q in ([F,T] if new is None else new) if all(q[:2]!=r[:2] for r in late)]
    snaps={4:o,8:state(late+additions[:1]),12:state(late+additions),16:state(late+additions)}
    forecasts=from_boundary(o,prior,p)
    return forecasts,assess(p,prior,later,snaps,forecasts)


def run():
    r,z=fixture(); assert r['scope']['forecasts_sealed']==1 and z['scope']['certified_predicted_first_functional_distinctions']==1
    w=z['certificates'][0];assert w['actual_reveal_review']==12 and w['forecast']['anticipated_result_eids']==[0,1]
    assert w['forecast']['tool_pair_eids']==[7,8] and w['forecast']['argument']==3
    assert fixture(new=[F])[1]['scope']['only_one_forecast_root_seen']==1
    assert fixture(new=[])[1]['scope']['no_forecast_root_seen']==1
    assert fixture(known=(G,))[0]['scope']['forecasts_sealed']==0
    assert fixture(old=[x for x in A if x!=[3,1,1]])[0]['scope']['forecasts_sealed']==0
    assert fixture(old=[*A,[7,3,None]])[0]['scope']['forecasts_sealed']==0
    assert fixture(old=[*A,F,T])[0]['scope']['already_distinguished_by_earlier_joint_rows']>=1
    assert fixture(old=A[2:])[0]['scope']['forecasts_sealed']==0
    assert fixture(new=[F,[8,3,None]])[1]['scope']['forecast_root_native_unresolved']==1
    try:fixture(new=[F,[8,3,0]])
    except ValueError as e:assert 'recorded closed application' in str(e)
    else:raise AssertionError('incorrect recorded closed output was accepted')
    return {'correct_precommitted_new_difference':'PASSED','one_new_native_root_insufficient':'PASSED',
            'no_new_native_roots_insufficient':'PASSED','no_old_proof_rejected':'PASSED','missing_cached_rhs_not_inferred':'PASSED',
            'preexisting_attempt_excludes_argument':'PASSED','older_distinction_excludes_pair':'PASSED','minimum_old_support_guard':'PASSED',
            'native_failed_application_not_evidence':'PASSED','incorrect_closed_result_rejected':'PASSED','synthetic_never_native_input':True}


if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
