"""Positive and negative assay-only worlds. Never used as a training input."""
import json
from fkc053.verify import equation
from fkc053 import lambda_check as L
from fkc064.controls import block,k
from fkc065.controls import state
from .assay import certify_local,independent_key,universe
from .pairs import combine,exact_matching,possible

H='((2,v0),0)==(v0,0)'
A='(2,v0)==v0'
B='(2,(v0,0))==(v0,0)'
W='((2,v0),v1)==(v0,v1)'


def world(which=0,carried=True,known=False,broader=False,born_active=False):
    p={'boundary':8,'blocks':[12,16,20],'periods':20}
    def r(form):
        ids=(0,1,2) if which==0 else (2,0,1)
        def go(x):
            if type(x) is int:return ids[x]
            if x[0]=='V':return ['V',x[1]+which]
            return list(map(go,x))
        from fkc053.verify import kpair
        return kpair(list(map(go,equation(form))))
    anchor=r(A if which==0 else B);p1,p2=(r(H),r(W))
    old=[block(4,extracted=(anchor,)),block(8,extracted=tuple(q for q,t in ((p1,known),(p2,broader)) if t),active=(anchor,))]
    later=[block(12,born=((p1,(anchor,)),),active=(p1,) if born_active else (),carried=(anchor,) if carried else (),exposed=(anchor,)),
           block(16),block(20)]
    def snapshot():
        a=state([]);a['online_theory']['teids']=[0,1,3] if which==0 else [1,3,0]
        return a
    states={i:snapshot() for i in [8,12,16,20]}
    return old,later,states,p


def test_pair(w0=None,w1=None):
    z={1:w0 or world(),2:w1 or world(1)}
    data={s:universe(*w)[0]['candidate_rows'] for s,w in z.items()}
    pairs,wanted=possible(data); c={};o={}
    for s,w in z.items():c[s],o[s]=certify_local(*w,wanted[s])
    return combine(data,pairs,c,o),data


def run():
    positive,d=test_pair()
    c,=positive['all_lineage_pairs'][0]['certificates']; assert c['shared_direct_premise_count']==0
    assert positive['scope']['verified_convergent_proof_forms']==1 and positive['scope']['both_active_at_birth']==0
    assert c['native_births'][0]['key']!=c['native_births'][1]['key']
    assert len(d[1])==len(d[2])==1 and d[1].keys()==d[2].keys()
    assert test_pair(w1=world())[0]['scope']['overlap_without_two_distinct_actual_older_roles']==1
    assert test_pair(w1=world(1,carried=False))[0]['scope']['same_interpreted_expression_at_birth']==0
    assert test_pair(w1=world(1,known=True))[0]['scope']['same_interpreted_expression_at_birth']==0
    assert test_pair(w1=world(1,broader=True))[0]['scope']['aligned_overlap_excluded_by_earlier_single_law']==1
    assert exact_matching([(1,2),(1,3),(1,4)])==[[1,2]]
    assert exact_matching([(1,2),(1,3),(2,4)])==[[1,3],[2,4]]
    assert independent_key(k('(0,v0)==(1,v0)'),[L.K,L.S])!=independent_key(k('(0,v0)==(1,v0)'),[L.K,L.K])
    assert independent_key(k('(0,v0)==v0'),[L.K])!=independent_key(k('((0,v0),v1)==v0'),[L.K])
    return {'true_cross_vocabulary_distinct_old_native_proof_paths':'PASSED','shared_premise_nonconvergence_control':'PASSED',
            'unheld_parent_rejected':'PASSED','preknown_shape_rejected':'PASSED','prior_direct_schema_rejected':'PASSED',
            'hub_only_no_double_count':'PASSED','exact_nongreedy_matching':'PASSED','tool_relabeling_not_semantic_identity':'PASSED',
            'whole_law_not_normalized_for_alignment':'PASSED','activity_is_separate':'PASSED','synthetic_never_native_input':True}


if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
