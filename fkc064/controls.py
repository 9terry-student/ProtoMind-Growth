"""Positive and negative assay-only controls. No synthetic row reaches the native Core."""
from collections import Counter
import json
from fkc053 import lambda_check as L
from fkc053.verify import equation,kpair
from .algebra import match,independent_has,checked_application,alias_map,expression,foundational
from .assay import assess,select_pair


def k(x):
    return kpair(equation(x))


def block(t,extracted=(),born=(),active=(),carried=(),exposed=()):
    event=[]; native=[]
    for x in extracted:
        event.append(dict(child=x,lane="extract",source="assay_fixture",parents=[],typed={}))
    for i,(x,ps) in enumerate(born):
        event.append(dict(child=x,lane="expand",source="assay_fixture",parents=list(ps),typed={}))
        native.append(dict(key=x,source="assay_fixture",ordinal=i,evidence={"parent_laws":[equation(q) for q in ps]}))
    c={"context":{"red":[equation(q) for q in exposed],"bal":[]},"raw":[x for x,_ in born],"events":native}
    a={"carried_in_keys":list(carried),"expansion_input_keys":list(exposed),
       "active_out_keys":list(active),"dormant_out_keys":[]}
    return {"relations":{str(t):{"events":event}},"calls":{str(t):c},"audit":{str(t):{"cycle":a}}}


def run():
    i=("L",("B",0)); keys=["K","S","I"]; values=[L.K,L.S,i]
    a,b,g,e,y=map(k,("(2,0)==0","(2,1)==1","(2,v0)==v0","((2,v0),v0)==(v0,v0)","((2,v0),v1)==(v0,v1)"))
    initial={"online_theory":{n:[] for n in ("active_red","active_bal","dormant_red","dormant_bal")}}
    p={"boundary":8,"periods":20,"blocks":[12,16,20]}
    old=[block(4,extracted=(a,)),block(8,extracted=(b,))]
    def replay(carried=(g,),older=old):
        later=[block(12,born=((g,(a,b)),),active=(g,)),block(16,born=((e,(g,)),),active=(g,e),carried=carried,exposed=(g,)),block(20)]
        return assess(older,later,initial,keys,values,p)
    positive=replay()
    assert positive["scope"]["certified_fresh_consequences"]==1
    assert positive["witnesses"][0]["both_older_instances_actual_generalizer_parents"]
    assert not positive["witnesses"][0]["fresh_consequence_direct_instance"]
    assert replay(carried=())["scope"]["certified_fresh_consequences"]==0
    seen=replay(older=[old[0],block(8,extracted=(b,g))])
    assert seen["scope"]["certified_fresh_consequences"]==0
    older=replay(older=[old[0],block(8,extracted=(b,y))])
    assert older["scope"]["later_consequence_already_in_old_one_law_scope"]==1
    assert older["scope"]["certified_fresh_consequences"]==0

    aliases=alias_map(keys); term=lambda x:expression(x,aliases)
    workspace=[*foundational(values,aliases),*[{"key":z,"period":t,"lane":"extract"} for t,z in enumerate((a,b,g),start=4)]]
    c=Counter()
    pair,_=select_pair(term(g),workspace,c,term)
    assert pair is None and c["prior_common_schema_exclusions"]==1
    vv=("V",0); u=((2,vv),(vv,0)); q=((2,(1,0)),((1,1),0))
    assert match(u,q) is None and not independent_has(u,q)
    w=match(term(g),term(a))
    assert w is not None and checked_application(term(g),term(a),w)
    absent=foundational([i],[0])
    assert all(not r["named_primitive"] and not independent_has(r["term"],((0,vv),vv)) for r in absent)
    return {"positive_contextual_operative_generalization":"PASSED","unheld_parent_excluded":"PASSED",
            "previously_seen_generalizer_excluded":"PASSED","older_shared_schema_excluded":"PASSED",
            "older_direct_consequence_scope_excluded":"PASSED","repeated_variable_conflict_excluded":"PASSED",
            "absent_primitive_stays_outside_native_alphabet":"PASSED","synthetic_not_native_input":True}


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
