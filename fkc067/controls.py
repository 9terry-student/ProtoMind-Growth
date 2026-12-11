"""Theory-before-observation procedure tests; not training or experiment input."""
import json
from fkc053.verify import equation
from fkc064.controls import block
from fkc065.controls import A,B,C,state
from fkc066.controls import G,H,BROADER
from .assay import assess


def fixture(activated=True,carried=True,known=False,old_partial=None,future=None,subsumed=False):
    extra=[] if old_partial is None else [old_partial]
    prev=[*A,*B,*C,*extra]
    if future is None:
        future=[q for q in ([4,1,0],[5,1,1],[1,0,2]) if tuple(q[:2]) not in {tuple(x[:2]) for x in extra}]
    later=[*prev,*future]
    p={"boundary":16,"blocks":[20,24,28,32],"periods":32}
    at16=tuple(x for x,b in ((H,known),(BROADER,subsumed)) if b)
    history=[block(4),block(8,born=((G,()),),active=(G,)),block(12,active=(G,)),block(16,extracted=at16,active=(G,*at16))]
    traces=[block(20,born=((H,(G,)),),active=(G,H),carried=(G,) if carried else (),exposed=(G,)),
            block(24,active=(G,H) if activated else (G,)),block(28,active=(G,H)),block(32,active=(G,H))]
    origin=state(prev)
    l,r=equation(G)
    origin["online_theory"]["active_red"]=[{"lhs":l,"rhs":r}]
    snap={16:origin,20:state(prev),24:state(later),28:state(later),32:state(later)}
    return assess(history,traces,snap,p)


def run():
    positive=fixture()
    assert positive["scope"]["certified_theory_first_repeat_laws"]==1
    w=positive["certificates"][0]
    assert {x["argument"] for x in w["later_natural_groundings"]}=={0,1}
    assert w["checked_earlier_native_premise"]["exact_parent"]==G
    assert fixture(old_partial=[4,1,0])["scope"]["excluded_earlier_joint_ground_observations"]==1
    disagreement=fixture(old_partial=[4,1,1])
    assert disagreement["scope"]["excluded_earlier_joint_ground_observations"]==1
    a=disagreement["excluded_examples_with_prior_joint_case"][0]["earlier_joint_literal_receipt"]["results"]
    assert a[0]!=a[1] and disagreement["scope"]["certified_theory_first_repeat_laws"]==0
    only_one=fixture(future=[[4,1,0],[1,0,2]])
    assert only_one["scope"]["one_active_later_ground_pair"]==1 and only_one["scope"]["certified_theory_first_repeat_laws"]==0
    assert fixture(activated=False)["scope"]["certified_theory_first_repeat_laws"]==0
    assert fixture(carried=False)["scope"]["no_prior_actual_carried_proved_premise"]==1
    assert fixture(known=True)["scope"]["certified_theory_first_repeat_laws"]==0
    z=fixture(subsumed=True)
    assert z["scope"]["old_one_law_substitution_scope"]==1 and z["scope"]["certified_theory_first_repeat_laws"]==0
    return {"true_formula_before_any_joint_case_then_two_later_independent_raw_receipts":"PASSED",
            "previously_observed_ground_pair_rejected":"PASSED","previously_observed_raw_disagreement_still_rejected":"PASSED",
            "one_later_case_insufficient":"PASSED","inactive_at_later_observation_rejected":"PASSED",
            "no_actual_carried_prior_premise_rejected":"PASSED","preknown_formula_rejected":"PASSED",
            "earlier_one_law_schema_rejected":"PASSED","synthetic_never_native_input":True}


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
