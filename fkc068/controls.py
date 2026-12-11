"""Two-link no-ground-assumption controls, never passed to the Core."""
import json
from fkc053.verify import equation
from fkc064.controls import block,k
from fkc065.controls import A,state
from fkc066.controls import G,H,BROADER
from .assay import assess

J=k("(2,v0)==((0,v0),2)")


def fixture(first_carried=True,second_carried=True,retained=True,grounded_at=None,subsumed=False,anchors=True):
    p={"boundary":16,"blocks":[20,24,28,32],"periods":32}
    extra=(BROADER,) if subsumed else ()
    prior=[block(4),block(8,born=((G,()),),active=(G,)),block(12,active=(G,)),block(16,extracted=extra,active=(G,*extra))]
    traces=[block(20,born=((H,(G,)),),active=(G,H),carried=(G,) if first_carried else (),exposed=(G,)),
            block(24,born=((J,(H,)),),active=(H,J),carried=(H,) if second_carried else (),exposed=(H,)),
            block(28,active=(H,J) if retained else (H,)),block(32,active=(H,J))]
    a=A if grounded_at=="G20" else []
    b=a if grounded_at not in ("H24","J24") else [*A[:2],[4,1,0] if grounded_at=="H24" else [4,3,0]]
    start=state([])
    l,r=equation(G)
    start["online_theory"]["active_red"]=[{"lhs":l,"rhs":r}]
    snaps={16:start,20:state(a),24:state(b),28:state(b),32:state(b)}
    bank={"anchors":[{"law":{"key":G,"period":8,"lane":"expand","source":"assay_fixture"}}] if anchors else []}
    return assess(prior,traces,snaps,p,bank)


def run():
    positive=fixture()
    assert positive["scope"]["certified_two_link_unexperienced_theory_cascades"]==1
    q=positive["certificates"][0]
    assert [q["root"]["law"]["key"],q["middle"]["key"],q["terminal"]["key"]]==[G,H,J]
    assert fixture(first_carried=False)["scope"]["certified_two_link_unexperienced_theory_cascades"]==0
    assert fixture(second_carried=False)["scope"]["certified_two_link_unexperienced_theory_cascades"]==0
    assert fixture(retained=False)["scope"]["certified_two_link_unexperienced_theory_cascades"]==0
    assert fixture(grounded_at="G20")["scope"]["older_root_experienced_by_first_link_birth"]==1
    assert fixture(grounded_at="H24")["scope"]["prior_link_empirically_grounded_before_second_link"]==1
    assert fixture(grounded_at="J24")["scope"]["child_already_jointly_grounded_at_its_birth"]==1
    assert fixture(subsumed=True)["scope"]["old_one_law_substitution_excluded_child"]==1
    assert fixture(anchors=False)["scope"]["certified_two_link_unexperienced_theory_cascades"]==0
    return {"two_direct_ungrounded_links_retained":"PASSED","unheld_first_premise_rejected":"PASSED",
            "unheld_second_premise_rejected":"PASSED","terminal_activity_gap_rejected":"PASSED",
            "original_theory_grounded_before_first_link_rejected":"PASSED","middle_grounded_before_second_link_rejected":"PASSED",
            "terminal_theory_grounded_at_birth_rejected":"PASSED","older_direct_one_law_substitution_rejected":"PASSED",
            "no_reference_anchor_rejected":"PASSED","synthetic_never_native_input":True}


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
