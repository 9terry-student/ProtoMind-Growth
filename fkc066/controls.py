"""Synthetic receipt tests for grounded inheritance, never a caller of the native learner."""
import json
from fkc053.verify import equation
from fkc064.controls import block,k
from fkc065.controls import A,B,C,G,state,fixture as earlier_fixture
from .assay import assess

H=k("(2,v0)==((0,v0),1)")
BROADER=k("(2,v0)==((0,v0),v1)")
PRE=[*A,*B,*C,[4,1,0],[5,1,1]]
POST=[[2,3,3],[6,1,3]]


def fixture(carried=True,anchors=True,already=False,broader=False,early_ground=False,reveal_active=True):
    p={"boundary":16,"blocks":[20,24,28,32],"periods":32}
    old_new=tuple(x for x,b in ((H,already),(BROADER,broader)) if b)
    old=[block(4),block(8,born=((G,()),),active=(G,)),block(12,active=(G,)),block(16,extracted=old_new,active=(G,*old_new))]
    traces=[block(20,born=((H,(G,)),),active=(H,G),carried=(G,) if carried else (),exposed=(G,)),
            block(24,active=(H,G) if reveal_active else (G,)),block(28,active=(H,G)),block(32,active=(H,G))]
    def s(a):
        q=state(a)
        l,r=equation(G)
        q["online_theory"]["active_red"]=[{"lhs":l,"rhs":r}]
        return q
    initial=s(PRE)
    at_birth=s([*PRE,*POST] if early_ground else PRE)
    at_end=s([*PRE,*POST])
    snapshots={16:initial,20:at_birth,24:at_end,28:at_end,32:at_end}
    bank=earlier_fixture()["certificates"] if anchors else []
    return assess(old,traces,snapshots,p,bank)


def run():
    r=fixture()
    assert r["scope"]["certified_grounded_reinvestment_children"]==1
    q=r["certificates"][0]
    assert q["new_grounded_child"]["new_future_grounding"]["reveal_period"]==24
    assert q["actual_inherited_anchors"][0]["actual_ordered_parent_key"]==G
    assert fixture(carried=False)["scope"]["certified_grounded_reinvestment_children"]==0
    assert fixture(anchors=False)["scope"]["certified_grounded_reinvestment_children"]==0
    assert fixture(already=True)["scope"]["certified_grounded_reinvestment_children"]==0
    known=fixture(broader=True)
    assert known["scope"]["certified_grounded_reinvestment_children"]==0
    assert known["scope"]["anchored_child_already_in_old_one_law_scope"]==1
    assert fixture(early_ground=True)["scope"]["certified_grounded_reinvestment_children"]==0
    assert fixture(reveal_active=False)["scope"]["certified_grounded_reinvestment_children"]==0
    return {"prior_grounded_actual_parent_new_grounded_child":"PASSED","unheld_anchor_rejected":"PASSED",
            "uncertified_anchor_rejected":"PASSED","preexisting_child_rejected":"PASSED",
            "older_direct_schema_rejected":"PASSED","already_observed_grounding_rejected":"PASSED",
            "inactive_at_ground_reveal_rejected":"PASSED","synthetic_never_native_input":True}


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
