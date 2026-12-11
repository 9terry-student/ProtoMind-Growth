"""Controls for observation-only causality. Never call the learner from this module."""
import json
from fkc064.controls import block,k
from .assay import assess


G=k("(2,v0)==((0,v0),0)")
A=[[3,0,0],[0,0,4],[4,0,0]]
B=[[3,1,1],[0,1,5],[5,0,1]]
C=[[3,3,3],[0,3,6],[6,0,3]]


def state(rows):
    return {"id_key":[["term",i] for i in range(7)],
            "id_pair":[[0,0],[1,1],[1,0],[2,0],[0,0],[0,1],[0,3]],
            "online_theory":{**{n:[] for n in ("active_red","active_bal","dormant_red","dormant_bal")},"teids":[0,1,3]},
            "app_cache":rows}


def fixture(old=None,birth=None,future=None,alive=True):
    old=[*A,*B] if old is None else old
    birth=old if birth is None else birth
    future=[*birth,*C] if future is None else future
    p={"boundary":4,"blocks":[8,12,16],"periods":16}
    traces=[block(8,born=((G,()),),active=(G,)),block(12,active=(G,) if alive else ()),block(16)]
    snapshots={4:state(old),8:state(birth),12:state(future),16:state(future)}
    return assess([block(4)],traces,snapshots,p)


def controls():
    r=fixture()
    assert r["scope"]["certified_grounded_anticipation_schemas"]==1
    w=r["certificates"][0]
    assert [x["argument"] for x in w["older_groundings"]]==[0,1]
    assert w["new_future_grounding"]["argument"]==3 and w["new_future_grounding"]["reveal_period"]==12
    assert fixture(old=A)["scope"]["certified_grounded_anticipation_schemas"]==0
    assert fixture(birth=[*A,*B,*C],future=[*A,*B,*C])["scope"]["certified_grounded_anticipation_schemas"]==0
    missed=fixture(alive=False)
    assert missed["scope"]["certified_grounded_anticipation_schemas"]==0 and missed["scope"]["new_joint_groundings_when_schema_inactive"]==1
    lost=fixture(future=[*A,*B,*C[:2],[6,0,None]])
    assert lost["scope"]["certified_grounded_anticipation_schemas"]==0
    mismatch=fixture(future=[*A,*B,[3,3,1],[0,3,6],[6,0,1]])
    assert mismatch["scope"]["certified_grounded_anticipation_schemas"]==0 and mismatch["scope"]["independent_semantic_disagreements"]==1
    try:
        fixture(old=[*A,*B],future=[[3,0,1],*A[1:],*B,*C])
    except ValueError as e:
        assert "exact chronological prefix" in str(e)
    else:
        raise AssertionError("changed native receipt was accepted")
    return {"earlier_two_actual_groundings_future_actual_new_pair":"PASSED","single_older_grounding_rejected":"PASSED",
            "jointly_observed_before_law_rejected":"PASSED","inactive_at_reveal_rejected":"PASSED",
            "missing_receipt_never_completed_by_mathematics":"PASSED","wrong_native_result_rejected":"PASSED",
            "tampered_prefix_rejected":"PASSED","synthetic_not_delivered_to_learner":True}


if __name__=="__main__":
    print(json.dumps(controls(),sort_keys=True))
