"""Assay-negative controls and exact sham/withdrawal checks; no learner targets."""
import argparse
from copy import deepcopy
from pathlib import Path

from fkc046.run import blob
from fkc053.verify import need
from fkc055.source import extend
from fkc056.counterfactual import row_key
from fkc057.transfer import meaning
from .intervene import dictionary,install,withdraw
from .run import plan_for,prepare
from .verify import audit_install,audit_withdraw,cold_score


def controls():
    p=plan_for("pilot");anchor,m=prepare(p,p["seeds"][0]);cp=extend(anchor,p)
    donors=dictionary(m["pairs"],"donor")
    before=install(cp,donors);audit_install(cp,before,donors)
    after,rec=withdraw(before,donors);audit_withdraw(before,after,donors,rec)
    need(after["final_checkpoint"]==cp["final_checkpoint"] and after["side_checkpoint"]==cp["side_checkpoint"],
         "a pulse with no passage of time leaves direct state")
    audit_install(cp,cp,{})
    audit_withdraw(cp,cp,{},{"removed_held":[],"removed_executable":[]})
    old=(cp["final_checkpoint"]["online_theory"]["active_red"]+cp["final_checkpoint"]["online_theory"]["active_bal"])[0]
    try:
        install(cp,{row_key(old):old})
    except ValueError as e:
        need("already retained" in str(e),"wrong duplicate guard")
    else:
        raise ValueError("duplicate direct knowledge accepted")
    corrupt={**after,"final_checkpoint":{**after["final_checkpoint"],"rng_state":[]}}
    try:
        audit_withdraw(before,corrupt,donors,rec)
    except ValueError as e:
        need("external state" in str(e),"wrong unrelated state guard")
    else:
        raise ValueError("audit ignored unrelated state change")

    # These human-written graph shapes test only the external assessor, not the learner.
    ks=list(range(7));s,a,b,x=[f"{v}=={v+1}" for v in [0,1,2,4]]
    sf,af,bf,xf=[meaning(z,ks) for z in (s,a,b,x)]
    def view(active=(),inputs=(),all_forms=(),new=None):
        return {"active":set(active),"actual_input":set(inputs),"new":new or {},
                "all_forms":set(all_forms)|set(active)|set(inputs)|(set(new) if new else set())}
    def witness(child,parent,form,held=True):
        return {"child":child,"source":"synthetic_test","ordinal":1,"ordered_parents":[parent],
                "all_parent_forms":[form],"held_at_birth":held}
    views=[view([af], [sf], new={af:witness(a,s,sf)}),
           view([af,bf],[af],new={bf:witness(b,a,af)}),
           view([af,bf],[af,bf])]
    empty=[[view(),view(),view()],[view(),view(),view()]]
    def score(v,also=empty):
        return len(cold_score(v,ks,{af},p,{s:None},also)["chains"])
    need(score(views)==1,"positive structural control lost")
    bad=deepcopy(views);bad[1]["all_forms"].add(sf)
    need(score(bad)==0,"direct supply reappearance accepted")
    bad=deepcopy(views);bad[1]["new"][bf]=witness(b,x,xf)
    need(score(bad)==0,"wrong direct parent accepted")
    bad=deepcopy(views);bad[-1]["active"].remove(bf)
    need(score(bad)==0,"discarded endpoint accepted")
    bad=deepcopy(empty);bad[-1][-1]["all_forms"].add(bf)
    need(score(views,bad)==0,"competing late access accepted as exclusive")
    bad=deepcopy(views);bad[1]["actual_input"].clear()
    need(score(bad)==0,"unheld later parent accepted")
    return {"initial_matched_pairs":len(m["pairs"]),"exact_no_elapsed_time_reversal":"PASSED",
            "empty_sham":"PASSED","preexisting_premise_rejected":True,"unrelated_state_edit_rejected":True,
            "structural_positive":True,"structural_negative":["reacquired","unrelated parent","discarded","other arm","unavailable premise"]}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("output",type=Path);p=a.parse_args()
    o=controls()
    with p.output.open("xb") as f:f.write(blob(o)+b"\n")
    print(o,flush=True)
