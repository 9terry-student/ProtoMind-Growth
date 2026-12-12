"""Independent mathematical shape/eligibility fixtures and exact ancestry projection control."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from .ancestry_input import before,project
from .assay import shaped,score,key_for,form
from .run import plan_for
from .source import ROOT,histories


def synthetic():
    d="((0,v0),v0)==v0"
    g1="((0,1),1)==1";g2="((0,2),2)==2"
    a="((0,1),2)==1"
    l1="((0,1),3)==(3,0)";l2="((0,2),3)==(3,0)"
    q="((0,v0),3)==(3,0)"
    cases={
      "shared_exact_all_occurrence_replacement":shaped("shared_abs",(g1,),d),
      "shared_wrong_partial_replacement":not shaped("shared_abs",(g1,),"((0,v0),1)==v0"),
      "erase_exact_single_leaf":shaped("erase_abs",(a,),"((0,1),v0)==1"),
      "erase_reject_changed_result":not shaped("erase_abs",(a,),"((0,1),v0)==2"),
      "ordered_lgg_geometry":shaped("plotkin_lgg",(l1,l2),q),
      "lgg_same_ground_not_pair":not shaped("plotkin_lgg",(l1,l1),q),
    }
    th=plan_for("pilot")["native_support_thresholds"]
    roles=[["shared_abs",[g1]],["shared_abs",[g2]]]
    e={"source":"shared_abs","child":d,"typed":{"support":2,"generator":roles[0],"threshold_roles":roles}}
    ground={g2:{"ground_birth_review":4,"actual_origin_feedback":{"app_period":2}}}
    x=score(e,{g1,g2},ground,8,th,Counter())
    cases.update(exact_group_marginality=x["group_marginal"] and x["after_omitting_attributed_exact_roles"]==1,
                 qualifying_deferred_support=x["has_at_least_one_older_feedback_ground"],
                 generator_distinct_from_support=not x["feedback_role_at_generator_index"],
                 no_attribution_when_ground_not_available=score(e,{g1,g2},{},8,th,Counter()) is None)
    try:score(e,{g1},ground,8,th,Counter())
    except ValueError:cases["fake_native_ground_rejected"]=True
    else:cases["fake_native_ground_rejected"]=False
    wrong={**e,"typed":{**e["typed"],"support":3}}
    try:score(wrong,{g1,g2},ground,8,th,Counter())
    except ValueError:cases["fake_native_support_count_rejected"]=True
    else:cases["fake_native_support_count_rejected"]=False
    need(all(cases.values()),"detached mathematical fixture rejection mismatch")
    return cases


def compare(s,p):
    lit=[project(x) for x in histories(p,s)]; slim=before(p,s)
    need(lit==slim,"projected prior input differs from the exact full archive's used fields")
    return {"seed":s,"native_historical_blocks":len(lit),"exact_projection_digest":digest(lit)}


def previous_control_hash():
    f=ROOT.parent/"fkc072/results/pilot_observer_controls.json"
    return sha256(f.read_bytes()).hexdigest()


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("output",type=Path);x=a.parse_args()
    p=plan_for("pilot"); z=synthetic();r=[]
    for s in p["seeds"]:
        v=compare(s,p);r.append(v);print("exact archive projection",v,flush=True)
    need(not x.output.exists(),"do not overwrite verified mathematical controls")
    out={"status":"PASSED","reused_exact_observer_on_off_control_sha256":previous_control_hash(),
         "synthetic":z,"paired_exact_history_projection":r}
    write(x.output,out); print(out,flush=True)
