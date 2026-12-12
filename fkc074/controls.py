"""Analytic adversarial fixtures and direct full-trace agreement on disjoint pilots."""
import argparse
from hashlib import sha256
from pathlib import Path

from fkc047.observe import digest
from fkc053.verify import need,equation
from fkc057.transfer import meaning
from fkc058.run import write
from fkc064.algebra import expression,alias_map
from fkc073.ancestry_input import bind_archive_history,project
from .assay import continuous,eligible,joined,instance,independent_fresh,critical_window
from .source import ROOT,histories
from .run import plan_for


def failure(f):
    try:f()
    except ValueError:return True
    return False


def synthetic():
    keys=["a","b","a","c","d"];aliases=alias_map(keys)
    terms=lambda k:expression(k,aliases)
    tag=lambda k:meaning(k,keys)
    a="((0,v0),v0)==v0";b="(1,v0)==v0";child="((2,1),1)==1";other="1==((0,1),1)"
    row={"ordinal":1,"status":"PROVED","round":1,"key":child,
         "lhs":equation(child)[0],"rhs":equation(child)[1],"source":"crit_pair",
         "evidence":{"parent_laws":[equation(a),equation(b)]}}
    ev={"lane":"expand","child":child,"source":"crit_pair","parents":[a,b]}
    ctx={a:["red",0],b:["bal",0]}
    slots=joined(ev,row,1,ctx);role=slots[0]
    h={"terminal_pool":"active"};ok={"carried":True,"constructor":True}
    cp={"context":{"red":[equation(b)],"bal":[]},"events":[{"key":other},{"key":child}]}
    trace={"relations":{"4":{"events":[ev]}},"calls":{"4":cp},"audit":{"4":{"cycle":{"carried_in_keys":[b]}}}}
    def fresh(n=1,past=(),tr=trace):
        return independent_fresh(tag(child),set(past),[tr],4,n,tag)
    ext={**trace,"relations":{"4":{"events":[{**ev,"child":other,"lane":"extract"},ev]}}}
    in_ctx={**trace,"calls":{"4":{**cp,"context":{"red":[equation(other)],"bal":[]}}}}
    p=("expand",role,True,True,True,True,[])
    U=lambda i,v:eligible(*(p[:i]+(v,)+p[i+1:]))
    reverse=instance(terms(a),terms(other))
    fixture_h="((0,1),v0)==1"; fixture_v="(3,((0,v0),v1))==(v0,(3,v1))"
    ctx0={fixture_h:["red",0],fixture_v:["red",1]}
    test=critical_window(fixture_h,ctx0,{fixture_h},[5,6,7,8,9],{},tag)
    blank=critical_window(fixture_h,ctx0,set(ctx0),[5,6,7,8,9],{},tag)
    checks={
        "ordered_expansion_receipt":role=={"role":0,"key":a,"actual_context":["red",0]} and slots[1]["role"]==1,
        "swapped_parent_rejected":failure(lambda:joined({**ev,"parents":[b,a]},row,1,ctx)),
        "shifted_constructor_ordinal_rejected":failure(lambda:joined(ev,row,2,ctx)),
        "nonproof_status_rejected":failure(lambda:joined(ev,{**row,"status":"REFUTED"},1,ctx)),
        "prior_active_and_carry":continuous(h,[{"pool":"active"}],ok),
        "hidden_carry_gap_rejected":not continuous(h,[{"pool":"dormant"},{"pool":"active"}],ok),
        "prior_storage_not_active":not continuous({"terminal_pool":"neither"},[],ok),
        "absent_in_exact_input":not continuous(h,[],{**ok,"constructor":False}),
        "first_when_no_prior":fresh(),
        "earlier_formula_alias_rejected":not fresh(past=[tag(other)]),
        "same_review_expansion_predecessor_rejected":not fresh(n=2),
        "same_review_extraction_predecessor_rejected":not fresh(tr=ext),
        "same_review_input_predecessor_rejected":not fresh(tr=in_ctx),
        "joint_matching_alias_symmetric":reverse is not None and reverse["swapped_equality"] and instance(terms(a),terms(child)) is not None,
        "shared_variable_must_agree":instance(terms(a),terms("((2,1),1)==3")) is None,
        "open_target_joint_substitution":instance(terms(a),terms("((0,(v1,3)),(v1,3))==(v1,3)")) is not None,
        "positive_logical_control":eligible(*p),
        "all_gate_exclusions":not any(U(i,v) for i,v in enumerate(("revision",{**role,"actual_context":None},False,False,False,None,[a]))),
        "critical_pair_has_fresh_partner":test["size_and_delta_partner_keys"]==1 and test["ordered_unifying_paths"]>0,
        "processed_pairs_excluded":blank["size_and_delta_partner_keys"]==0 and blank["ordered_unifying_paths"]==0,
    }
    need(all(checks.values()),"failed mathematical controls: "+str([k for k,v in checks.items() if not v]))
    return checks


def previous_control_hash():
    return sha256((ROOT.parent/"fkc072/results/pilot_observer_controls.json").read_bytes()).hexdigest()


def compare(p,s):
    full=[project(x) for x in histories(p,s)]
    slim=bind_archive_history(histories)(p,s)
    need(full==slim,"archive projection mismatches original inputs")
    return {"seed":s,"native_historical_blocks":len(full),"exact_projection_digest":digest(full)}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("out",type=Path);n=a.parse_args()
    p=plan_for("pilot");checks=synthetic();cert=[]
    print("passed mathematical controls",len(checks),flush=True)
    for s in p["seeds"]:
        row=compare(p,s);cert.append(row);print("exact direct pilot handoff",row,flush=True)
    write(n.out,{"status":"PASSED","synthetic":checks,"paired_exact_history_projection":cert,
                 "reused_exact_observer_on_off_control_sha256":previous_control_hash()})
