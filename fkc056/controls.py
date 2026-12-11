"""Negative tests on a known pilot constructor edge, plus proof-route distinctions."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from fkc046.run import blob
from fkc047.run import load
from fkc053.verify import need
from .counterfactual import check_full,outcome,show,without
from .run import plan_for


def controls(root,report,plan):
    checked={}
    def reject(name,fn,text):
        try: fn()
        except ValueError as ex:need(text in str(ex),"wrong cause for rejection: "+str(ex))
        else: raise ValueError("unrejected fabricated result: "+name)
        checked[name]="REJECTED"
    v=next((x for x in report["lineages"] if x["cases"]),None)
    need(v is not None,"no pilot counterfactual case")
    c=v["cases"][0];s=v["seed"];p=c["period"]
    end=next(x for x in plan["blocks"] if p<=x)
    t=load(root/str(s)/f"shared-P{end:02d}.trace.json.gz")
    obs=t["constructor_inputs_exact"][str(p)]
    ref=t["calls"][str(p)]
    z=deepcopy(obs);z["tools"]=z["tools"][1:]
    reject("tool_window_changed",lambda:show(z,ref),"verified recorded exposure")
    reject("withdraw_nonexistent_target",lambda:without(obs,"v999==v17"),"exactly one")
    z=deepcopy(ref);z["events"].reverse()
    reject("baseline_chronology_forged",lambda:check_full(ref,z),"exact native constructor")
    z=deepcopy(ref);z["events"].remove(next(x for x in z["events"] if x["key"]==c["child"]))
    need(outcome(z,c["old"][0],c["child"],c["original_parent_roles"])["status"]=="ABSENT_IN_BOUND",
         "absent child called a proof")
    # The untouched receipt retains exactly the same ordered direct law roles;
    # nonparticipant removal must not be misreported as an alternate route.
    q=outcome(ref,"v999==v17",c["child"],c["original_parent_roles"])
    need(q["status"]=="RETURNED_WITH_SAME_DIRECT_PARENTS" and q["same_direct_parents"],"mislabeled unchanged roles")
    checked["absence_and_same_roles_distinguished"]="PASSED"
    return checked


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("assessment",type=Path)
    p.add_argument("output",type=Path);a=p.parse_args()
    z=controls(a.folder,json.loads(a.assessment.read_bytes()),plan_for("pilot"))
    with a.output.open("xb") as f:f.write(blob(z)+b"\n")
    print(z,flush=True)
