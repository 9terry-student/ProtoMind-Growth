"""Synthetic chronology/carry assay controls, never made available to the native Core."""
import argparse
from copy import deepcopy
from pathlib import Path

from fkc046.run import blob
from fkc053.verify import equation,need
from .ancestry import trace_growth


def fixture():
    k=[f"({i},v0)==v0" for i in range(4)]
    old=[{"relations":{"4":{"events":[{"child":k[0],"lane":"expand","source":"structural_test"}]}},"calls":{},"audit":{}}]
    out=[]
    for i,t in enumerate((12,16,20,24)):
        parent=k[i];child=k[min(i+1,3)];has=i<3
        e=[{"key":child,"ordinal":1,"source":"fixture","evidence":{"parent_laws":[equation(parent)]}}] if has else []
        out.append({"relations":{str(t):{"events":[]}},"calls":{str(t):{"events":e,"raw":[child] if has else [],
                         "context":{"red":[equation(parent)],"bal":[]}}},
                     "audit":{str(t):{"cycle":{"carried_in_keys":[parent],"active_out_keys":[child],"dormant_out_keys":[]}}}})
    orig={"online_theory":{"active_red":[],"active_bal":[],"dormant_red":[],"dormant_bal":[]}}
    p={"boundary":8,"blocks":[12,16,20,24],"required_future_links":3}
    return out,old,orig,p,k


def controls():
    q,o,r,p,k=fixture()
    score=lambda u:trace_growth(u,r,[0,1,2,3],o,p)["persistent_deep_chains"]
    need(score(q)==1,"working three-transition path lost")
    t=deepcopy(q);t[-1]["audit"]["24"]["cycle"]["active_out_keys"]=[]
    need(score(t)==0,"a transient final law passed")
    t=deepcopy(q);t[1]["audit"]["16"]["cycle"]["carried_in_keys"]=[]
    need(score(t)==0,"merely an input should not simulate active memory")
    t=deepcopy(q);t[1]["relations"]["16"]["events"]=[{"child":k[2],"lane":"extract","source":"structural_test"}]
    need(score(t)==0,"preexisting same-review form counted as novel")
    return {"three_transition_persistent_control":"PASSED","transient_end_excluded":"PASSED",
            "unheld_parent_excluded":"PASSED","preexisting_rule_excluded":"PASSED","pure_assay_only":True}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("output",type=Path);p=a.parse_args()
    r=controls()
    with p.output.open("xb") as f:f.write(blob(r)+b"\n")
    print(r,flush=True)
