"""Independent chronology, wrong-result and genuine closed-refutation assay controls."""
import argparse
from pathlib import Path

from fkc046.run import blob
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc059.verify import VAR,fill,lives,norm,test
from .construct import next_outer


def controls():
    # Abstract cache bookkeeping, totally separate from learner inputs.
    old={"app_cache":[[1,7,9],[3,6,4]]}
    new={"app_cache":[[1,7,9],[3,6,4],[0,9,11],[2,13,9],[0,9,12],[3,8,17],[2,8,None]]}
    a=list(next_outer(old,new,[0,1,2],{"fresh_outer_limit":4,"inner_head_limit":2}))
    need(a[0][0]["ordinal"]==2 and [z["ordinal"] for z in a[0][1]]==[0]
         and a[2][0]["ordinal"]==4 and [z["ordinal"] for z in a[2][1]]==[0,3]
         and all(x[0]["row"][2] is not None for x in a),"newly imagined inner or unsuccessful row incorrectly accepted")
    I=("L",("B",0));K=L.K
    f=("L",("A",("B",0),K))
    g=("L",("L",("A",("A",("B",0),("A",("B",1),("B",1))),I)))
    vals=(I,K,f,g)
    old_point=I
    x=VAR;R=[[x,0],[x,1]];h=[2,[3,x]]
    new_scope=norm(h,vals)
    need(lives(new_scope) and new_scope not in {norm([i,x],vals) for i in range(len(vals))},
         "fixture did not produce a genuinely different open action")
    need(norm(fill([h],0)[0],vals)==old_point
         and test(fill(R,0),vals)[0]=="REFUTED"
         and test(fill(fill(R,h),0),vals)[0]=="REFUTED","genuine shared closed witness failed")
    need(norm([1,0],vals)!=old_point and test(fill(R,[1,0]),vals)[0]=="PROVED",
         "distinct closed point would give the wrong transferred refutation")
    return {"future_inner_excluded":"PASSED","unwitnessed_row_excluded":"PASSED",
            "genuine_closed_counterexample_transports":"PASSED","wrong_closed_point_rejected":"PASSED",
            "identity_and_one_step_excluded":"PASSED","synthetic_assessor_only":True}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("output",type=Path);p=a.parse_args()
    r=controls()
    with p.output.open("xb") as f:f.write(blob(r)+b"\n")
    print(r,flush=True)
