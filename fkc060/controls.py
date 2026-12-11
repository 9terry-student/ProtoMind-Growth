"""Counterexamples for false graph dependency and fake fresh contexts only."""
import argparse
from pathlib import Path

from fkc046.run import blob
from fkc053.verify import need
from .construct import edges,fresh_contexts,joins,reach
from .verify import expected_pairs,fixedpoint,context_reference


def controls():
    x=("V",0);a=(0,x);b=(1,x);m=x;c=(2,x)
    g={"old-left":{"eq":(a,m)},"old-right":{"eq":(b,m)},"irrelevant":{"eq":(b,c)}}
    see=edges(g);ex={k:z["eq"] for k,z in g.items()}
    need(reach(see,a,b) and fixedpoint(ex,a,b),"lost true two-edge path")
    need(all(not reach(see,a,b,(k,)) and not fixedpoint(ex,a,b,{k}) for k in ("old-left","old-right")),
         "counterfactual withdrawal should break the path")
    need(reach(see,a,b,("irrelevant",)) and fixedpoint(ex,a,b,{"irrelevant"}),"matched third-edge control broken")
    need(len(joins(g))==len(expected_pairs(ex)),"two independent prospective joins disagree")
    changed={**g,"short-circuit":{"eq":(a,b)}};ck=edges(changed)
    need(reach(ck,a,b,("old-left",)) and fixedpoint({k:t["eq"] for k,t in changed.items()},a,b,{"old-left"}),
         "alternate transitivity route was incorrectly excluded")
    prior={"app_cache":[[2,52,234]]}
    new={"app_cache":[[2,52,234],[1,4,None],[3,5,7],[2,3,28],[2,7,12],[0,6,22]]}
    ids=[0,1,2]
    target=[{"tool":2,"app_cache_ordinal":3,"row":[2,3,28]},{"tool":0,"app_cache_ordinal":5,"row":[0,6,22]}]
    need(fresh_contexts(prior,new,ids,8)==target==context_reference(prior,new,ids,{"context_limit":8}),
         "phantom or overwritten fresh context accepted")
    return {"two_edge_joint_required":"PASSED","unrelated_edge_no_effect":"PASSED","alternate_route_rejected":"PASSED",
            "fresh_exposure_scope":"PASSED","synthetic_assessor_only":True}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);a=p.parse_args()
    r=controls()
    with a.output.open("xb") as out:out.write(blob(r)+b"\n")
    print(r,flush=True)
