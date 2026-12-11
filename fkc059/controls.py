"""Pure synthetic logic fixtures, never available to learner or scientific constructor."""
import argparse
from pathlib import Path

from fkc046.run import blob
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from protomind_core.verifier import verify_open_equiv_db
from .verify import VAR,check_ground,fill,lives,native_dialect,norm,test


def controls():
    # I, K, A=λx.x K, B=λy.λz.z (K (y y)) I, E=K I.
    # For e(w): w I == w K, only A∘B, not A nor B nor B∘A, is sufficient.
    I=("L",("B",0));K=L.K;A=("L",("A",("B",0),K))
    B=("L",("L",("A",("A",("B",0),("A",K,("A",("B",1),("B",1)))),I)))
    E=L.norm(("A",K,I));base=(I,K,A,B,E)
    x=VAR
    rule=[[x,0],[x,1]];fa=fill(rule,[2,x]);fb=fill(rule,[3,x]);ab=fill(rule,[2,[3,x]]);ba=fill(rule,[3,[2,x]])
    marks=["REFUTED","REFUTED","REFUTED","PROVED","REFUTED"]
    for q,want in zip([rule,fa,fb,ab,ba],marks,strict=True):
        need(test(q,base)[0]==want and verify_open_equiv_db(*q,[native_dialect(t) for t in base])[0].value==want,
             "separate composite/algebra implementations disagree on a fixed control")
    act=norm([2,[3,x]],base)
    need(lives(act) and act not in [norm([i,x],base) for i in range(len(base))],"fixture action unexpectedly known")
    C=("L",("A",K,("A",("B",0),("B",0))))
    need(norm([5,x],(*base,C))==act,"equivalent one-tool control not recognized")
    need(not lives(norm([4,[2,x]],base)),"constant-action control not recognized")
    st,(a,b)=test(fill(fa,4),base)
    ex={"tool":4,"normal_form_hashes":[digest(native_dialect(a)),digest(native_dialect(b))]}
    need(st=="REFUTED","fixture lacks its concrete counterexample")
    check_ground(fa,ex,base)
    def must_reject(fn):
        try:fn()
        except ValueError:return
        raise ValueError("corrupted or false counterexample accepted")
    must_reject(lambda:check_ground(fa,{"tool":4,"normal_form_hashes":list(reversed(ex["normal_form_hashes"]))},base))
    must_reject(lambda:check_ground(ab,ex,base))
    return {"one_way_two_context_control":"PASSED","one_tool_equivalence_negative":"PASSED",
            "constant_scope_negative":"PASSED","forged_counterexamples_rejected":2,"fixture_only":True}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("output",type=Path);p=a.parse_args()
    z=controls()
    with p.output.open("xb") as f:f.write(blob(z)+b"\n")
    print(z,flush=True)
