"""Independent assay controls for factor proof, identity, and invalid transport."""
import argparse
from pathlib import Path

from fkc046.run import blob
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc059.verify import VAR,fill,lives,native_dialect,norm,test
from protomind_core.verifier import verify_open_equiv_db


def run():
    I=("L",("B",0));K=L.K
    F=K
    T=("L",("A",("B",0),("B",0)))
    G=("L",("A",K,("A",("B",0),("B",0))))
    constant=("L",I)
    values=(I,K,F,T,G,constant)
    x=VAR
    known=[[x,0],[x,1]]
    witness=[4,x];factor=[2,[3,x]];alias=[2,[0,x]]
    db=tuple(map(native_dialect,values))
    for pair,expect in (([witness,factor],"PROVED"),(fill(known,[2,x]),"PROVED"),
                         (fill(known,witness),"PROVED"),(known,"REFUTED"),([witness,[3,x]],"REFUTED")):
        need(test(pair,values)[0]==expect and verify_open_equiv_db(*pair,db)[0].value==expect,
             "independent inclusion or old/new guarded proof control fails")
    old=norm([2,x],values);now=norm(witness,values)
    need(old!=now and test([[2,x],alias],values)[0]=="PROVED" and lives(now)
         and not lives(norm([5,x],values)),"identity or constant action incorrectly accepted")
    return {"genuine_distinct_factorization":"PASSED","invalid_factor_refuted":"PASSED",
            "old_and_transferred_guarded_truth":"PASSED","invalid_unguarded_transfer_refuted":"PASSED",
            "identity_and_constant_rejected":"PASSED","synthetic_assessor_only":True}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("output",type=Path);p=a.parse_args()
    r=run()
    with p.output.open("xb") as f:f.write(blob(r)+b"\n")
    print(r,flush=True)
