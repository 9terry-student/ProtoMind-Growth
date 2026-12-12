"""Calibration-origin question only. Neither a third mature vote nor a new acquisition."""
from fkc045 import verify as V
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra
from fkc085.run import plan_for
from fkc085.source import ROOT,operational
from fkc085.future import sealed_bank
from .codebooks import candidates
from .witness import witness


def lead(p,r):
    seed=r["seed"];cp,h=operational(p,seed)
    need(h==r["checkpoint"] and p["boundary"]==296 and seed in (54001,54007),"calibration origin only")
    w=cp["final_checkpoint"];alg=Algebra(p,w,w);g=r["network"]
    probes=[(i,alg.values[i]) for i in alg.order]
    c,choices=candidates(g,probes)
    tests=[];keys={(a,b):k for a,b,k,*rest in g["edges"]}
    for t in choices[:2]:
        _,i,j,b,v,d,u,_=t
        proofs=[keys[z] for z in ((i,j),(i,v),(b,j),(i,u),(d,j))]
        x=witness(alg,list(map(V.T,g["terms"])),t,probes,{"short_bits":3,"formula_node_cap":8192})
        tests.append({"indices":t,"source_keys":proofs,"checks":x})
    return {"seed":seed,"counts":c,"tested":tests}


if __name__=="__main__":
    p=plan_for("pilot");r=[lead(p,x) for x in sealed_bank(p)["results"]]
    dest=ROOT/"results"/"posthoc_p296_choices.json";need(not dest.exists(),"already recorded")
    write(dest,r)
    for z in r:print(z["seed"],z["counts"],[q["checks"]["status"] for q in z["tested"]])
