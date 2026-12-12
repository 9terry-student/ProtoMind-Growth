"""Post hoc analytic expression of a bound-head action. Not a retry of the frozen encoder."""
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra,X,substitute
from fkc087.source import ROOT,operational
from fkc087.run import plan_for
from fkc087.future import sealed_bank
from fkc087.turn import encode,finite


def show():
    p=plan_for("confirmatory");d=ROOT/"results";q=json.loads((d/"posthoc_bound_head.json").read_bytes())
    seed=q["seed"];cp,h=operational(p,seed);cp=cp["final_checkpoint"];a=Algebra(p,cp,cp)
    r,=(z for z in sealed_bank(p)["results"] if z["seed"]==seed)
    need(r["checkpoint"]==h and q["separated"] and not any(z["concrete"] for z in q["programs"]),"different case")
    K,S=a.k,a.k+1;I=((S,K),K);J=((S,I),(K,I))
    # J z = z I. The action in the archived example is z I x I.
    expr=((S,((S,J),(K,X))),(K,I))
    sides=list(map(substitute,V.parse_key(q["receipt"]["key"])))
    need(a.symbol(expr)==a.symbol(sides[0])==a.symbol(sides[1]) is not None and
         digest(a.symbol(expr))==q["receipt"]["class"],"different action")
    rec=encode(a,expr,r["earliest"],p)
    rec["concrete"]=finite(a,sides,rec,q["contrast"])
    return {"seed":seed,"scope":"POST_HOC_ONLY","observed":q["receipt"]["key"],"formula":V.J(expr),
            "normal_form":a.symbol(expr),"program":rec}


if __name__=="__main__":
    z=show();out=ROOT/"results"/"posthoc_short.json";need(not out.exists(),"already present");write(out,z)
    q=z["program"];print(z["seed"],q.get("letters"),q["status"],q.get("at"),q["concrete"],q.get("ground"))
