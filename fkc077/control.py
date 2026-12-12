"""Independent pre-exposure positive, alias, bound and forged-certificate tests."""
from copy import deepcopy
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc076.retrospective.bounded_beta import controls as basic
from .space import Algebra,X,free,substitute,distinct_live
from .checks import coverage
from .source import ROOT


def validate():
    q={"online_theory":{"teids":[0,1,2]},"id_pair":[None,None,[0,1]]}
    p={"symbolic_limits":[25000,100000],"ground_limits":[3000,20000]}
    a=Algebra(p,q,q);Y=("V",1);Z=("V",2);t=(X,X)
    bank,live,r=a.book(set())
    r["old_tool_eids"]=list(a.ids[:a.k])
    need(a.symbol(t) not in bank,"toy operation hidden in base")
    z=a.separate((t,((0,t),X)),bank,live,[])
    need(coverage(z,r) and z["outputs"]>=2,"toy positive separation")
    j=a.separate((X,(((1,0),0),X)),bank,live,[])
    need(not coverage(j,r) and len(j["unseparated_live"])>0,"projection cannot pass itself")
    k=a.separate(((0,0),(0,0)),bank,live,[])
    need(not coverage(k,r) and k["outputs"]==1,"a constant is not eligible")
    need(not distinct_live(None,0) and not distinct_live(0,None) and not distinct_live(0,0),"censoring passed as disagreement")
    earlier={V.key(((0,(X,Y)),Z),(X,Y)),V.key(((0,1),X),1)}
    b,_,_=a.book(earlier)
    need(a.symbol(t) in b and a.symbol((X,(0,1))) in b and not free(a.symbol(((0,1),X))),"diagonal or closed bank")
    law=V.key((((1,X),Y),Z),((X,Z),(Y,Z)))
    need(a.parent_slices([law],a.symbol((((1,X),0),X)))["status"]=="MATCH","one-tool specialization not recovered")
    need(substitute((X,Y),(1,),0)==(X,0),"coordinate binding")
    tiny=Algebra(dict(p,ground_limits=[1,1]),q,q)
    c=tiny.separate((t,t),bank,live,[])
    need(not coverage(c,r) and len(c["input_censored"])==3,"exhaustion counted as evidence")
    mutations=[]
    for name in ("omit","duplicate","false_difference","foreign_input","unknown_symbol","missing_output","wrong_visible_result","truncated_book"):
        data=deepcopy(z);old=deepcopy(r)
        if name=="omit":data["by_comparator"].pop()
        elif name=="duplicate":data["by_comparator"].append(data["by_comparator"][0])
        elif name=="false_difference":
            u=data["by_comparator"][0];u[2]=next(v[1] for v in data["inputs"] if v[0]==u[1])
        elif name=="foreign_input":data["by_comparator"][0][1]=100000
        elif name=="unknown_symbol":old["unknown"].append("unresolved");old["counts"]["symbolic_unknowns"]=1;data["unresolved_old_symbolic"]=1
        elif name=="missing_output":data["outputs"]=1
        elif name=="wrong_visible_result":data["inputs"][0][2]=["L",["B",1]]
        else:old["live_representatives"].pop()
        try:coverage(data,old)
        except ValueError:mutations.append(name)
        else:raise ValueError("false positive accepted: "+name)
    return {"lambda_controls":basic(),"rejected_mutations":mutations,"known_positive_live":len(live),
            "positive_distinct_results":z["outputs"],"alias_blocked":True,"constant_blocked":True,"forced_censored":len(c["input_censored"]),
            "closed_subterm_present":True,"diagonal_present":True,"one_tool_parent_specialization_present":True}


if __name__=="__main__":
    z=validate();write(ROOT/"results"/"pilot_controls.json",z);print(z)
