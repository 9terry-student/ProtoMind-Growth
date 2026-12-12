"""Inspect how the observed active inverse pairs share factors. Entry data only; no imposed learner target."""
from collections import defaultdict,Counter
from itertools import combinations
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.assay import active
from fkc077.index import plan
from fkc077.source import ROOT,operational
from fkc077.space import Algebra,X
from .splits import splits,reverse,enter


def rows(p,s):
    w,h=operational(p,s);world=w["final_checkpoint"];a=Algebra(p,world,world)
    byD=defaultdict(set);byE=defaultdict(set);record={};byP=defaultdict(set)
    for k in sorted(active(world)):
        for d,e in splits(k):
            label,where=reverse(a,d,e)
            if label!="PROPER":continue
            left=a.symbol(d);right=a.symbol(e);need(left is not None and right is not None,"active unknown")
            i,j=digest(left),digest(right);P=digest(a.symbol(enter(e,d)))
            byD[i].add(j);byE[j].add(i);byP[P].add((i,j))
            record.setdefault((i,j),(k,d,e,where))
    rectangles=[(i1,i2,j1,j2) for i1,i2 in combinations(sorted(byD),2) for j1,j2 in combinations(sorted(byD[i1]&byD[i2]),2)]
    n3=sum((len(byD[i])-1)*(len(byE[j])-1) for i,j in record)-4*len(rectangles)
    def degree(q):
        return {"count":len(q),"with_multiple":sum(len(v)>1 for v in q.values()),"maximum":max([0]+list(map(len,q.values())))}
    z={"seed":s,"period":p["boundary"],"checkpoint":h,"edges":len(record),"decoders":degree(byD),"encoders":degree(byE),
       "reverse_forms":degree(byP),"complete_two_by_two":len(rectangles),"three_edge_paths":n3}
    if rectangles:
        i1,i2,j1,j2=rectangles[0]
        q=[record[i,j] for i in (i1,i2) for j in (j1,j2)]
        projections=[enter(e,d) for k,d,e,_ in q]
        z["first_rectangle"]={"keys":[k for k,_,_,_ in q],"D":[V.J(x) for x in (q[0][1],q[2][1])],
                              "E":[V.J(x) for x in (q[0][2],q[1][2])]}
        facts=[]
        for l in range(4):
            for r in range(4):
                # order by decoder then encoder; outside encoder and inside decoder survive
                expect=2*(r//2)+(l%2);u=a.symbol(enter(projections[l],projections[r]));v=a.symbol(projections[expect])
                need(u is None or v is None or u==v,"algebraic consequence fails")
                facts.append([l,r,expect,digest(u) if u is not None and v is not None else None])
        unequal=[]
        for l,r in combinations(range(4),2):
            for i in a.order:
                u=a.probe(projections[l],i);v=a.probe(projections[r],i)
                if u is not None and v is not None and u!=v:
                    unequal.append([l,r,i,digest(u),digest(v)]);break
        z["first_rectangle"].update(products=facts,distinctions=unequal)
    return z


if __name__=="__main__":
    result={"status":"RETROSPECTIVE_ENTRY_NETWORK","lineages":[]}
    for c in ("pilot","confirmatory"):
        p=plan(c)
        for s in p["seeds"]:
            q=rows(p,s);result["lineages"].append(q)
            print(s,q["edges"],q["decoders"],q["encoders"],q["reverse_forms"]["count"],q["complete_two_by_two"],
                  q["three_edge_paths"],len(q.get("first_rectangle",{}).get("distinctions",[])),flush=True)
    write(ROOT/"retrospective"/"incidence.json",result)
