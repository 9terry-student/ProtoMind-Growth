"""Post hoc worked history: new active statement, previously known reverse map."""
import json
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import X
from fkc077.retrospective.splits import enter
from fkc085.run import plan_for
from fkc085.source import ROOT
from fkc085.future import sealed_bank
from fkc085.index import read
from fkc085.checks import independently_link
from .factor import tup


def worked():
    p=plan_for("confirmatory");rows=sealed_bank(p)["results"];seed=54139
    r,=(w for w in rows if w["seed"]==seed)
    results=json.loads((ROOT/"results"/"confirmatory_verification.json").read_bytes())
    q,=(w["future"]["trial"] for w in results["lineages"] if w["seed"]==seed)
    history=read(p,seed)["proofs"];g=q["network"];time=p["periods"]
    T=(12,4);u=(T,X);C=(24,(27,7));key=V.key((5,u),X);event=q["fresh_edges"][key]
    premise1=V.key((u,("V",1)),X);premise2=V.key((X,C),(5,X))
    need(event["lane"]=="expand" and event["source"]=="crit_pair" and event["explicit"]==[0,1] and
         event["parents"]==[premise1,premise2] and key not in history and
         all(k in r["origins"] for k in event["parents"]),"different constructed premises")
    # Both learned equalities have a literal common expansion (T x) C.
    joint=(u,C);a,b=V.parse_key(premise2)
    need(enter(a,u)==joint and enter(b,u)==(5,u) and V.parse_key(premise1)==((u,("V",1)),X)
         and V.parse_key(key)==((5,u),X),"joint term")
    edges={(i,j):(k,age) for i,j,k,age,*_ in g["edges"]};pairs=independently_link(edges)
    evidence=[]
    for b,v,n,tag,code,_,emerged,*_ in g["gaps"]:
        if not emerged or tag!="CLOSED_GROWTH":continue
        for i,j in pairs[b,v]:
            support=[edges[z] for z in ((i,j),(i,v),(b,j))]
            if support[-1][0]!=key or any(t!="carried" for _,t in support[:-1]):continue
            evidence.append({"factors":[g["terms"][z] for z in (i,j,b,v)],
                             "earlier_links":[[k,history[k]] for k,_ in support[:-1]],"gap":g["forms"][code][0]})
    need(len(evidence)==2,"changed worked examples")
    edge,=(e for e in g["edges"] if e[2]==key);v,previous,d,e=r["memory"]["forms"][edge[4]]
    need(tup(v)==("L",("A",("F",0),("L",("B",0)))) and edge[5]=="represented" and digest(v)==edge[4],
         "operator novelty was not measured correctly")
    return {"seed":seed,"period":time,"actual_first_receipt":event,
            "actual_premises":[[k,history[k]] for k in event["parents"]],"common_expression":V.J(joint),
            "new_triples":evidence,"equivalent_older_reverse":[previous,history[previous],d,e,v],"status":"DESCRIPTIVE_ONLY"}


if __name__=="__main__":
    z=worked();out=ROOT/"results"/"posthoc_54139_worked.json";need(not out.exists(),"prior example")
    write(out,z);print(z["actual_premises"],len(z["new_triples"]))
