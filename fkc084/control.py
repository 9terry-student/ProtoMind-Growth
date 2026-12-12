"""Structurally synthetic probes, never given to learning."""
from copy import deepcopy
from fkc045 import verify as V
from fkc053.verify import need
from fkc058.run import write
from .source import ROOT
from .run import plan_for
from .finite import terms,solve,trace,validate
from .observation import compare
from .checks import relation,score
from .verify import adjudicate

X=("V",0);Y=("V",1)
K=V.key


class Proxy:
    """Structural tests use stipulated positive labels, never empirical semantic votes."""
    def valid(self,k):return True


def basis(red,bal):
    return {"active_red":red,"balanced":bal,"online":red,"tool_eids":list(range(20))}


def controls():
    p=plan_for("pilot")
    ra=K((0,X),X); rb=K((1,X),X); bridge=K((0,X),(1,X))
    ca=K((2,X),X); cb=K((3,X),X); chain=K((2,X),(3,X))
    old=basis([ra,cb],[chain])
    new=basis([rb,ca,cb],[bridge,chain])
    # Lost 0 x = x follows via the two new equations with 1 x.
    # Gained 2 x = x follows via the two earlier equations with 3 x.
    events={k:[{"key":k}] for k in [rb,ca,bridge]}
    data,r=compare(p,old,new,{ra,cb,chain},events,Proxy())
    need(r["H1"] and r["H2"] and r["mixture"]==[ca] and r["blocked"]["lost"]==[ra]
         and r["old_into_new"] and not r["new_into_old"],"incorrect crossing")
    changed=deepcopy(data);changed["first"].remove(ca);changed["gained"]["claims"][ca]["first_receipt"]=None
    need(not score(old,changed)["H2"],"reactivation counted as first")
    changed=deepcopy(data);changed["gained"]["claims"][ca]["validity"]="UNKNOWN"
    need(not score(old,changed)["H2"],"censoring counted as confirmed")
    changed=deepcopy(data);changed["lost"]["claims"][ra]["directed"]={"status":"UNKNOWN"}
    need(not score(old,changed)["H1"],"censoring counted as obstruction")
    # Exact finite classes and unrestricted generator transfer need not agree.
    u=K((6,(0,Y)),Y)
    U=terms([ra,rb,bridge,u]);src,_=solve(U,[ra,u]);dst,L=solve(U,[rb,bridge,u])
    need(L[(0,X)]==L[X] and L[(0,Y)]!=L[Y] and (1,Y) not in U and
         relation(src["labels"],dst["labels"])["status"]=="INCOMPARABLE","converse assumed")
    # A non-root proof in a larger context needs a congruence step.
    eq=K(((8,(0,Y)),9),((8,Y),9));U=terms([ra,eq]);doc,E=solve(U,[ra])
    path=trace(U,doc,eq)
    need(len(path)==3 and sum(k is None for a,b,k in path)==2 and E[V.parse_key(eq)[0]]==E[V.parse_key(eq)[1]],"context")
    # Repeated variables are repeated, not independent holes. Projection erasure allowed.
    rep=K((X,X),7);erase=K(((9,X),Y),X);query=K((3,4),7);good=K((3,3),7);proj=K(((9,3),4),3)
    A=terms([rep,erase,query,good,proj]);checks,lab=solve(A,[rep,erase])
    need(lab[(3,4)]!=lab[7]==lab[(3,3)] and lab[((9,3),4)]==lab[3],"variable discipline")
    for a,b,name in [([0,0,0],[0,0,0],"EQUAL"),([0,1,2],[0,0,0],"GROWTH"),
                     ([0,0,0],[0,1,2],"LOSS"),([0,0,2],[0,1,1],"INCOMPARABLE")]:
        need(relation(a,b)["status"]==name,"order")
    tampered=[]
    for field,value in [("domain","other"),("scope","other"),("instances",doc["instances"]+1),
                        ("labels",list(range(len(U)))),("proof",doc["proof"][:-1]),
                        ("proof",doc["proof"]+doc["proof"][:1]),("proof",list(reversed(doc["proof"])))]:
        d=deepcopy(doc);d[field]=value;tampered.append(d)
    d=deepcopy(doc);d["proof"][0][2]=ca;tampered.append(d)
    d=deepcopy(doc);d["proof"][0][0]=-1;tampered.append(d)
    d=deepcopy(doc);next(q for q in d["proof"] if q[2] is None)[2]=ra;tampered.append(d)
    need(all(x!=doc for x in tampered),"unchanged corruption fixture")
    rejected=0
    for d in tampered:
        try:validate(U,[ra],d)
        except ValueError:rejected+=1
    need(rejected==10,"failed to reject damage")
    for i in range(7):
        w=[{"seed":j,"scores":{"H1":j<i}} for j in range(6)]
        ids,v=adjudicate(w,"H1",2)
        need(len(ids)==i and (v=="SUPPORTED")== (i>=2),"threshold")
    return {"rejected":rejected,"nonconverse":True,"both_votes":True,"classification_controls":7,"thresholds":7,
            "structural_case":r,"context_proof":path,"synthetic_only":True}


if __name__=="__main__":
    z=controls();write(ROOT/"results/pilot_controls.json",z)
    print("controls",z["rejected"],z["both_votes"],z["nonconverse"])
