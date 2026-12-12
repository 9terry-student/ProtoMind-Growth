"""Synthetic controls: inclusion, strictness, collectively necessary replacement, censoring and tampering."""
from copy import deepcopy
from itertools import product
from fkc045 import verify as V
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra,X
from fkc081.access import Assay
from .source import ROOT
from .checks import score
from .observation import compare
from .reach import Closure,decide,check,full_check
from .verify import adjudicate

K=0;I=3;Y=("V",1);U=("V",2)
h=V.key(((K,X),Y),X)
ctx=V.key((U,((K,X),Y)),(U,X))
special=V.key(((K,X),I),X)
narrow=V.key((U,((K,X),I)),(U,X))
identity=V.key((I,X),X)
two=V.key(((K,(I,X)),Y),X)


def fake(old,new,past=()):
    reg={"max_states":1024,"max_term":31,"symbolic_limits":[25000,100000],"ground_limits":[3000,20000]}
    before={"online":old,"tool_eids":[0,1,2,3],"balanced":[]}
    def doc(k):
        u,v=V.parse_key(k);return {"lhs":V.J(u),"rhs":V.J(v)}
    state={"id_pair":[None,None,[1,0],[2,0]],"online_theory":{"teids":[0,1,2,3]},
           "online_law_snapshot":{"laws":list(map(doc,new))}}
    ax=Assay(before,state,Algebra(reg,state,state))
    prior=set(old)|set(past);returns={k:[{"key":k,"event":j}] for j,k in enumerate(new,1) if k not in prior}
    trial,verdict=compare(reg,before,new,prior,returns,ax)
    return before,trial,verdict


def deny(task):
    try:task()
    except (ValueError,TypeError,KeyError,IndexError,RuntimeError,AssertionError):return 1
    raise ValueError("corruption not rejected")


def controls():
    a,b,c=fake([ctx],[h])
    need(c["H1"] and c["H2"] and c["relations"]["step"]["relation"]=="STRICT_GROWTH" and
         b["dropped"][ctx]["transfer"]["trace"][0][1]==[1],"expected contextual lifting")
    d=fake([ctx],[h],[h])[2];need(not d["H1"] and not d["H2"],"old first proof")
    d=fake([ctx,identity],[h])[2]
    need(d["relations"]["finite"]["relation"]=="INCOMPARABLE" and not d["H1"] and d["H2"],"real loss concealed")
    d=fake([h],[ctx])[2];need(d["relations"]["finite"]["relation"]=="STRICT_LOSS" and not d["H2"],"strict decrease")
    d=fake([identity,h],[identity,h,two])[2]
    need(d["relations"]["finite"]["relation"]=="EQUAL" and d["relations"]["step"]["relation"]=="STRICT_GROWTH"
         and not d["H1"] and d["counts"]["new_MANY"]==1,"shortcut is not new reachability")
    trial,w=fake([narrow],[h,special])[1:]
    need(w["H2"] and len(trial["N"])==2 and all(decide(Closure([k],32,31),narrow)["status"]=="ONE"
         for k in (h,special)),"class vs individual necessity")
    # This pair makes a finite cycle of two spellings of I x.
    p=V.key((I,X),((2,K),X));q=V.key(((2,K),X),(I,X))
    cl=Closure([p,q],3,13);negative=decide(cl,identity);full_check(negative,identity,cl.other)
    need(negative["status"]=="NO" and len(negative["closed_candidates"])==2,"finite cyclic obstruction")
    for nodes,size in [(1,13),(3,3)]:
        need(decide(Closure([p,q],nodes,size),identity)["status"]=="UNKNOWN","bound not distinguished")
    positives=0
    for k in [h,identity,special]:
        need(decide(Closure([k],1,1),k)["status"]=="ONE","direct transfer despite cap");positives+=1
    neg=deepcopy(negative);neg["closed_candidates"].pop()
    count=deny(lambda:check(neg,identity,cl.other))+deny(lambda:full_check(neg,identity,cl.other))
    data=deepcopy(b["dropped"][ctx]["transfer"]);data["trace"][0][1]=[]
    count+=deny(lambda:check(data,ctx,Closure([h],10,30).other))
    for bad in ("N","old","new","without","birth","invalid","seen"):
        z=deepcopy(b)
        if bad=="N":z["N"]=[]
        if bad=="old":z["dropped"].clear()
        if bad=="new":z["entered"].clear()
        if bad=="without":z["without_N"].clear()
        if bad=="birth":z["entered"][h]["first_receipt"]["key"]=identity
        if bad=="invalid":z["entered"][h]["validity"]="UNKNOWN"
        if bad=="seen":z["earlier_terminal"].append(h)
        count+=deny(lambda:score(a,z))
    for n in range(7):
        s=[{"seed":j,"scores":{"H1":j<n}} for j in range(6)]
        hit,status=adjudicate(s,"H1",2);need(len(hit)==n and (status=="SUPPORTED")==bool(n>=2),"vote threshold")
    return {"lift":c,"joint_rescue":w,"separating_cycle":negative,"rejected":count,"thresholds":7,
            "direct_despite_caps":positives,"bounded_unknowns":2,"classification_controls":6}


if __name__=="__main__":
    z=controls();write(ROOT/"results"/"pilot_controls.json",z)
    print({k:v for k,v in z.items() if type(v) is int})
