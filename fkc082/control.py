"""Independent checks, interference controls and rejection tests on deliberately synthetic pure S/K fixtures."""
from copy import deepcopy
from itertools import product
from fkc045 import verify as V
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import X,Algebra
from .overlap import census,principal,alternative,token
from .evidence import Comparison
from .checks import score,pair
from .source import ROOT
from .verify import adjudicate

Y=("V",1)
I=3
K=0
P=V.key((K,(I,X)),(K,X))
Q=V.key(((K,X),Y),X)
R=V.key((I,X),X)
B=V.key(((K,X),Y),(I,X))


def denied(fn):
    try:fn()
    except (KeyError,ValueError,IndexError,TypeError,AssertionError,RuntimeError):return 1
    raise ValueError("tamper accepted")


def tiny(mode="positive"):
    # W = (K (I x)) y. Q→I x. P at left gives (K x) y and Q takes this to x.
    p={"boundary":8,"old_limit":8,"new_limit":8,"max_lhs":7,"max_child":10,
       "symbolic_limits":[25000,100000],"ground_limits":[3000,20000]}
    r={"online":[P,Q],"balanced":[],"period":8,"origins":{P:[8],Q:[4]},"tool_eids":[0,1,2,3],"input_order":[3,0,1,2]}
    if mode=="no_age":r["origins"][Q]=[8]
    r["inventory"]=census(r,p)
    current=[P,Q,R];balance=[];prior={P,Q}
    if mode=="lost":current=[Q,R]
    if mode=="new_balance":current=[P,Q];balance=[R]
    if mode=="known":prior.add(R)
    def decode(k):
        a,b=V.parse_key(k);return {"lhs":V.J(a),"rhs":V.J(b)}
    cp={"id_pair":[None,None,[1,0],[2,0]],"online_theory":{"teids":[0,1,2,3]},
        "online_law_snapshot":{"laws":list(map(decode,current))}}
    new=sorted(set(current)-prior);old=sorted(set(current)&prior)
    ex={"lane":"expand","event":1,"source":"crit_pair","key":B,"parents":[P,Q],"explicit":[0,1],"applied_to":None}
    if mode=="swapped":ex["parents"]=[Q,P]
    if mode=="other_overlap":ex["key"]=Q
    if mode=="not_explicit":ex["explicit"]=[1]
    events={R:[{"lane":"revision","event":2,"source":"test","key":R,"parents":[ex["key"],Q],"applied_to":ex}]}
    ax=Comparison(p,r,cp,Algebra(p,cp,cp),current,balance,prior,events)
    cases=[ax.examine(i,w) for i,w in enumerate(r["inventory"]["forks"])]
    args=(r,cases,current,balance,new,old)
    return args,score(*args)


def controls():
    args,x=tiny()
    c=x["counts"]
    need(c["H1"]==c["H2"]==c["closed_H2"]==1,"missing constructive test")
    for mode in ["swapped","other_overlap","not_explicit"]:
        q=tiny(mode)[1];need(q["open"] and not q["historical"],"wrong receipt credit")
    for mode in ["no_age","lost","new_balance","known"]:
        q=tiny(mode)[1];need(not q["open"] and not q["historical"],"spurious gain")
    rejected=0
    for tag in ["gone","destination","flag","one","missing","parents","key","fresh","trial","dates"]:
        data=deepcopy(args);r,rows,now,bal,new,prior=data;item=rows[0];bridge=item["bridge"]
        if tag=="gone":item["lost"]=[P]
        if tag=="destination":item["routes"][0]["terminal"]=None
        if tag=="flag":item["H1"]=False
        if tag=="one":item["H2"]=False
        if tag=="missing":rows.clear()
        if tag=="parents":bridge["receipt"]["applied_to"]["parents"]=[Q,P]
        if tag=="key":bridge["key"]=P
        if tag=="fresh":new.clear()
        if tag=="trial":item["trials"][0]["success"]=False
        if tag=="dates":bridge["receipt"]["event"]=0
        rejected+=denied(lambda:score(*data))
    atoms=[0,1,X,Y];parts=atoms+list(product(atoms,repeat=2))
    probes=[(a,b) for a,b in product(parts,repeat=2) if V.is_app(a)]
    checked=0
    for a,b in probes:
        for u,v in product(parts,repeat=2):
            if not V.is_app(u):continue
            # right variables must occur on their corresponding left
            if not V.tvars(b)<=V.tvars(a) or not V.tvars(v)<=V.tvars(u):continue
            need(principal((a,b),(u,v),())==alternative((a,b),(u,v),()),"MGU disagreement")
            checked+=1
    need(principal(((X,X),X),((Y,(Y,0)),Y),()) is None,"indirect occurs check")
    need(token((0,Y),Y)==pair(Y,(0,Y))==token(X,(0,X))!=token(X,(0,Y)),"broken joint renaming")
    for n in range(7):
        s=[{"seed":i,"scores":{"open":[i] if i<n else []}} for i in range(6)]
        hit,status=adjudicate(s,"open",2)
        need(len(hit)==n and (status=="SUPPORTED")==bool(n>=2),"wrong threshold")
    return {"known":args[1],"pairwise_unifications":checked,"rejected":rejected,"negative_and_selective":7,
            "thresholds":7,"occurs_check":True,"consistent_renaming":True}


if __name__=="__main__":
    out=controls();write(ROOT/"results"/"pilot_controls.json",out);print({k:v for k,v in out.items() if k!="known"})
