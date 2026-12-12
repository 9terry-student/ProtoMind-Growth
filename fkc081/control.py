"""Known S/K identities, changed chronology, challenge receipts and adverse synthetic controls."""
from copy import deepcopy
from itertools import product
from fkc045 import verify as V
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra,X
from .access import Assay,System
from .checks import Search,Independent,score
from .meaning import signature
from .source import ROOT
from .verify import adjudicate


def denied(f):
    try:f()
    except (KeyError,IndexError,RuntimeError,ValueError,AssertionError,TypeError):return 1
    raise ValueError("corruption accepted")


def exercise(t1=16,t2=8,flip=False,missing=False,old_extra=False,wrong_head=False):
    # 0=K, 1=S, 3=I. (I K) x = I (K x), a balanced bridge; (I (K x)) y = x.
    y=("V",1);a=((3,0),X);b=(3,(0,X));t=(a,y)
    alias=V.key(b,a) if flip else V.key(a,b)
    prior=V.key((b,y),X);f=V.key(t,X)
    def doc(k):
        u,v=V.parse_key(k);return {"lhs":V.J(u),"rhs":V.J(v)}
    start=[prior]+([f] if old_extra else [])
    cp={"id_pair":[None,None,[1,0],[2,0]],"online_theory":{"teids":[0,1,2,3]},"online_law_snapshot":{"laws":[doc(f)]}}
    p={"symbolic_limits":[25000,100000],"ground_limits":[3000,20000]}
    rec={"origins":{alias:[t1,"expand","ctrl"],prior:[t2,"extract","ctrl"]},"online":start,
         "balanced":[] if missing else [alias],"input_order":[3,0,1,2],"tool_eids":[0,1,2,3]}
    alg=Algebra(p,cp,cp);assay=Assay(rec,cp,alg)
    row=assay.case(f);row["receipt"]={"parents":[alias],"lane":"revision","applied_to":None}
    Independent(rec).verify(row);s=score([row],rec)
    return rec,row,s


def controls():
    r,z,s=exercise();need(s["open_keys"]==s["ground_keys"]==[z["key"]] and z["supports"][0]["site"]==[0],"known gain")
    need(exercise(flip=True)[2]==s and exercise(flip=True)[1]["supports"][0]["direction"]==1,"balance orientation")
    need(not exercise(t1=4)[2]["open_keys"] and not exercise(t1=8)[2]["open_keys"],"not strictly later")
    need(exercise(old_extra=True)[1]["status"]=="OLD_STEP" and exercise(missing=True)[1]["status"]=="NO_TWO_STEP","old or missing")
    bad=0
    for tag in ("site","second","lost","chronology","success","ground","first","duplicate"):
        q=deepcopy(z);h=q["supports"][0]
        if tag=="site":h["site"]=[]
        if tag=="second":h["second_site"]=[0]
        if tag=="lost":q["supports"]=[]
        if tag=="chronology":h["later_bridge"]=False
        if tag=="success":q["trials"][0]["success"]=False
        if tag=="ground":q["trials"][0]["input"]=2
        if tag=="first":q["after"]["position"]=[1]
        if tag=="duplicate":q["supports"].append(h)
        bad+=denied(lambda:(Independent(r).verify(q),score([q],r)))
    atoms=[0,1,X,("V",1)];laws=[V.key((x,y),x) for x,y in product(atoms,repeat=2)]
    subjects=atoms+list(product(atoms,repeat=2))+[((x,y),z) for x,y,z in product(atoms,repeat=3)]
    tests=0
    for mode in (False,True):
        u=System(laws,mode);v=Search(laws,mode)
        for t in subjects:
            need(set(u.moves(t))==v.reductions(t),"not all rewrites found")
            need(v.bare(t)==(not v.reductions(t)),"bad filtered argument")
            tests+=1
    for j in range(6):
        rows=[{"seed":i,"scores":{"open_keys":[1] if i<j or i==5 else []}} for i in range(6)]
        winners,outcome=adjudicate(rows,5,2,"open_keys")
        need(len(winners)==j and (outcome=="SUPPORTED")==(j>=2),"wrong holdout or threshold")
    need(signature(("A",("F",1),("F",0)))==signature(("A",("F",2),("F",7)))!=signature(("A",("F",2),("F",2))),"free arity")
    return {"balanced_example":z,"tamper_rejections":bad,"term_enumerations":tests,"threshold_checks":6,
            "strict_order":True,"optional_directions":True,"no_directed_step":True,"distinct_inputs":True}


if __name__=="__main__":
    z=controls();write(ROOT/"results"/"pilot_controls.json",z);print({k:v for k,v in z.items() if k!="balanced_example"})
