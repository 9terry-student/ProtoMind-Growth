"""Structural calibration from a disjoint four-link example with deliberately stipulated roles."""
from copy import deepcopy
from itertools import product
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.space import Algebra,X
from fkc077.retrospective.splits import enter
from fkc085.algebra import HOLE,insert,size,occurrences
from fkc085.retrospective.factor import factor,combined,commute
from fkc085.retrospective.second import compare,noncommuting
from .program import assess
from .checks import validate
from .run import plan_for
from .source import ROOT,operational
from .verify import adjudicate


def controls():
    p=plan_for("pilot")
    l=("L",HOLE);r=("L",("A",("B",0),HOLE));d=("L",("A",("A",("B",0),HOLE),HOLE))
    count=0
    for n in range(1,8):
        for bits in product((l,r),repeat=n):
            v=combined(bits);need(factor(v)==bits and compare(v,bits),"chain factoring")
            count+=1
    for v in [(l,d),(d,l,r,d),(l,r,l),(r,d,l),(d,d,r,l)]:
        t=combined(v);need(factor(t)==v and compare(t,v),"repeated or branching factor")
        count+=1
    need(factor(combined((l,r)*75))==(l,r)*75,"long composition mistaken for novelty")
    need(commute((l,r),(l,r)*2) and not noncommuting((l,r),(l,r)*2)
         and not commute((l,r),(r,l)) and noncommuting((l,r),(r,l)),"commutation")
    # A binder belonging to the outer term cannot be captured as a free factor.
    bound=("L",("L",("A",("B",1),HOLE)))
    need(factor(bound)==(bound,) and compare(bound,(bound,)),"binder scope")
    # Real *meanings* from the disjoint 54007 example. Artificial first/reuse
    # labels test the machinery only. Nothing enters either acquisition trajectory.
    cp=operational(p,54007)[0]["final_checkpoint"];a=Algebra(p,cp,cp)
    probes=[(i,a.values[i]) for i in a.order]
    ts=[(32,X),(6,X),(5,X),(8,(24,X)),(28,(6,X))]
    edges=[[u,v,V.key(enter(ts[u],ts[v]),X)] for u,v in ((0,1),(0,3),(2,1),(0,4))]
    old={q[2] for q in edges[:3]};current={q[2] for q in edges}
    need(len(old)==3 and len(current)==4,"wrong literal controls")
    def graph(n):
        hs=(l,r)[:n]
        return {"terms":list(map(V.J,ts)),"edges":edges[:2+n],"counts":{"closed_triples":n},
                "forms":{digest(h):[h,"CLOSED_GROWTH",occurrences(h),size(h)] for h in hs},
                "gaps":[[2,3+i,1,"CLOSED_GROWTH",digest(h)] for i,h in enumerate(hs)]}
    g0=graph(1);g1=graph(2)
    prev={**assess(a,g0,p),"active":old}
    empty=validate(g0,prev,p,probes,old);need(not empty["vote"],"single switch not binary")
    baseline=assess(a,g1,p);first=validate(g1,baseline,p,probes,current)
    trial=assess(a,g1,p,old,prev)
    def check(t):return validate(g1,t,p,probes,current,old,prev)
    positive=check(trial)
    need(first["vote"] and positive["vote"] and len(trial["tests"])==1 and
         trial["tests"][0]["new_atoms"]==[digest(r)],"positive control")
    for prior,source in [(current,prev),(old,{**prev,"atoms":{**prev["atoms"],digest(r):r}})]:
        changed=assess(a,g1,p,prior,source)
        need(not validate(g1,changed,p,probes,current,prior,source)["vote"],"old action or same atom counted")
    changed=deepcopy(trial);t=changed["tests"][0];t["witness"]={"status":"UNKNOWN"};t["three_maps"]=None
    need(not check(changed)["vote"] and check(changed)["unknown"]==1,"unknown vote")
    reject=[]
    for j in range(10):
        y=deepcopy(trial);t=y["tests"][0];h=t["witness"]
        if j==0:y["forms"][digest(r)]=[digest(l)]
        if j==1:y["ranking"]="wrong"
        if j==2:y["counts"]["eligible"]+=1
        if j==3:t["keys"][0]="v0==v0"
        if j==4:t["new_atoms"]=[]
        if j==5:h["readouts"][-1][0]="000"
        if j==6:h["readouts"][-1][3]+=1
        if j==7:t["three_maps"]=["x"]*4
        if j==8:h["alphabet"].reverse()
        if j==9:y["spelled"].clear()
        try:check(y)
        except ValueError:reject.append(j)
    need(len(reject)==10,"damaged certificate accepted")
    for yes in range(7):
        data=[{"seed":i,"scores":{"H1":i<yes,"H2":i<yes}} for i in range(6)]
        for field in ("H1","H2"):
            hit,status=adjudicate(data,field,2)
            need(len(hit)==yes and (status=="SUPPORTED")== (yes>=2),"voting threshold")
    return {"factor_controls":count+1,"long_closure":True,"thresholds":7,"rejected":len(reject),
            "both_votes":True,"fixture":"54007 earlier meanings with synthetic two-boundary roles only",
            "positives":positive,"negative_controls":["same_dictionary","known_key","unknown","single_choice"]}


if __name__=="__main__":
    z=controls();write(ROOT/"results"/"pilot_controls.json",z)
    print("controls",z["factor_controls"],z["rejected"],z["both_votes"])
