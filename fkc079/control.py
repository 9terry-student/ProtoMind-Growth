"""Detached calibration of counting, unknown bounds, false implications and tamper checks."""
from copy import deepcopy
from fractions import Fraction
from itertools import product
from pathlib import Path
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc058.run import write
from fkc077.retrospective.splits import splits
from .checks import check_network,census,independently_cut,summaries,score
from .future import sealed_bank
from .observation import group
from .run import plan_for
from .source import ROOT
from .verify import adjudicate


def denied(f):
    try:f()
    except (AssertionError,ValueError,KeyError,IndexError,RuntimeError):return 1
    raise AssertionError("negative control accepted")


def logic():
    A=(0,1);E=(0,2);C=(0,1,1,1)
    witness=[]
    for D in ((0,1,0,0),(0,1,1,0)):
        val=lambda d,e:tuple(d[i] for i in e)==(0,1)
        need(val(D,A) and val(C,A) and val(C,E) and D!=C and E!=A,"not an open corner")
        witness.append({"D":D,"C":C,"A":A,"E":E,"last_compatible":val(D,E)})
    need([r["last_compatible"] for r in witness]==[False,True],"incorrect finite example")
    return witness


def enumerate_graphs():
    pairs=list(product(range(3),repeat=2));graphs=paths=0
    for bits in product((False,True),repeat=9):
        graph={z for z,t in zip(pairs,bits) if t};d,e,q=census(graph);graphs+=1
        for i,j in pairs:
            if (i,j) in graph:continue
            expect=sorted((a,c) for a,c in pairs if i!=c and j!=a and {(i,a),(c,a),(c,j)}<=graph)
            actual=sorted(q.get((i,j),()))
            need(actual==expect,"bad incidence count");paths+=len(expect)
    return graphs,paths


def bounds():
    cases=0
    labels=("IDENTITY","DIFFERENT","CENSORED")
    for statuses in product(labels,repeat=6):
        rows=[[0,j,int(j<3),None,v,None] for j,v in enumerate(statuses)]
        q=summaries(rows,lambda i,j:i);scores=[]
        for binary in product((False,True),repeat=statuses.count("CENSORED")):
            it=iter(binary)
            truth=[v=="IDENTITY" if v!="CENSORED" else next(it) for v in statuses]
            scores.append(Fraction(sum(truth[:3])-sum(truth[3:]),3))
        need(min(scores)==Fraction(q["lower"]) and max(scores)==Fraction(q["upper"]) and q["positive"]==(min(scores)>0),"censor bound")
        cases+=1
    sample=[[0,0,1,None,labels[0]],[0,1,0,None,labels[1]],[0,2,0,None,labels[1]]]
    sample+=[[1,j,int(j<2),None,labels[1 if j<2 else 0]] for j in range(4)]
    sample+=[[2,0,1,None,labels[0]]]
    q=summaries(sample,lambda i,j:i)
    need(q["weight"]==3 and q["cells"]==2 and Fraction(q["lower"])==Fraction(q["upper"])==Fraction(-1,3),"wrong unequal overlap weighting")
    need(summaries(sample[-1:],lambda i,j:i)["lower"] is None,"empty overlap must be uninformative")
    return cases


def controls():
    p=plan_for("pilot");bank=sealed_bank(p);r=bank["results"][0];z=bank["results"][1]
    need(z["scores"]["H1"] and not r["scores"]["H1"],"pilot facts changed")
    def fail(change):
        row=deepcopy(r);change(row)
        return denied(lambda:check_network(row))
    def break_path(q):
        a=next(x for x in q["rows"] if x[2])
        a[2]+=1;q["candidate_digest"]=digest([x[:4] for x in q["rows"]])
    def break_diff(q):
        a=next(x for x in q["rows"] if x[4]=="DIFFERENT")
        a[5][2]=a[5][1]
    tests=[lambda q:q["rows"].pop(),lambda q:q["active"].append(q["active"][0]),lambda q:q["known"].append(q["known"][0]),
           lambda q:q.update(candidate_digest="bad"),break_path,break_diff,lambda q:q.update(truth={}),lambda q:q["input_order"].pop()]
    bad=sum(map(fail,tests))
    bad+=denied(lambda:group(0,0,set(),{(0,0):[0,0,1,[], "DIFFERENT",None]},set(),set()))
    q=deepcopy(z);q["unknown_factors"]=[["bound",0,0]]
    need(not score(q)["H1"],"hidden historical cut cannot count as success")
    keys=["(5,(2,v0))==v0","v0==((5,2),v0)","(5,(v0,v0))==v0","(5,v0)==v0","v0==(5,(v0,2))","v0==v0"]
    counts=[len(independently_cut(k)) for k in keys]
    need(counts==[1,0,0,0,1,0] and all(set(independently_cut(k))==set(splits(k)) for k in keys),"malformed cut")
    for k in range(7):
        rows=[{"seed":i,"scores":{"H1":i<k}} for i in range(6)]
        need((adjudicate(rows,4)[1]=="SUPPORTED")==(k>=4),"incorrect cohort threshold")
    graphs,paths=enumerate_graphs()
    return {"graphs":graphs,"missing_paths":paths,"censor_assignments":bounds(),"rejections":bad,
            "finite_models":logic(),"cut_counts":counts,"threshold_checks":7,"unknown_history_blocks_pass":True}


if __name__=="__main__":
    z=controls();write(ROOT/"results"/"pilot_controls.json",z);print(z)
