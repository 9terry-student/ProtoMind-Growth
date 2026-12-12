"""A one-register analysis with only primitive or genuinely first-period names.
All programs are detached; the compiler is supplied with the observed term.
"""
from collections import Counter
from itertools import product
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc077.space import X,free
from fkc086.retrospective.initial import apply,primitive,bracket,right,FLIP
from .second import certify,check_turn

def head(h):
    if h is None:return "UNKNOWN"
    if not free(h):return "CONSTANT"
    t=h
    while t[0]=="L":t=t[1]
    while t[0]=="A":t=t[1]
    need(t[0] in ("F","B"),"head normal form")
    return "BOUND" if t[0]=="B" else "FREE"


def dictionary(a,before):
    n=a.k;meta=before["promoted_meta"]
    need(len(meta)==n and list(a.ids[:n])==before["online_theory"]["teids"]
         and list(a.ids[n:])==[0,1] and a.values[n:]==type(a.values)([L.K,L.S]),"primitive values")
    for i,t in enumerate(meta):
        need(t["tool_idx"]==i and t["eid"]==a.ids[i] and t["verify_status"]=="PROVED" and
             0<before["id_period"][t["eid"]]<=t["period_added"]<=before["completed_periods"],"wrong tool date")
    first=[q for q in meta if q["period_added"]==1];names=[n,n+1]+[q["tool_idx"] for q in first]
    letters=list(product(("L","R"),names));items=[];hist=Counter();best=None
    for d in range(3):
        for w in product(letters,repeat=d):
            y=a.symbol(apply(w));label=head(y)
            if y==FLIP:
                label="TURN"
                if best is None:best=w
            if all(j>=n for _,j in w):need(label in ("FREE","UNKNOWN"),"primitive head")
            hist[label]+=1;items.append([w,label,digest(y) if y is not None else None])
    result={"p1":first,"primitive_indices":[n,n+1],"names":names,"items":items,
            "counts":dict(hist),"first_turn":best,"vote":best is not None}
    result["check"]=check_turn(result,a.values)
    return result


def encode(a,t,earlier,p):
    if not earlier["vote"]:return {"status":"NO_TURN"}
    K,S=earlier["primitive_indices"]
    need(len(a.ids)==K+2 and S==K+1 and a.k==K,"changed name index; do not remap")
    # Count leaves in the expression DAG first; do not expand an unbounded tree.
    budget=p["raw_leaves"];counts={0:1,1:1}
    def leaves(e):
        if e not in counts:
            left,right=a.m.graph[e]
            need(0<=left<e and 0<=right<e,"acyclic")
            counts[e]=min(budget+1,leaves(left)+leaves(right))
        return counts[e]
    def lim(term):
        if type(term) is int:return leaves(a.ids[term])
        if V.is_var(term):return 1
        return min(budget+1,lim(term[0])+lim(term[1]))
    if lim(t)>budget:return {"status":"UNKNOWN","at":"raw_leaf_budget"}
    raw=primitive(a,t);closed=bracket(raw,K,S)
    suffix=right(closed,K,S);code=[tuple(z) for z in earlier["first_turn"]]+suffix
    row={"raw":V.J(raw),"closed":V.J(closed),"program":code,"letters":len(code)}
    row["certification"]=certify(t,a.ids,a.m.graph,row,earlier)
    if len(code)>p["letter_cap"]:return {**row,"status":"UNKNOWN","at":"expanded_program_limit"}
    expr=apply(code);value=a.symbol(expr)
    if value is None:return {**row,"status":"UNKNOWN","at":"symbolic_bound"}
    need(value==a.symbol(t),"compiled target disagreement")
    return {**row,"status":"VERIFIED","meaning":digest(value)}


def finite(a,sides,record,comparison):
    if record["status"]!="VERIFIED":return False
    direct=apply(record["program"]);rows=[];seen=set()
    for i,val,form in comparison["inputs"]:
        out=a.probe(direct,i)
        if out is None:rows.append([i,"UNKNOWN"]);continue
        need(digest(out)==val and a.probe(sides[0],i)==out==a.probe(sides[1],i),"different actual solution")
        rows.append([i,val]);seen.add(out)
        if len(seen)>=2:break
    record["ground"]=rows;record["ground_answers"]=len(seen)
    return len(seen)>=2
