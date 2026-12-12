"""Independent parsing of registry, program trees and the recoverable bracket certificate."""
from itertools import product
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc077.space import X
from fkc086.retrospective.initial import FLIP


def check_turn(record,terms):
    names=record["names"];letters=[(d,n) for d in ("L","R") for n in names]
    programs=[()]+[(q,) for q in letters]+[(l,r) for l in letters for r in letters]
    need(len(programs)==len(record["items"]),"incomplete turn census")
    matches=[];undecided=[];seen=0
    for w,(actual,role,code) in zip(programs,record["items"],strict=True):
        need(tuple(map(tuple,actual))==w,"turn order")
        if role=="UNKNOWN":undecided.append(w);continue
        # Build entirely on normal-form lambda terms, not SK data or the evaluator's raw syntax.
        h=("F",0)
        for direction,j in w:
            h=("A",terms[j],h) if direction=="L" else ("A",h,terms[j])
        try:v=L.norm(h)
        except (AssertionError,RecursionError):
            undecided.append(w);continue
        need(digest(v)==code and (role=="TURN")== (v==FLIP),"different turn determination")
        seen+=1
        if v==FLIP:matches.append(w)
    first=record["first_turn"]
    need(first is None or tuple(map(tuple,first)) in matches,"unconfirmed positive")
    return {"checked":seen,"unknown":len(undecided),"matches":len(matches),
            "minimal":bool(first and not any(len(w)<len(first) for w in undecided))}


def certify(target,ids,graph,row,earlier):
    K,S=earlier["primitive_indices"];allowed=earlier["names"]
    code=list(map(tuple,row["program"]));front=list(map(tuple,earlier["first_turn"]))
    need(code[:len(front)]==front and len(code)==row["letters"] and all(c in ("L","R") and j in allowed for c,j in code),"not an early instruction")
    # Check each leaf against the recorded raw SK DAG by iterative parallel descent.
    raw=V.T(row["raw"]);closed=V.T(row["closed"]);stack=[("term",target,raw)];leaves=0
    while stack:
        source,x,y=stack.pop()
        if source=="term":
            if type(x) is int:stack.append(("eid",ids[x],y));continue
            if V.is_var(x):need(x==y==X,"variable altered");leaves+=1;continue
            left,right=x
        elif x in (0,1):need(y==(K,S)[x],"wrong primitive");leaves+=1;continue
        else:left,right=graph[x];need(0<=left<x and 0<=right<x,"wrong edge")
        need(V.is_app(y),"missing branch")
        stack.extend([(source,left,y[0]),(source,right,y[1])])
    # Recover the closed term just from the primitive right-program suffix.
    rest=code[len(front):];stack=[];i=len(rest)-1;constants=0
    while i>=0:
        op,k=rest[i]
        if op=="R":
            need(k in (K,S),"later constant");stack.append(k);i-=1;constants+=1
        else:
            need(k==S and i>0 and rest[i-1]==("L",K) and len(stack)>=2,"invalid right program")
            x=stack.pop();y=stack.pop();stack.append((x,y));i-=2
    need(stack==[closed] and len(rest)==3*constants-2 and not V.tvars(closed),"not its compiled expression")
    # Verify the proof tree, rather than trusting a second call to the compiler.
    pending=[(raw,closed)];seen=0
    while pending:
        x,f=pending.pop();seen+=1
        if x==X:need(f==((S,K),K),"identity encoding")
        elif not V.tvars(x):need(f==(K,x),"constant encoding")
        elif x[1]==X and not V.tvars(x[0]):need(f==x[0],"eta branch")
        else:
            need(V.is_app(f) and V.is_app(f[0]) and f[0][0]==S,"not application encoding")
            pending.extend([(x[0],f[0][1]),(x[1],f[1])])
    return {"raw_leaves":leaves,"closed_leaves":constants,"bracket_nodes":seen}
