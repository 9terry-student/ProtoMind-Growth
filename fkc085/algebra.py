"""Composition of observed unary maps, not application of a list of requested operations."""
from itertools import groupby
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import X
from fkc077.retrospective.splits import enter

HOLE=("F",0)


def chain(*terms):
    v=X
    for t in reversed(terms):v=enter(t,v)
    return v


def size(v):
    if v[0] in ("B","F"):return 1
    return 1+sum(size(x) for x in v[1:])


def occurrences(v):
    if v[0] in ("B","F"):return int(v==HOLE)
    return sum(occurrences(x) for x in v[1:])


def safe(v):
    if v[0] in ("B","F"):return True
    if v[0]=="A" and v[1]==HOLE:return False
    return all(safe(x) for x in v[1:])


def classify(v):
    if v is None:return "UNKNOWN"
    if v==HOLE:return "IDENTITY"
    if not occurrences(v):return "CONSTANT"
    if safe(v):return "CLOSED_GROWTH"
    if v[0]=="A":return "OPEN_GROWTH"
    return "UNRESOLVED"


def insert(v,x):
    """x is closed. There are no de Bruijn references above its own binders."""
    if v[0]=="F":
        need(v==HOLE,"another free variable")
        return x
    if v[0]=="B":return v
    return (v[0],*(insert(y,x) for y in v[1:]))


def signature(w):
    word="".join(k for k,_ in groupby(w))
    c=word.count("QP");i=int(word.startswith("P"));j=int(word.endswith("Q"))
    need(set(w)<={"P","Q"} and len(word)==2*c+i+j,"word normal form")
    return [c,c+i,c+j]


def recover(code):
    c,u,v=code;i=u-c;j=v-c;n=2*c+i+j
    need(c>=0 and i in (0,1) and j in (0,1),"invalid coordinates")
    w=(("PQ" if i else "QP")*(n+1))[:n]
    need(signature(w)==list(code),"inadmissible triple")
    return w


def witness(a,A,U,B,Vv,input_name,max_length):
    """Check the three premises and two idempotences, all short alternating words and their three readouts."""
    P=chain(Vv,A);Q=chain(U,B);H=chain(B,Vv);h=a.symbol(H)
    need(classify(h)=="CLOSED_GROWTH","not a passive gap")
    dx=a.symbol(X);checks=[]
    for name,v,t in [("AU",chain(A,U),X),("AV",chain(A,Vv),X),("BU",chain(B,U),X),
                     ("PP",chain(P,P),P),("QQ",chain(Q,Q),Q)]:
        m,n=a.symbol(v),a.symbol(t)
        if m is None or n is None:return {"status":"UNKNOWN","at":name}
        need(m==n and (name not in ("PP","QQ") or m!=dx),"inconsistent projection")
        checks.append([name,digest(m)])
    k=occurrences(h);d=size(h)-k;name=input_name
    obs=a.symbol(name);need(obs is not None and not occurrences(obs),"unverified ground")
    powers=[obs];words=[""]
    for n in range(1,max_length+1):words.extend([("PQ"*n)[:n],("QP"*n)[:n]])
    top=max(z for w in words for z in signature(w))
    for _ in range(top):
        if k*size(powers[-1])+d>8192:return {"status":"UNKNOWN","at":"formula_node_budget","earlier_checks":checks}
        new=insert(h,powers[-1])
        need(size(new)==k*size(powers[-1])+d>size(powers[-1]),"nonincreasing formula")
        powers.append(new)
    rows=[];machine={"P":P,"Q":Q}
    for w in words:
        code=signature(w);need(recover(code)==w,"unrecoverable program")
        tests=[]
        for (f,t),j in zip(((A,U),(B,U),(A,Vv)),code,strict=True):
            term=chain(f,*(machine[ch] for ch in w),t,name)
            v=a.symbol(term)
            if v is None:return {"status":"UNKNOWN","at":[w,len(tests)],"prior_rows":rows,"earlier_checks":checks}
            need(v==powers[j],"coordinate mismatch")
            tests.append(digest(v))
        rows.append([w,code,tests])
    need(len(set(tuple(item[2]) for item in rows))==len(rows),"coordinate collision")
    return {"status":"VERIFIED","closed_input":name,"finite_tests":rows,"identity_support":checks,"gap_form":h,
            "P":V.J(P),"Q":V.J(Q),"H":V.J(H),"multiplicity":k,"other_nodes":d,
            "power_sizes":list(map(size,powers)),"power_hashes":list(map(digest,powers))}
