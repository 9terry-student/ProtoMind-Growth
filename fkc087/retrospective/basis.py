"""An equation-only derivation of two generators. No oracle in rule matching."""
from itertools import product
from fkc045 import verify as V
from fkc053.verify import need
from fkc053 import lambda_check as L
from fkc076.retrospective.bounded_beta import Referee,Censored
from fkc075.retrospective.lazy_sk import Bound

X,Y,Z=[("V",i) for i in range(3)]
ROLES=("B","G","W","K")
SCHEMAS=(
    ((((0,X),Y),Z),(X,(Y,Z))),
    (((1,X),Y),(Y,(X,Y))),
    (((2,X),Y),((X,Y),Y)),
    (((3,X),Y),X))
B,G,W,K=range(4)
T=((B,G),K);D=((B,B),T);C=((B,(T,D)),D)
S=((B,(B,W)),((B,C),(B,B)))
GOALS=[(((K,X),Y),X),((((S,X),Y),Z),((X,Z),(Y,Z)))]


def names(t):
    if type(t) is int:return {t}
    if V.is_var(t):return set()
    return names(t[0])|names(t[1])


def replace(t,env):
    if type(t) is int:return env.get(t,t)
    if V.is_var(t):return t
    return replace(t[0],env),replace(t[1],env)


def options(key):
    lr=V.parse_key(key)
    if not V.tvars(lr[0]) or not V.tvars(lr[1]):return
    for slot in (0,1):
        t,r=lr[slot],lr[1-slot];head=t;args=[]
        while V.is_app(head) and V.is_var(head[1]):
            args.insert(0,head[1]);head=head[0]
        if V.tvars(head) or len(args)!=len(set(args)) or len(args) not in (2,3):continue
        for j,(a,b) in enumerate(SCHEMAS):
            if len(args)!=len(V.tvars(a)) or (j!=K and type(head) is not int):continue
            env=dict(enumerate(args))
            if V.subst(b,env)==r and V.subst(replace(a,{j:head}),env)==t:
                yield j,head,slot


def inventory(keys,origin):
    groups=[[] for _ in SCHEMAS]
    for key in sorted(keys):
        for j,h,slot in options(key):
            groups[j].append((V.size(h),origin[key][0],key,slot,h))
    return [sorted(g) for g in groups]


def choose(groups):
    for opt in product(*groups):
        support=[names(x[-1]) for x in opt]
        if sum(map(len,support))==len(set.union(*support)):return opt


def walk(t,path=()):
    yield path,t
    if V.is_app(t):
        yield from walk(t[0],path+(0,))
        yield from walk(t[1],path+(1,))


def abstract_step(t):
    for path,node in walk(t):
        for j,(p,q) in enumerate(SCHEMAS):
            env={}
            if V.match(p,node,env):return j,path,V.put_at(t,path,V.subst(q,env))
    raise ValueError("cannot derive goal")


def derive(chosen):
    env={j:opt[-1] for j,opt in enumerate(chosen)}
    proof=[]
    for start,goal in GOALS:
        row={"from":V.J(replace(start,env)),"to":V.J(replace(goal,env)),"steps":[]}
        t=start
        while t!=goal:
            j,path,next_t=abstract_step(t)
            _,_,key,side,h=chosen[j];p,q=V.parse_key(key)[::1 if side==0 else -1]
            raw=replace(t,env);dst=replace(next_t,env);params={}
            need(V.match(p,V.get_at(raw,path),params) and V.put_at(raw,path,V.subst(q,params))==dst,
                 "macro not justified by the recorded identity")
            row["steps"].append([j,list(path),V.J(dst)])
            need(len(row["steps"])<=100,"cyclic demonstration")
            t=next_t
        proof.append(row)
    return proof


def normal(a,t):
    """Keep different free slots. Referee.run fills them all, so use full here."""
    try:
        f=a.m.normal(t,budget=a.sl)
        g=Referee(a.sr).full(L.lower(t,a.values))
        need(f==g,"different open normal forms")
        return f
    except (Bound,Censored,RecursionError):return None


def values(a):
    k=a.k
    need(a.ids[k:]==(0,1),"missing primitives")
    return {"I":((k+1,k),k),"K":k,"S":k+1}


def change_check(a,old,target,change):
    for l,r in old:
        need(not (names(l)|names(r))&change.keys(),"not syntactically preserved")
    l,r=target
    x,y=[normal(a,replace(t,change)) for t in (l,r)]
    if x is None or y is None or x==y:return None
    return [x,y]


def witness(a,chosen):
    heads={j:r[-1] for j,r in enumerate(chosen)}
    parents=[V.parse_key(q[2]) for q in chosen]
    need(all(normal(a,l)==normal(a,r) is not None for l,r in parents),"invalid premises")
    proof=derive(chosen);challenges=[]
    for n,(l,r) in enumerate(GOALS):
        need(normal(a,replace(l,heads))==normal(a,replace(r,heads)) is not None,"primitive open disagreement")
        need(normal(a,replace([K,S][n],heads))==[L.K,L.S][n],"hidden wrong primitive")
    for j in range(4):
        remaining=parents[:j]+parents[j+1:]
        goal=[replace(t,heads) for t in GOALS[int(j!=K)]]
        item=None
        for label,v in values(a).items():
            modified={m:v for m in names(heads[j])}
            pair=change_check(a,remaining,goal,modified)
            if pair:
                need(change_check(a,remaining,parents[j],modified),"target failed but premise unchanged")
                item=[ROLES[j],sorted(modified),label,pair];break
        challenges.append(item)
    return {"sources":[[key,born,slot,V.J(h)] for _,born,key,slot,h in chosen],"proof":proof,
            "countermodels":challenges,"indispensable_for_this_demonstration":all(challenges)}
