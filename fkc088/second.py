"""Equational certificate checks without the synthesizer's rewrite functions."""
from itertools import product
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need

X,Y,Z=(("V",i) for i in range(3))
ALT={"I":("L",("B",0)),"K":L.K,"S":L.S}


def support(t):
    todo=[t];out=set()
    while todo:
        x=todo.pop()
        if type(x) is int:out.add(x)
        elif V.is_app(x):todo.extend(x)
    return out


def literal(keys,ages):
    choices=[[] for _ in range(4)]
    for k in keys:
        pair=V.parse_key(k)
        for side in (0,1):
            t=pair[side];u=pair[1-side]
            if not (V.is_app(t) and V.is_app(t[0]) and V.is_var(t[1]) and V.is_var(t[0][1])):continue
            h=t[0][0];a=t[0][1];b=t[1]
            if a==b:continue
            if V.is_app(h) and type(h[0]) is int and V.is_var(h[1]) and h[1] not in (a,b) and u==(h[1],(a,b)):
                choices[0].append((1,ages[k][0],k,side,h[0]))
            if type(h) is int and u==(b,(a,b)):choices[1].append((1,ages[k][0],k,side,h))
            if type(h) is int and u==((a,b),b):choices[2].append((1,ages[k][0],k,side,h))
            if not V.tvars(h) and u==a:choices[3].append((V.size(h),ages[k][0],k,side,h))
    return list(map(sorted,choices))


def disjoint(groups):
    found=None
    for x in product(*groups):
        used=set()
        for item in x:
            d=support(item[-1])
            if used&d:break
            used.update(d)
        else:
            if found is None or x<found:found=x
    return found


def match(pattern,value,env):
    work=[(pattern,value)]
    while work:
        u,v=work.pop()
        if type(u) is int:
            if u!=v:return False
        elif V.is_var(u):
            if env.setdefault(u,v)!=v:return False
        elif not V.is_app(v):return False
        else:work.extend(zip(u,v,strict=True))
    return True


def rewrite(source,result,path,key,which):
    need(type(which) is int and which in (0,1) and type(path) is list,"bad direction or position")
    for i in path:
        need(type(i) is int and i in (0,1) and V.is_app(source) and V.is_app(result) and source[1-i]==result[1-i],
             "context changed beyond the rewritten node")
        source=source[i];result=result[i]
    sides=V.parse_key(key);env={}
    need(match(sides[which],source,env) and match(sides[1-which],result,env),"not a joint instance of that equation")


def separate(a,retained,dropped,conclusion,changed,label,pair):
    need(changed and label in ALT and set(changed)<=set(range(a.k)) and
         not any(set(changed)&support(u) for sides in retained for u in sides),"not a protected assignment")
    vals=list(a.values)
    for i in changed:vals[i]=ALT[label]
    def solve(eq,table):return tuple(L.norm(L.lower(t,table)) for t in eq)
    for eq in [*retained,dropped,conclusion]:
        x,y=solve(eq,a.values);need(x==y,"not an actual true equality")
    for eq in retained:
        x,y=solve(eq,vals);need(x==y,"countermodel destroyed an assumption")
    x,y=solve(dropped,vals);need(x!=y,"omitted premise still satisfied")
    x,y=solve(conclusion,vals);need(x!=y and digest([x,y])==digest(pair),"negative certificate did not separate")
    return True


def verify_translation(a,expected,cert):
    need(len(cert["sources"])==len(expected)==4,"lost a premise")
    heads=[]
    for source,entry in zip(cert["sources"],expected,strict=True):
        k,age,side,raw=source;h=V.T(raw)
        need(entry==(V.size(h),age,k,side,h) and all(0<=i<a.k and a.ids[i]>=2 for i in support(h)),"another basis")
        heads.append(h)
    b,g,w,k=heads
    turn=((b,g),k);d=((b,b),turn);swap=((b,(turn,d)),d)
    sim=((b,(b,w)),((b,swap),(b,b)))
    goals=[(((k,X),Y),X),((((sim,X),Y),Z),((X,Z),(Y,Z)))]
    need(len(cert["proof"])==2 and len(cert["countermodels"])==4,"incomplete reconstruction")
    for rec,(x,y) in zip(cert["proof"],goals,strict=True):
        need(V.T(rec["from"])==x and V.T(rec["to"])==y and 1<=len(rec["steps"])<=100,"goal reversal")
        for j,path,next_t in rec["steps"]:
            need(type(j) is int and 0<=j<4,"unknown premise")
            z=V.T(next_t);key,_,side,_=cert["sources"][j]
            rewrite(x,z,path,key,side);x=z
        need(x==y,"incomplete derivation")
    parents=[V.parse_key(q[0]) for q in cert["sources"]]
    for j,c in enumerate(cert["countermodels"]):
        if c is None:continue
        role,changed,label,pair=c
        need(role=="BGWK"[j] and set(changed)==support(heads[j]),"wrong source assignment")
        separate(a,parents[:j]+parents[j+1:],parents[j],goals[int(j!=3)],changed,label,pair)
    need(cert["indispensable_for_this_demonstration"]==all(cert["countermodels"]),"miscounted premises")
    return bool(all(cert["countermodels"]))
