"""Independent finite substitutions plus forward congruence closure on small synthetic tables."""
from itertools import product
from collections import Counter
from fkc045 import verify as V
from fkc053.verify import need
from .solver import Ground,Reverse,X,Y
from .constraints import Tables,Network


def states(x):
    yield x
    if V.is_app(x):
        for u in x:yield from states(u)


def brute(pattern,target,rows,n):
    """Every surviving open binding is a target subtree; all other bindings are entities."""
    edges={(f,a):r for f,a,r in rows if r is not None}
    def op(x,y):return edges.get((x,y),(x,y))
    values=set(range(n))
    for t in target:values.update(states(t))
    variables=sorted(V.tvars(pattern[0])|V.tvars(pattern[1]))
    def eval0(t,bindings):
        if V.is_var(t):return bindings[t[1]]
        if type(t) is int:return t
        return op(eval0(t[0],bindings),eval0(t[1],bindings))
    pairs=set()
    for assignment in product(values,repeat=len(variables)):
        env=dict(zip(variables,assignment))
        q=tuple(eval0(t,env) for t in pattern)
        if set(q)<=values:pairs.add(q)
    seen=set(pairs);wave=pairs.copy()
    while wave:
        if target in wave or target[::-1] in wave:return True
        later=set()
        for a,b in wave:
            for c in values:
                for q in ((op(a,c),op(b,c)),(op(c,a),op(c,b))):
                    if q[0] in values and q[1] in values and q not in seen:later.add(q)
        wave=later;seen.update(later)
    return False


def controls():
    tables=[[],[(0,1,2),(2,3,4),(1,0,4),(2,0,3),(4,0,4),(3,0,0),(0,4,0),(2,4,None)],
            [(0,0,0),(0,2,2),(2,0,2),(1,2,0),(1,0,4),(2,1,4),(0,1,3),(2,3,4)]]
    patterns=[(((0,X),Y),X),((X,0),(X,Y)),((0,X),(1,X)),((X,X),X),(X,(X,Y)),((X,3),Y),
              (((0,1),X),((1,0),X)),(3,2),((X,(1,Y)),((Y,1),X)),((0,(1,X)),X),
              (((1,X),3),(X,0)),(((4,4),X),(3,X))]
    targets=[((2,Y),1),(1,(2,Y)),((2,Y),3),(4,(1,Y)),((X,1),X),((X,(2,Y)),(X,1)),((0,X),(1,X)),
             (((0,X),2),((1,X),2)),(((2,X),Y),((4,X),Y)),(X,(Y,X)),(X,(X,X)),
             ((X,3),(X,2)),((X,3),(X,4)),(((X,3),Y),((X,2),Y)),((2,X),4),
             ((X,0),4),((1,(X,2)),(1,(X,0))),(((X,0),Y),((X,4),Y))]
    counts=Counter()
    for rows in tables:
        g=Ground(range(5),rows);tb=Tables(range(5),rows)
        for p in patterns:
            k=V.key(*p);p1=g.formula(k);p2=tb.pair(k)
            for target in targets:
                h=V.key(*target);t1=g.formula(h);t2=tb.pair(h)
                ref=brute(p,target,rows,5)
                left=Reverse(g,200000).search([(k,p1)],t1)
                right=Network(tb,200000).search([(k,p2)],t2)
                need(left["status"]==right["status"]==("HIT" if ref else "NO_HIT"),
                     "synthetic oracle mismatch "+str((k,h,ref,left,right)))
                counts[left["status"]]+=1
                if left.get("context"):counts["proper_context"]+=1
                if left.get("reverse"):counts["reversed"]+=1
                if not ref:need(left["contexts"]==right["contexts"],"reachability disagreement")
                counts["total"]+=1
        for impl,bank,target in [(Reverse(g,0),[("dummy",g.formula("v0==(v0,v0)"))],g.formula("(1,v0)==v0")),
                                 (Network(tb,0),[("dummy",tb.pair("v0==(v0,v0)"))],tb.pair("(1,v0)==v0"))]:
            need(impl.search(bank,target)["status"]=="CENSORED","missing bound")
            counts["limit_controls"]+=1
    need(counts["total"]==len(patterns)*len(targets)*len(tables) and min(counts[k] for k in ("HIT","NO_HIT","proper_context","reversed"))>0,
         "insufficient synthetic coverage")
    return dict(counts)


if __name__=="__main__":print(controls(),flush=True)
