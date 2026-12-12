"""A finite brute-force oracle for unknown-root rewrites, not learner data."""
from collections import Counter
from itertools import product
from fkc045 import verify as V
from fkc053.verify import need
from fkc075.solver import X,Y
from .root import alternate,build


def brute(pair,side,table):
    pattern=pair[side];opposite=pair[1-side]
    domain=sorted(V.tvars(pattern)|V.tvars(opposite))
    def value(t):
        if type(t) is int:return t
        if V.is_var(t):return env[t[1]]
        return table.get((value(t[0]),value(t[1])))
    facts=set()
    for xs in product(range(4),repeat=len(domain)):
        env=dict(zip(domain,xs,strict=True))
        a,b,c=map(value,(*pattern,opposite))
        if None not in (a,b,c):facts.add(((a,b),c))
    return facts


def controls():
    out=Counter()
    patterns=(((X,0),(0,X)),((X,1),X),((X,X),Y),(((1,X),Y),((X,2),Y)),((X,(2,Y)),(Y,X)),((1,2),(3,0)),
              (((3,3),X),(0,X)),(((X,2),(Y,2)),(X,Y)),(((2,Y),X),(2,(X,X))))
    for rows in [[],[(1,0,0),(2,0,0),(2,2,1),(1,3,0),(3,2,2),(2,3,None)],[(3,1,1),(3,0,0),(2,1,0),(2,3,0),(0,0,0)]]:
        tab={(f,a):r for f,a,r in rows if r is not None}
        keys=[V.key(*t) for t in patterns];g,T,bank=build(list(range(4)),rows,keys)
        for h in bank:
            if h.key not in keys:continue
            compare=brute(patterns[keys.index(h.key)],h.side,tab)
            for a,b in product(range(4),repeat=2):
                if (a,b) in tab:continue
                for c in range(4):
                    z=alternate([h],g,T,((a,b),c),2000)
                    expected=((a,b),c) in compare
                    need(z["status"]==("ALTERNATIVE" if expected else "NO_ALTERNATIVE"),"oracle mismatch")
                    out["total"]+=1;out[z["status"]]+=1
                    out["right_to_left_hits"]+=int(expected and h.side==1)
                    out["literal_missing_root_hits"]+=int(expected and h.key==keys[5])
        need(alternate(bank,g,T,((0,2),1),0)["status"]=="CENSORED","missing fuel denial")
        out["bound"]+=1
    need(min(out[k] for k in ("right_to_left_hits","literal_missing_root_hits","ALTERNATIVE","NO_ALTERNATIVE"))>0,
         "insufficient direct controls")
    return dict(out)


if __name__=="__main__":print(controls(),flush=True)
