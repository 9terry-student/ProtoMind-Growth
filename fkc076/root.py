"""Direct outer-edge explanations. Never collapse the unknown root itself."""
from dataclasses import dataclass
from fkc045 import verify as V
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc075.solver import Ground,Reverse,FOUNDATION,Limit
from fkc075.constraints import Tables,Network,Bound


@dataclass(frozen=True)
class Directed:
    key:str
    side:int
    inverse:tuple
    constraint:tuple


def signed(t):
    if type(t) is int:return t
    if V.is_var(t):return -1-t[1]
    a,b=map(signed,t)
    if a is None or b is None or type(a) is type(b) is int and a>=0 and b>=0:
        return None
    return (a,b)


def directions(key,g,tab):
    """Two parsers. Preserve immediate children and use receipts only *below* root."""
    base=key in FOUNDATION
    if base:
        raw=FOUNDATION[key];second=tab.pair(key)
    else:
        raw=V.parse_key(key);second=tuple(map(L.tree,L.parse_eq(key)))
    for side in (0,1):
        a,b=raw[side],raw[1-side];c,d=second[side],second[1-side]
        if not V.is_app(a):
            need(not isinstance(c,tuple) if base else type(c) is int or L.var(c),"application test mismatch")
            continue
        first=(*a,b) if base else tuple(g.compile(x) for x in (*a,b))
        net=(*c,d) if base else tuple(tab.simplify(x) for x in (*c,d))
        need(tuple(map(signed,first))==net,"different root components, closed islands or variable labels")
        yield Directed(key,side,first,net)


def explanatory_hit(rev,pattern,row):
    mapping=rev.solve(pattern,row)
    if mapping is None:return None
    need(all(type(v) is int and v>=0 for v in mapping.values()),"unlicensed direct binding")
    def build(q):
        if type(q) is int:return q
        if V.is_var(q):return mapping[q[1]]
        a,b=build(q[0]),build(q[1])
        return rev.g.forward[a,b]
    need(tuple(map(build,pattern))==row,"bad inverse ground witness")
    return {str(k):v for k,v in sorted(mapping.items())}


def alternate(bank,g,tab,target,limit):
    """Two complete search procedures for exactly the same directed single-root rewrite."""
    inv=Reverse(g,limit);net=Network(tab,limit)
    (f,a),r=target
    need((f,a) not in g.forward and (f,a) not in tab.edges and type(r) is int,"not a successful prediction for a missing edge")
    n=0;left=right=None
    try:
        for h in bank:
            n+=1
            left=explanatory_hit(inv,h.inverse,(f,a,r))
            right=net.accepts(((h.constraint[0],h.constraint[1]),h.constraint[2]),target) if None not in h.constraint else False
            need((left is not None)==right,"constraint/direct inverse disagreement")
            if right:return {"status":"ALTERNATIVE","checked_orientations":n,"law":h.key,"side":h.side,"witness":left,
                             "inverse_cost":inv.work,"constraint_cost":net.n}
    except (Bound,Limit,RecursionError) as e:
        return {"status":"CENSORED","at_orientation":n,"inverse_cost":inv.work,"constraint_cost":net.n,
                "reason":type(e).__name__}
    need(n==len(bank),"incomplete orientation coverage")
    return {"status":"NO_ALTERNATIVE","checked_orientations":n,"inverse_cost":inv.work,"constraint_cost":net.n}


def direct(rule,g,tab,target,limit,binding):
    (f,a),r=target
    inv=Reverse(g,limit);net=Network(tab,limit)
    witness=explanatory_hit(inv,rule.inverse,(f,a,r))
    need(None not in rule.constraint and witness is not None and
         net.accepts(((rule.constraint[0],rule.constraint[1]),rule.constraint[2]),target),"missing direct target witness")
    need(tuple(g.apply(t,binding) for t in rule.inverse)==(f,a,r),"registered literal assignment does not recover edge")
    return {"assignment":{str(i):v for i,v in binding.items()},"inverse_confirmed_assignment":witness,
            "inverse_cost":inv.work,"constraint_cost":net.n}


def build(ids,rows,keys):
    g=Ground(ids,rows);tab=Tables(ids,rows)
    ordered=[*FOUNDATION,*sorted(keys)]
    return g,tab,[q for k in ordered for q in directions(k,g,tab)]
