"""Infer a pointwise action representation from witnessed term behavior."""
from itertools import product


def oriented(k,raw,side):
    a = tuple(map(int,raw))
    return a if side==0 else tuple(a[b*k+x] for x in range(k) for b in range(k))


def anchor(body,side):
    if isinstance(body,int):
        return body
    return anchor(body[side+1],side)


def observed(k,source,side):
    grid = list(product(range(k),repeat=source["arity"]))
    cells = [{a} for a in range(k)]
    for row in source["operators"]:
        head = anchor(row["body"],side)
        for point,value in zip(grid,row["table"],strict=True):
            cells[point[head]].add(value)
    return [sorted(values) for values in cells]


def from_primitive(k,h):
    fibers = []
    for a in range(k):
        seen = {a}
        while True:
            reach = seen | {h[u*k+b] for u in seen for b in range(k)}
            if reach==seen:
                break
            seen = reach
        fibers.append(sorted(seen))
    return fibers


def learn(k,h,fibers):
    abstract,source = {},{}
    facts = 0

    def fit(u,e,result,witness):
        pair = (u,e)
        if pair in abstract and abstract[pair]!=result:
            return {"reason":"conflicting_action","pair":pair,
                    "first":source[pair],"second":witness,
                    "outputs":[abstract[pair],result],"facts":facts}
        abstract[pair] = result
        source.setdefault(pair,witness)
        return None

    for a,domain in enumerate(fibers):
        for u in domain:
            conflict = fit(u,a,u,[a,u,None])
            if conflict:
                return conflict
            for b in range(k):
                e,v = h[a*k+b],h[u*k+b]
                facts += 1
                if v not in domain:
                    return {"reason":"fiber_escape","witness":[a,u,b,v],"facts":facts}
                conflict = fit(u,e,v,[a,u,b])
                if conflict:
                    return conflict

    checks = 0
    for a,domain in enumerate(fibers):
        for u,v in product(domain,repeat=2):
            if (u,v) not in abstract or abstract[u,v] not in domain:
                return {"reason":"undefined_or_nonclosed_merge","witness":[a,u,v],"facts":facts}
        for u in domain:
            if abstract[u,a]!=u or abstract[a,u]!=u or abstract[u,u]!=u:
                return {"reason":"neutral_or_idempotent_failed","witness":[a,u],"facts":facts}
        for u,v,w in product(domain,repeat=3):
            checks += 1
            if abstract[u,v]!=abstract[v,u] or abstract[abstract[u,v],w]!=abstract[u,abstract[v,w]]:
                return {"reason":"commutation_or_association_failed","witness":[a,u,v,w],"facts":facts}
    return {"reason":"certified","facts":facts,"law_triples":checks,
            "merge":[abstract.get((a,b)) for a,b in product(range(k),repeat=2)]}


def discover(k,table,source=None,empty=False):
    found = []
    for side in (0,1):
        h = oriented(k,table,side)
        if empty:
            fibers = [[a] for a in range(k)]
        elif source is not None:
            fibers = observed(k,source,side)
        else:
            fibers = from_primitive(k,h)
        found.append({"anchor_side":side,"fibers":fibers,"proof":learn(k,h,fibers)})
    return found
