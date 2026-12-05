"""Use induced local constraints to compare generative term families."""
from itertools import combinations,product
from random import Random

from .completion import BinaryModel
from .source import P


def structure(term,side):
    if isinstance(term,int):
        return term,set()
    h,left = structure(term[side+1],side)
    g,right = structure(term[2-side],side)
    return h,left|right|{(h,g)}


def expression(rng,rank,n):
    if n==0:
        return rng.randrange(rank)
    lower = rng.randrange(n)
    return [0,expression(rng,rank,lower),expression(rng,rank,n-1-lower)]


def reachable(root,edges):
    parents = {root:None}
    agenda = [root]
    for v in agenda:
        for x,y in sorted(edges):
            if x==v and y not in parents:
                parents[y] = v
                agenda.append(y)
    return parents


def rebuild(root,edges,side):
    parents = reachable(root,edges)

    def term(v):
        p = v
        for a,b in sorted(edges):
            if a==v:
                q = term(b) if parents[b]==v else b
                p = [0,p,q] if side==0 else [0,q,p]
        return p

    return term(root)


def challenges(rank,seed,side):
    rng = Random(seed)
    made = []
    m = P["pairs_per_kind"]

    def draw():
        return expression(rng,rank,rng.randint(P["min_nodes"],P["max_nodes"]))

    for _ in range(m):
        made.append({"kind":"independent","left":draw(),"right":draw()})
    for _ in range(P["edit_attempt_cap"]):
        original = draw()
        head,edges = structure(original,side)
        vertices = {head}|{v for e in edges for v in e}
        toggled = rng.choice(list(product(sorted(vertices),repeat=2)))
        changed = edges ^ {toggled}
        if ({head}|{v for e in changed for v in e})!=vertices:
            continue
        if set(reachable(head,changed))!=vertices:
            continue
        made.append({"kind":"edit","left":original,"right":rebuild(head,changed,side),"toggled":toggled})
        if len(made)==2*m:
            return made
    raise ValueError("Challenge edits exhausted the sampling budget")


def compile_term(term,rank,k,learned):
    head,edges = structure(term,learned["side"])
    active = set(learned["active"])
    allowed = {tuple(row) for row in learned["rows"]}
    used = {head} | {v for edge in edges for v in edge}
    domains = [active.copy() if x in used else set(range(k)) for x in range(rank)]
    for u,v in edges:
        if u==v:
            domains[u] &= {x for x,y in allowed if x==y}
    relations = {}
    for i,j in combinations(range(rank),2):
        relations[i,j] = {(x,y) for x,y in product(domains[i],domains[j])
                          if ((i,j) not in edges or (x,y) in allowed) and
                             ((j,i) not in edges or (y,x) in allowed)}
    return head,BinaryModel(domains,relations)


def witness_difference(a,b,signature_a,signature_b):
    ua,pa = signature_a
    ub,pb = signature_b
    for i,(x,y) in enumerate(zip(ua,ub,strict=True)):
        if x-y:
            return a.complete({i:min(x-y)})
    for (i,j),rows in pa.items():
        gone = rows-pb[i,j]
        if gone:
            x,y = min(gone)
            return a.complete({i:x,j:y})
    return None


def compare(pair,rank,k,theory):
    h,left = compile_term(pair["left"],rank,k,theory)
    j,right = compile_term(pair["right"],rank,k,theory)
    x,y = left.canonical(),right.canonical()
    ab = witness_difference(left,right,x,y)
    ba = witness_difference(right,left,y,x)
    witness = ab if ab is not None else ba
    cause = "support" if witness is not None else None
    if witness is None and h!=j:
        i,l = sorted((h,j))
        unequal = [(a,b) for a,b in x[1][i,l] if a!=b]
        if unequal:
            a,b = min(unequal)
            witness = left.complete({i:a,l:b})
            cause = "head_output"
    return {"left_implies_right":ab is None,"right_implies_left":ba is None,
            "equal":witness is None,"left_counterexample":ab,"right_counterexample":ba,
            "difference":witness,"difference_kind":cause,
            "heads":[h,j],"fill_values":[left.defaults,right.defaults]}
