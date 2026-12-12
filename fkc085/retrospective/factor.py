"""Finite observed alphabets, unbounded compositions. All contexts over one free label."""
from functools import lru_cache
from fkc047.observe import digest
from fkc053.verify import need
from fkc085.algebra import HOLE,classify,insert,occurrences,size


def tup(t):
    return tuple(map(tup,t)) if type(t) in (list,tuple) else t


def scoped(t,d=0):
    if t[0]=="F":return t==HOLE
    if t[0]=="B":return 0<=t[1]<d
    return all(scoped(x,d+(t[0]=="L")) for x in t[1:])


def contains(t,z):
    return t==z or (t[0] in ("L","A") and any(contains(u,z) for u in t[1:]))


def peel(v,part):
    """Return the unique prefix if part is a right factor, None otherwise."""
    if v==part:return HOLE
    if v[0]=="F":return None
    if v[0]=="B":return v
    children=tuple(peel(u,part) for u in v[1:])
    return (v[0],*children) if None not in children else None


def combined(parts):
    q=HOLE
    for t in reversed(parts):q=insert(t,q)
    return q


@lru_cache(maxsize=24000)
def factor(h):
    if h==HOLE:return ()
    need(scoped(h) and classify(h)=="CLOSED_GROWTH","not passive")
    # Every possible suffix must contain the leftmost surviving free variable.
    # Pick the shortest common suffix, hence an atom.
    path=[];v=h
    while v!=HOLE:
        path.append(v);v=next(u for u in v[1:] if occurrences(u))
    for s in reversed(path):
        if not scoped(s):continue
        prefix=peel(h,s)
        if prefix is None:continue
        need(insert(prefix,s)==h and classify(s)=="CLOSED_GROWTH","bad suffix")
        result=factor(prefix)+(s,)
        need(combined(result)==h,"factor recovery")
        return result
    raise ValueError("no nonempty suffix")


def marker(probes,H,J):
    return next((i for i,a in probes if not contains(H,a) and not contains(J,a)),None)


def commute(left,right):
    return left+right==right+left


def reverse_order(h,a):
    """Closed marker readout: recover *all* grafts, leaving unrelated nodes intact."""
    if h==a:return HOLE
    if h[0] in ("F","B"):return h
    return (h[0],*(reverse_order(v,a) for v in h[1:]))


def joined_code(left,right):
    F,G=(factor(v) for v in (left,right))
    need(not commute(F,G),"not free")
    return [list(map(digest,a)) for a in (F,G)]
