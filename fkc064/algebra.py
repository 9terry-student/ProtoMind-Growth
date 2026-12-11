"""Exact schematic substitution in applicative syntax, independent of native learning."""
from functools import lru_cache
from fkc045 import verify as V
from fkc046.run import blob
from fkc053 import lambda_check as L
from fkc053.verify import equation


def alias_map(keys):
    first={}
    return tuple(first.setdefault(blob(k),i) for i,k in enumerate(keys))


def occurs_variable(t):
    return type(t) is tuple and (t[0]=="V" or occurs_variable(t[0]) or occurs_variable(t[1]))


def replace_aliases(t,aliases):
    if type(t) is int:
        return aliases[t]
    if t[0]=="V":
        return t
    return replace_aliases(t[0],aliases),replace_aliases(t[1],aliases)


def expression(key,aliases):
    return tuple(replace_aliases(V.T(x),aliases) for x in equation(key))


@lru_cache(maxsize=180_000)
def match(pattern,target):
    """One substitution for both sides; target variables are literal subtree labels."""
    for flip,pair in ((False,target),(True,target[::-1])):
        given={}
        def descend(a,b):
            if type(a) is int:
                return type(b) is int and a==b
            if a[0]=="V":
                return given.setdefault(a[1],b)==b
            return type(b) is tuple and b[0]!="V" and descend(a[0],b[0]) and descend(a[1],b[1])
        if descend(pattern[0],pair[0]) and descend(pattern[1],pair[1]):
            return flip,tuple(sorted(given.items()))
    return None


def independent_has(pattern,target):
    """Independent iterative constraint checker for positive witnesses and all baseline exclusions."""
    for x,y in (target,target[::-1]):
        agenda=[(pattern[1],y),(pattern[0],x)]
        store={}
        while agenda:
            a,b=agenda.pop()
            if isinstance(a,int):
                if not isinstance(b,int) or a!=b:
                    break
                continue
            if a[0]=="V":
                old=store.get(a[1])
                if old is not None and old!=b:
                    break
                store[a[1]]=b
                continue
            if not isinstance(b,tuple) or b[0]=="V":
                break
            agenda.extend(zip(a,b))
        else:
            return True
    return False


def checked_application(pattern,target,witness):
    if witness is None:
        return False
    flip,table=witness
    m=dict(table)
    def g(t):
        if type(t) is int:
            return t
        if t[0]=="V":
            return m[t[1]]
        return (g(t[0]),g(t[1]))
    return len(table)==len(m) and tuple(map(g,pattern))==(target[::-1] if flip else target)


def encode(witness):
    if witness is None:
        return None
    flip,rows=witness
    return {"swapped_equality":flip,"subst":[[i,V.J(k)] for i,k in rows]}


def foundational(forms,aliases):
    """Represent literal S and K, if named, else use disjoint evaluator-only atoms."""
    x,y,z=("V",0),("V",1),("V",2)
    names=lambda v,missing: sorted({a for a,t in zip(aliases,forms,strict=True) if t==v}) or [missing]
    k=names(L.K,-1)
    s=names(L.S,-2)
    return tuple(
        [{"key":"S/K foundational K","period":0,"lane":"foundation","named_primitive":c>=0,"term":(((c,x),y),x)}
         for c in k]+
        [{"key":"S/K foundational S","period":0,"lane":"foundation","named_primitive":c>=0,"term":((((c,x),y),z),((x,z),(y,z)))}
         for c in s]
    )
