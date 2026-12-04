"""Construct higher-arity table candidates from overlapping identification minors."""
from itertools import product


def maps(small, large):
    """Restricted-growth coding for surjective identifications, up to relabeling."""
    def extend(prefix):
        if len(prefix)==large:
            if max(prefix)+1==small:
                yield prefix
            return
        for j in range(min(small,max(prefix)+2)):
            yield from extend(prefix+(j,))
    return list(extend((0,)))


def slots(k,small,large):
    views=maps(small,large)
    inner=list(product(range(k),repeat=small))
    index={p:i for i,p in enumerate(product(range(k),repeat=large))}
    return views,[tuple(index[tuple(t[j] for j in f)] for t in inner) for f in views]


def compatible(minors, scopes, max_results):
    """Solve exact agreement constraints on the intersections of views."""
    size=len(scopes)
    full=(1<<len(minors))-1
    constraints={}
    reverse=[{v:i for i,v in enumerate(mapping)} for mapping in scopes]
    for i in range(size):
        for j in range(size):
            if i==j:
                continue
            common=sorted(reverse[i].keys() & reverse[j].keys())
            refs={}
            for n,term in enumerate(minors):
                key=tuple(term[reverse[j][p]] for p in common)
                refs[key]=refs.get(key,0)|(1<<n)
            constraints[i,j]=[refs.get(tuple(term[reverse[i][p]] for p in common),0) for term in minors]

    results=[]
    picks=[None]*size
    visits=0

    def search(pending):
        nonlocal visits
        visits+=1
        if not pending:
            results.append(tuple(picks))
            return
        i=min(pending,key=lambda j:(pending[j].bit_count(),j))
        m=pending[i]
        while m and len(results)<max_results:
            bit=m&-m
            option=bit.bit_length()-1
            m^=bit
            picks[i]=option
            after={j:f & constraints[i,j][option] for j,f in pending.items() if i!=j}
            if all(after.values()):
                search(after)
        picks[i]=None

    search({i:full for i in range(size)})
    return results,visits,len(results)<max_results


def glued(signature, minors, scopes, count):
    table=[None]*count
    for j, mapping in zip(signature,scopes,strict=True):
        for point,x in zip(mapping,minors[j],strict=True):
            if table[point] is not None and table[point]!=x:
                raise ValueError("A purported family has inconsistent overlaps")
            table[point]=x
    if None in table:
        raise ValueError("Some arguments have no ternary view")
    return tuple(table)
