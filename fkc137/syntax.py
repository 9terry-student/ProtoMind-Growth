"""Canonical syntax, literal containment and prior-occurrence checks only."""
from hashlib import sha256
from collections import defaultdict

def shape(key):
    # Independent iterative re-expression for chronological identity comparison.
    work=[("visit",["L",key[0],key[1]],0)];out=[]
    while work:
        tag,x,b=work.pop()
        if tag=="fold":
            r=out.pop();out.append((out.pop(),r))
        elif tag=="bind":
            for j in range(x):out.append((out.pop(),))
        elif type(x)is int:
            assert 0<=x<b
            out.append(b-x-1)
        elif x[0]=="L":
            work.append(("bind",x[1],0));work.append(("visit",x[2],b+x[1]))
        else:
            assert len(x)==2 and x[0]!="D"
            work.extend((("fold",None,0),("visit",x[1],b),("visit",x[0],b)))
    assert len(out)==1
    return out[0]

def signature(tree):
    jobs=[tree];d=sha256()
    while jobs:
        u=jobs.pop()
        if isinstance(u,int):d.update(("%d;"%u).encode())
        else:
            d.update(b"L"if len(u)==1 else b"A")
            if len(u)==2:jobs.append(u[1])
            jobs.append(u[0])
    return d.hexdigest()

def nested(shapes,ids):
    # Every candidate key here is closed. A syntactically equal relative
    # subtree of an earlier key is therefore closed at that earlier location.
    targets=defaultdict(list)
    for k in ids:targets[shapes[k]].append(k)
    found={}
    for i,tree in enumerate(shapes):
        if not targets:break
        jobs=[(tree,"")]
        while jobs:
            u,address=jobs.pop()
            if isinstance(u,int):continue
            if u in targets:
                for future in targets.pop(u):
                    if i<future:found[future]=[i,address]
            jobs.extend((j,address+str(k))for k,j in enumerate(u))
    return found


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _tokens(tree):
    """Preorder with negative constructor arities and nonnegative variables."""
    pending = [tree]
    while pending:
        node = pending.pop()
        if type(node) is int:
            _require(node >= 0, "negative relative variable")
            yield node
        else:
            _require(type(node) is tuple and len(node) in (1, 2), "invalid shape")
            yield -len(node)
            pending.extend(reversed(node))


def _occurrences(source, result):
    # Every token starts a node, and a complete arity-coded tree is
    # self-delimiting. Exact substring matches are therefore exactly the
    # literal node occurrences, including positions with equal contents.
    # Use a failure table to avoid recursive comparison on deep binder runs.
    pattern = list(_tokens(source))
    failure = [0] * len(pattern)
    i = 0
    for j in range(1, len(pattern)):
        while i and pattern[i] != pattern[j]:
            i = failure[i - 1]
        i += int(pattern[i] == pattern[j])
        failure[j] = i
    i = count = 0
    for token in _tokens(result):
        while i and pattern[i] != token:
            i = failure[i - 1]
        i += int(pattern[i] == token)
        if i == len(pattern):
            count += 1
            i = failure[i - 1]
    return count


def contains(tree,part):
    return _occurrences(part,tree)>0
