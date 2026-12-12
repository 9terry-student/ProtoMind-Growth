"""Independent parsing, suffix divisibility and immediate word relation."""
from functools import lru_cache
from fkc053.verify import need
from fkc085.checks import syntax

X=("F",0)


def pack(tree):
    prefix=[];pending=[tree]
    while pending:
        item=pending.pop();tag=item[0]
        if tag in ("A","L"):
            prefix.append(tag);pending.extend(reversed(item[1:]))
        else:prefix.append(item[1] if tag=="B" else "x")
    return tuple(prefix)


def intact(t):
    pos=0;depths=[0]
    for u in t:
        if not depths:return False
        depth=depths.pop();pos+=1
        if u=="A":depths.extend((depth,depth))
        elif u=="L":depths.append(depth+1)
        elif u!="x" and not (type(u) is int and 0<=u<depth):return False
    return not depths


def run(s,t):
    return tuple(u for c in s for u in (t if c=="x" else (c,)))


def slice_at(s,i):
    rest=1;start=i
    while rest:
        rest+=int(s[i]=="A")-int(s[i] not in ("A","L"));i+=1
    return s[start:i]


@lru_cache(maxsize=24000)
def divided(word):
    """Test all distinct scoped subterms starting at a lambda. Split by the longest proper suffix."""
    need(intact(word) and "x" in word,"bad word")
    if word==("x",):return ()
    suffixes=set()
    for j,s in enumerate(word):
        if j and s=="L":
            z=slice_at(word,j)
            if "x" in z and intact(z):suffixes.add(z)
    for q in sorted(suffixes,key=lambda a:-len(a)):
        i=0;other=[]
        while i<len(word):
            if word[i:i+len(q)]==q:other.append("x");i+=len(q)
            elif word[i]=="x":break
            else:other.append(word[i]);i+=1
        if i==len(word):
            other=tuple(other)
            need(intact(other) and run(other,q)==word,"bad factor")
            return divided(other)+divided(q)
    return (word,)


def compare(f,atoms):
    s=pack(f)
    need(syntax(f)[0]=="CLOSED_GROWTH" and divided(s)==tuple(map(pack,atoms)),"different atomic decompositions")
    return True


def noncommuting(F,G):
    # The words commute iff both are powers of the same shortest repeated block.
    def root(t):
        for n in range(1,len(t)+1):
            if not len(t)%n and t[:n]*(len(t)//n)==t:return t[:n]
    return root(F)!=root(G)
