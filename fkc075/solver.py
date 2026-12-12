"""Inverse matching modulo the *known earlier* partial ground algebra.

This is an evaluator-only single-step exclusion. Open applications have no
reduction rule. An entity is allowed as a binding even when no short expression
over promoted tools is known, making the exclusion conservative.
"""
from collections import defaultdict,deque
from functools import lru_cache

from fkc045 import verify as V
from fkc053.verify import need

X,Y,Z=("V",0),("V",1),("V",2)
FOUNDATION={"base_K":(((0,X),Y),X),"base_S":((((1,X),Y),Z),((X,Z),(Y,Z)))}


class Limit(Exception):
    pass


class Ground:
    def __init__(self,ids,rows):
        self.ids=tuple(ids);self.forward={};self.pairs=defaultdict(list)
        self.index=(defaultdict(list),defaultdict(list))
        for f,a,r in rows:
            if r is None:continue
            need((f,a) not in self.forward,"duplicate positive pair")
            self.forward[f,a]=r;self.pairs[r].append((f,a))
            self.index[0][r,f].append((f,a));self.index[1][r,a].append((f,a))
        self.compile=lru_cache(maxsize=350000)(self._compile)

    def op(self,f,a):
        if type(f) is int and type(a) is int:return self.forward.get((f,a),(f,a))
        return (f,a)

    def _compile(self,t):
        if type(t) is int:
            if not 0<=t<len(self.ids):raise ValueError("tool unavailable at entry")
            return self.ids[t]
        if V.is_var(t):return t
        return self.op(self.compile(t[0]),self.compile(t[1]))

    def formula(self,key):
        if key in FOUNDATION:return FOUNDATION[key]
        return tuple(map(self.compile,V.parse_key(key)))

    def apply(self,t,env):
        if type(t) is int:return t
        if V.is_var(t):return env[t[1]]
        return self.op(self.apply(t[0],env),self.apply(t[1],env))


class Reverse:
    """Syntactic exterior first, then depth-first inverse lookup with shared bindings."""
    def __init__(self,g,bound):
        self.g=g;self.bound=bound;self.work=0

    def tick(self):
        self.work+=1
        if self.work>self.bound:raise Limit

    def predecessors(self,pair):
        """Enumerate possible one-hole inner equations including both-closed cycles."""
        pending=deque([(pair,())]);seen={pair}
        while pending:
            (a,b),trail=pending.popleft()
            yield (a,b),trail
            if V.is_var(a) or V.is_var(b):continue
            for hole in (0,1):
                other=1-hole
                lhs=(a,) if V.is_app(a) else self.g.pairs.get(a,())
                for la in lhs:
                    self.tick();same=la[other]
                    if V.is_app(b):
                        rhs=(b,) if b[other]==same else ()
                    else:rhs=self.g.index[other].get((b,same),())
                    for rb in rhs:
                        self.tick();next_pair=(la[hole],rb[hole])
                        if next_pair[0]==next_pair[1] or next_pair in seen:continue
                        seen.add(next_pair)
                        if len(seen)>4096:raise Limit
                        pending.append((next_pair,trail+((hole,same),)))

    def known(self,t,env):
        if type(t) is int:return t
        if V.is_var(t):return env.get(t[1])
        return None

    def derive(self,t,e,env):
        self.tick()
        if type(t) is int:
            if t==e:yield env
            return
        if V.is_var(t):
            if t[1] not in env:yield env|{t[1]:e}
            elif env[t[1]]==e:yield env
            return
        a,b=t;left=self.known(a,env);right=self.known(b,env)
        if left is not None and right is not None:
            if self.g.forward.get((left,right))==e:yield env
            return
        if left is not None:candidates=self.g.index[0].get((e,left),())
        elif right is not None:candidates=self.g.index[1].get((e,right),())
        else:candidates=self.g.pairs.get(e,())
        for f,x in candidates:
            self.tick()
            if a==b and f!=x:continue
            for q in self.derive(a,f,env):
                yield from self.derive(b,x,q)

    def solve(self,pattern,target):
        """An open output can only be a bound variable or the same application."""
        self.tick();fixed={};deferred=[];stack=list(zip(pattern,target))
        while stack:
            t,q=stack.pop()
            if type(t) is int:
                if t!=q:return None
            elif V.is_var(t):
                if fixed.setdefault(t[1],q)!=q:return None
            elif type(q) is int:deferred.append((t,q))
            elif V.is_var(q):return None
            else:stack.extend(zip(t,q))
        if not deferred:return fixed
        for t,q in deferred:
            if any(k in fixed and type(fixed[k]) is not int for k in V.tvars(t)):return None
        deferred.sort(key=lambda row:len(self.g.pairs.get(row[1],())))
        def visit(j,env):
            if j==len(deferred):return env
            t,q=deferred[j]
            for m in self.derive(t,q,env):
                result=visit(j+1,m)
                if result is not None:return result
            return None
        return visit(0,fixed)

    def search(self,bank,target):
        self.work=0;contexts=0;examined=0
        try:
            for q,trail in self.predecessors(target):
                contexts+=1
                for name,law in bank:
                    examined+=1
                    for reverse,view in ((False,q),(True,q[::-1])):
                        m=self.solve(law,view)
                        if m is None:continue
                        calculated=tuple(self.g.apply(t,m) for t in law)
                        need(calculated==view,"invalid recovered inverse substitution")
                        if reverse:calculated=calculated[::-1]
                        for hole,other in reversed(trail):
                            calculated=tuple(self.g.op(t,other) if hole==0 else self.g.op(other,t) for t in calculated)
                        need(calculated==target,"context did not reconstruct the actual target")
                        return {"status":"HIT","law":name,"work":self.work,"contexts":contexts,"laws_tried":examined,
                                "reverse":reverse,"substitution":{str(k):V.J(v) for k,v in m.items()},
                                "inner":list(map(V.J,q)),"context":[[i,V.J(x)] for i,x in trail]}
            return {"status":"NO_HIT","work":self.work,"contexts":contexts,"laws_tried":examined}
        except Limit:
            return {"status":"CENSORED","work":self.work,"contexts":contexts,"laws_tried":examined}
