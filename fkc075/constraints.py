"""Independent one-equation checker using a finite constraint network.

Variable IDs are negative integers. Each closed demand builds a directed
application graph, solved by minimum remaining table size. Distinct from the
inverse term enumerator in solver.py. An absent closed row precludes a match
to a target whose entire closed frontier has positive native receipts.
"""
from collections import defaultdict
from functools import lru_cache
from fkc053 import lambda_check as L


class Bound(Exception):
    pass


def scalar(x):
    return isinstance(x,int) and x>=0


class Tables:
    def __init__(self,ids,tape):
        self.ids=ids;self.edges={};self.out=defaultdict(list)
        self.left=defaultdict(list);self.right=defaultdict(list)
        for a,b,c in tape:
            if c is None:continue
            if (a,b) in self.edges:raise ValueError("conflicting edge")
            self.edges[a,b]=c
            self.out[c].append((a,b,c));self.left[c,a].append((a,b,c));self.right[c,b].append((a,b,c))
        self.simplify=lru_cache(maxsize=350000)(self.reduce)

    def reduce(self,x):
        if isinstance(x,int):return self.ids[x]
        if L.var(x):return -1-x[1]
        a=self.simplify(x[0]);b=self.simplify(x[1])
        if a is None or b is None:return None
        if scalar(a) and scalar(b):return self.edges.get((a,b))
        return (a,b)

    def pair(self,k):
        if k=="base_K":return (((0,-1),-2),-1)
        if k=="base_S":return ((((1,-1),-2),-3),((-1,-3),(-2,-3)))
        return tuple(self.simplify(L.tree(z)) for z in L.parse_eq(k))


class Network:
    def __init__(self,tables,cap):
        self.table=tables;self.cap=cap;self.n=0

    def cost(self,k=1):
        self.n+=k
        if self.n>self.cap:raise Bound

    def uses(self,t):
        groups=defaultdict(set)
        if scalar(t):rows=self.table.out.get(t,())
        elif isinstance(t,tuple):rows=[(t[0],t[1],None)]
        else:return groups
        self.cost(len(rows))
        for a,b,_ in rows:
            groups[0,a].add(b)
            groups[1,b].add(a)
        return groups

    def contexts(self,pair):
        # Synchronize the two projection automata on the same argument or
        # the same function. Joint reachability handles closed graph cycles.
        known={pair};wave={pair}
        while wave:
            following=set()
            for left,right in wave:
                yield left,right
                l=self.uses(left);r=self.uses(right)
                for edge in l.keys()&r.keys():
                    for a in l[edge]:
                        for b in r[edge]:
                            self.cost()
                            if a!=b and (a,b) not in known:
                                following.add((a,b))
                                if len(known)+len(following)>4096:raise Bound
            known.update(following);wave=following

    def domain(self,node,env):
        f,a=node
        x=f if scalar(f) else env.get(f)
        y=a if scalar(a) else env.get(a)
        z=env.get(node)
        if not all(u is None or scalar(u) for u in (x,y,z)):return ()
        if x is not None and y is not None:
            val=self.table.edges.get((x,y))
            if val is None or z is not None and z!=val:return ()
            return ((x,y,val),)
        if z is None:return None
        if x is not None:return self.table.left.get((z,x),())
        if y is not None:return self.table.right.get((z,y),())
        return self.table.out.get(z,())

    def assign(self,graph,env):
        if not graph:return True
        chosen=None;options=None
        for i,vertex in enumerate(graph):
            rows=self.domain(vertex,env)
            if rows is None:continue
            if not rows:return False
            if options is None or len(rows)<len(options):chosen,options=i,rows
        if options is None:raise ValueError("undirected or disconnected constraint")
        key=graph[chosen];rest=graph[:chosen]+graph[chosen+1:]
        for row in options:
            self.cost();extended=env.copy()
            for term,v in zip((*key,key),row):
                if (term if scalar(term) else extended.setdefault(term,v))!=v:break
            else:
                if self.assign(rest,extended):return True
        return False

    def accepts(self,pattern,target):
        self.cost()
        if None in pattern:return False
        fixed={};network=[]
        def add(t):
            if not isinstance(t,tuple) or t in network:return
            network.append(t);add(t[0]);add(t[1])
        def constrain(t,q):
            if scalar(t):return t==q
            if isinstance(t,int):return fixed.setdefault(t,q)==q
            if scalar(q):
                add(t);return fixed.setdefault(t,q)==q
            if isinstance(q,int):return False
            return constrain(t[0],q[0]) and constrain(t[1],q[1])
        if not constrain(pattern[0],target[0]) or not constrain(pattern[1],target[1]):return False
        return self.assign(network,fixed)

    def search(self,bank,target):
        if None in target or target[0]==target[1]:raise ValueError("ineligible target")
        self.n=0;views=0;tested=0
        try:
            for view in self.contexts(target):
                views+=1
                for k,pattern in bank:
                    tested+=1
                    if self.accepts(pattern,view) or self.accepts(pattern,view[::-1]):
                        return {"status":"HIT","law":k,"work":self.n,"contexts":views,"laws_tried":tested}
            return {"status":"NO_HIT","work":self.n,"contexts":views,"laws_tried":tested}
        except Bound:
            return {"status":"CENSORED","work":self.n,"contexts":views,"laws_tried":tested}
