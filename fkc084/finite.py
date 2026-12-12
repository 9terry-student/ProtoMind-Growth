"""An exact finite proof calculus, sound but incomplete for unbounded equational logic."""
from collections import defaultdict,deque
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc081.access import System
from fkc081.checks import Search


def terms(keys):
    def add(t):
        if t in found:return
        found.add(t)
        if V.is_app(t):add(t[0]);add(t[1])
    found=set()
    for key in keys:
        a,b=V.parse_key(key)
        need(a!=b and V.tvars(b)<=V.tvars(a),"outside the recorded orientation")
        add(a);add(b)
    return sorted(found,key=lambda t:(V.size(t),V.skey(t)))


class Forest:
    """Record a spanning set of instances, then congruence links between applications."""
    def __init__(self,universe):
        self.t=universe;self.pos={x:i for i,x in enumerate(universe)}
        self.children={i:(self.pos[t[0]],self.pos[t[1]]) for i,t in enumerate(self.t) if V.is_app(t)}
        self.p=list(range(len(self.t)));self.edges=[]

    def find(self,i):
        p=self.p
        while i!=p[i]:p[i]=p[p[i]];i=p[i]
        return i

    def join(self,i,j,k):
        a=self.find(i);b=self.find(j)
        if a==b:return
        self.edges.append([i,j,k]);self.p[max(a,b)]=min(a,b)

    def run(self,keys):
        rules=System(sorted(keys));count=0
        for i,t in enumerate(self.t):
            for k,_,u in sorted(rules.roots(t),key=lambda z:z[0]):
                if u in self.pos:
                    count+=1;self.join(i,self.pos[u],k)
        passes=0
        while True:
            before=len(self.edges);rep={};passes+=1
            for i,(a,b) in self.children.items():
                z=(self.find(a),self.find(b))
                if z not in rep:rep[z]=i
                else:self.join(rep[z],i,None)
            if len(self.edges)==before:break
        # The output class numbers are canonical least term indices.
        return {"scope":digest(sorted(keys)),"domain":digest(list(map(V.J,self.t))),
                "instances":count,"passes":passes,"proof":self.edges,
                "labels":[self.find(i) for i in range(len(self.t))]}


def validate(universe,keys,doc):
    """Check a derivation and an independently recognized closed partition.

    The former proves no spurious identifications. The latter proves no
    missing in-domain identifications; no conclusion for terms outside U.
    """
    pos={t:i for i,t in enumerate(universe)};n=len(pos)
    need(n==len(universe) and digest(sorted(keys))==doc["scope"] and
         doc["domain"]==digest(list(map(V.J,universe))),"different inputs")
    # Different classifier and matcher. Restrict to root instances, not context steps.
    check=Search(sorted(keys));valid=set()
    for i,t in enumerate(universe):
        for k,flip,path,y in check.reductions(t):
            if path==() and y in pos:
                need(flip==0,"unexpected orientation")
                valid.add((i,pos[y],k))
    need(doc["instances"]==len(valid),"different enumeration")
    label=list(range(n));buckets={i:{i} for i in range(n)}
    for i,j,k in doc["proof"]:
        need(type(i) is type(j) is int and 0<=i<n and 0<=j<n and label[i]!=label[j],"cyclic or invalid join")
        if k is not None:need((i,j,k) in valid,"unlicensed equation instance")
        else:
            a,b=universe[i],universe[j]
            need(V.is_app(a) and V.is_app(b) and all(label[pos[u]]==label[pos[v]] for u,v in zip(a,b)),"unsupported congruence")
        x,y=label[i],label[j]
        if len(buckets[x])<len(buckets[y]):x,y=y,x
        for h in buckets[y]:label[h]=x
        buckets[x].update(buckets.pop(y))
    representatives={u:min(B) for u,B in buckets.items()}
    L=[representatives[t] for t in label]
    need(L==doc["labels"] and n-len(doc["proof"])==len(buckets) and
         all(L[i]==L[j] for i,j,k in valid),"incomplete instance closure or wrong partition")
    d={}
    for i,t in enumerate(universe):
        if V.is_app(t):
            pair=tuple(L[pos[k]] for k in t)
            need(d.setdefault(pair,L[i])==L[i],"application closure missing")
    return {t:L[i] for i,t in enumerate(universe)}


def solve(U,keys):
    out=Forest(U).run(keys)
    return out,validate(U,keys,out)


def trace(U,doc,key):
    """Extract a small, self-contained subforest in proof order for inspection."""
    loc={t:j for j,t in enumerate(U)};group=doc["labels"];steps=doc["proof"]
    u,v=map(loc.get,V.parse_key(key));need(group[u]==group[v],"no derivation for this pair")
    links=defaultdict(list)
    for q,(i,j,k) in enumerate(steps):
        links[i].append((j,q));links[j].append((i,q))
    used=set();pending=[(u,v,len(steps))]
    while pending:
        a,b,maxedge=pending.pop()
        if a==b:continue
        parent={a:(None,None)};todo=deque([a])
        while todo and b not in parent:
            z=todo.popleft()
            for y,e in links[z]:
                if y not in parent and e<maxedge:parent[y]=(z,e);todo.append(y)
        need(b in parent,"missing subproof")
        while b!=a:
            b,q=parent[b]
            if q in used:continue
            used.add(q);i,j,k=steps[q]
            if k is None:
                for x,y in zip(U[i],U[j]):pending.append((loc[x],loc[y],q))
    return [[V.J(U[steps[q][0]]),V.J(U[steps[q][1]]),steps[q][2]] for q in sorted(used)]
