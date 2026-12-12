"""Full open-source simulation, with finite proofs rather than treating a cutoff as a negative."""
from collections import deque
from functools import lru_cache
from fkc045 import verify as V
from fkc053.verify import need
from fkc081.access import System
from fkc081.checks import Search

YES={"ONE","MANY"}


class Closure:
    """A path is sufficient; otherwise require a forward-closed finite set excluding the target."""
    def __init__(self,keys,states,limit):
        self.interpreter=System(keys);self.other=Search(keys)
        self.states=states;self.limit=limit
        self.next=lru_cache(maxsize=9000)(self.moves)
        self.ref=lru_cache(maxsize=9000)(self.prove)

    def moves(self,t):
        moves=set(self.interpreter.moves(t))
        need(moves==self.other.reductions(t),"step coverage mismatch")
        return sorted(((k,site,y) for k,d,site,y in moves),key=lambda item:(item[0],item[1],V.skey(item[2])))

    def prove(self,key):
        src,dst=V.parse_key(key);need(src!=dst,"identity input")
        seen={src:None};pending=deque([src]);cut=[];excess=0
        while pending:
            t=pending.popleft()
            for k,pos,y in self.next(t):
                if y==dst:
                    path=[[k,list(pos),V.J(y)]]
                    while t!=src:
                        prev,m,where=seen[t];path.append([m,list(where),V.J(t)]);t=prev
                    return {"status":"ONE" if len(path)==1 else "MANY","trace":list(reversed(path))}
                if y in seen:continue
                if len(seen)>=self.states or V.size(y)>self.limit:
                    excess+=1
                    if len(cut)<5:cut.append([V.J(t),k,list(pos),V.J(y)])
                    continue
                seen[y]=(t,k,pos);pending.append(y)
        return {"status":"UNKNOWN" if excess else "NO","closed_candidates":list(map(V.J,seen)),
                "truncated_edges":excess,"witnesses":cut}


def check(record,key,search):
    """A second algorithm: explicit transition checks or the invariant of a separating set."""
    src,dst=V.parse_key(key);status=record["status"]
    if status in YES:
        path=record["trace"];need(bool(path) and (len(path)==1)==(status=="ONE"),"path length")
        t=src
        for k,p,u in path:
            v=V.T(u)
            need((k,0,tuple(p),v) in search.reductions(t),"unauthorized transfer step")
            t=v
        need(t==dst and (status=="ONE" or all(z!=dst for _,_,_,z in search.reductions(src))),"missed direct transfer or target")
    else:
        support=set(map(V.T,record["closed_candidates"]))
        need(status in {"NO","UNKNOWN"} and src in support and dst not in support and
             len(support)==len(record["closed_candidates"]),"invalid candidate set")
        need(all(z!=dst for _,_,_,z in search.reductions(src)),"obvious direct transfer")
        if status=="NO":
            need(not record["witnesses"] and record["truncated_edges"]==0 and
                 all(y in support for t in support for k,d,site,y in search.reductions(t)),"not a separating invariant")
        else:
            need(record["truncated_edges"]>0 and record["witnesses"],"invalid censoring")
            for t,k,pos,y in record["witnesses"]:
                need(V.T(t) in support and (k,0,tuple(pos),V.T(y)) in search.reductions(V.T(t)),"invalid boundary")
    return record


def decide(machine,key):
    return check(machine.ref(key),key,machine.other)


def full_check(record,key,search):
    """Check finite obstructions directly with no candidate index, at every application."""
    if record["status"]!="NO":return
    support=set(map(V.T,record["closed_candidates"]))
    need(V.parse_key(key)[1] not in support,"goal in invariant")
    for term in support:
        positions=[(term,())]
        while positions:
            t,site=positions.pop()
            if V.is_app(t):positions.extend([(t[0],site+(0,)),(t[1],site+(1,))])
            for _,_,a,b in search.entries:
                env={}
                if V.match(a,t,env):
                    y=V.put_at(term,site,V.subst(b,env))
                    need(y in support,"nonclosed finite certificate")
