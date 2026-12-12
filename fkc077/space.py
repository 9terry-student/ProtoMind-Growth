"""What a unary theorem computes. All operations here are detached from learning."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc075.retrospective.lazy_sk import Machine,Bound
from fkc076.retrospective.bounded_beta import Referee,Censored

X=("V",0)


def substitute(t,fix=(),tool=None):
    if type(t) is int:return t
    if V.is_var(t):return tool if t[1] in fix else X
    return substitute(t[0],fix,tool),substitute(t[1],fix,tool)


def free(t):
    if t[0] in ("F","B"):return t[0]=="F"
    return any(free(x) for x in t[1:])


def only_named(t,n):
    if type(t) is int:return 0<=t<n
    return V.is_var(t) or (only_named(t[0],n) and only_named(t[1],n))


def distinct_live(target,other):
    return target is not None and other is not None and target!=other


class Algebra:
    """One machine works on a raw S/K DAG, the other on independently lowered lambda terms."""
    def __init__(self,p,before,after):
        self.k=len(before["online_theory"]["teids"])
        self.ids=tuple(after["online_theory"]["teids"])+(0,1)
        self.m=Machine(after,self.ids)
        self.values=L.tool_terms(after,self.ids)
        self.sl,self.sr=p["symbolic_limits"]
        self.gl,self.gr=p["ground_limits"]
        self.stats=Counter()
        self.symbol=lru_cache(maxsize=120000)(self._symbol)
        self.probe=lru_cache(maxsize=120000)(self._probe)
        for i,u in enumerate(self.values):
            need(self.symbol(i)==u,"invalid primitive interpretation")
        self.order=sorted(range(self.k),key=lambda i:(len(str(self.values[i])),i))

    def _symbol(self,t):
        try:
            v=self.m.normal(t,budget=self.sl)
            w=Referee(self.sr).run(L.lower(t,self.values))
            need(v==w,"open symbolic disagreement")
            self.stats["symbolic_verified"]+=1
            return v
        except (Bound,Censored,RecursionError):
            self.stats["symbolic_censored"]+=1;return None

    def _probe(self,t,i):
        need(0<=i<self.k,"input was not a previously named tool")
        v=self.symbol(t);need(v is not None,"ground from unresolved symbol")
        try:
            a=self.m.normal(t,{0:self.ids[i]},budget=self.gl)
            b=Referee(self.gr).run(v,self.values[i])
            need(a==b and not free(a),"ground output mismatch")
            self.stats["ground_verified"]+=1;return a
        except (Bound,Censored,RecursionError):
            self.stats["ground_censored"]+=1;return None

    def book(self,keys):
        """Every open subtree, with all variables identified; both uses of every closed subtree."""
        bank={};seen=set();lost=[];counts=Counter()
        def put(t,kind,owner):
            if t in seen:return
            seen.add(t);counts[kind+"_distinct_terms"]+=1
            v=self.symbol(t)
            if v is None:
                lost.append([V.J(t),kind,owner]);return
            if v not in bank:
                bank[v]=(t,kind,owner);counts[kind+"_first_forms"]+=1
        def include(t,key):
            if V.tvars(t):
                put(substitute(t),"diagonal",key)
            else:
                put((t,X),"closed_function",key);put((X,t),"closed_argument",key)
            if V.is_app(t):include(t[0],key);include(t[1],key)
        put(X,"projection",None)
        for i in range(len(self.ids)):
            put((i,X),"named_function",None);put((X,i),"named_argument",None)
        for key in sorted(keys):
            for t in V.parse_key(key):include(t,key)
        live=[v for v in bank if free(v)]
        records=[[digest(v),V.J(bank[v][0]),bank[v][1],bank[v][2]] for v in live]
        counts.update(distinct_forms=len(bank),live=len(live),constant=len(bank)-len(live),
                      symbolic_unknowns=len(lost),distinct_terms=len(seen),keys=len(keys))
        need(len(set(r[0] for r in records))==len(live),"colliding class identifiers")
        return bank,live,{"counts":dict(counts),"unknown":lost,"live_representatives":records}

    def separate(self,sides,bank,live,missing):
        """Every former live class gets an independently confirmed concrete inequality or remains unresolved."""
        pending=list(range(len(live)));wins=[];values=set();unknown=[];hit=[]
        for i in self.order:
            y,z=(self.probe(t,i) for t in sides)
            if y is None or z is None:unknown.append(i);continue
            need(y==z,'two ground sides differ')
            values.add(y);hit.append([i,digest(y),y])
            blocked=[]
            for j in pending:
                other=bank[live[j]][0];r=self.probe(other,i)
                if distinct_live(y,r):wins.append([j,i,digest(r)])
                else:blocked.append(j)
            pending=blocked
            if not pending and len(values)>=2:break
        need(sorted(pending+[a[0] for a in wins])==list(range(len(live))),"incomplete class coverage")
        ok=not missing and not pending and len(values)>=2
        return {"status":"SEPARATED" if ok else "UNRESOLVED","inputs":hit,"input_censored":unknown,
                "outputs":len(values),"unresolved_old_symbolic":len(missing),"unseparated_live":pending,
                "by_comparator":wins}

    def parent_slices(self,ordered,v):
        """Optional exact match to a one-tool partial application of a recorded parent, not a search for all proofs."""
        seen=set();unknown=[];match=None
        for parent in ordered:
            for j,side in enumerate(V.parse_key(parent)):
                variables=sorted(V.tvars(side))
                for n in range(1,len(variables)):
                    for fixed in combinations(variables,n):
                        for i in self.order:
                            u=substitute(side,fixed,i)
                            if u in seen:continue
                            seen.add(u)
                            answer=self.symbol(u)
                            row=[parent,j,list(fixed),i,V.J(u)]
                            if answer is None:unknown.append(row)
                            elif answer==v:match=row;break
                        if match:break
                    if match:break
                if match:break
            if match:break
        label="MATCH" if match else "CENSORED" if unknown else "NO_MATCH_IN_SCOPE"
        return {"status":label,"witness":match,"unknown":unknown,"distinct_examined":len(seen)}
